/**
 * 比較タブ（CompareTab）の右側ペインで、比較動画の代わりに表示する 3D 姿勢ペイン。
 *
 * three.js を初回バンドルへ含めないよう `CompareTab` から `React.lazy` で遅延読み込みする。
 * - 解析タブの解析結果（`run`）を `liftRunTo3D` で 3D 化して表示する（3D タブで推定済みならキャッシュから即時表示）。
 * - 比較タブ上部の同時再生・一時停止・1コマ送り・同期点ジャンプ・再生速度（0.25x / 0.5x / 1x）と
 *   `ComparePose3DHandle` 経由で連動する。
 * - マークアップツール選択中は 3D 視点操作を一時停止し、上の 2D Canvas へ線や角度を描き込んで PNG 画像保存できる。
 */

import React, { forwardRef, useEffect, useImperativeHandle, useMemo, useRef, useState } from 'react';
import { ResizeGrip, usePaneHeight } from './PaneResize';
import { IconCamera, IconFlag, VIEW_PRESET_ICONS } from './icons';
import type { AnalyzedRun } from '../types';
import { drawAngleDraft, drawMarkupShape, type DrawTool, type StrokeShape } from '../lib/markup';
import { getPoseTrackEndSec, samplePoseAtTime, type PoseTrack } from '../lib/pose3d';
import { getCachedPoseTrack, liftRunTo3D } from '../lib/poseLifter';
import { Pose3DScene, VIEW_PRESETS, type ViewPreset } from '../lib/pose3dScene';
import { saveCanvasPngWithShare } from '../lib/saveMedia';

/** 親（CompareTab）から同時再生・コマ送り・同期点移動を制御するためのハンドル。 */
export interface ComparePose3DHandle {
  play: () => void;
  pause: () => void;
  isPlaying: () => boolean;
  jumpToSyncStart: () => void;
  stepBy: (deltaSec: number) => void;
}

interface ComparePose3DPaneProps {
  /** カード左上に並べるモード切替 UI（「比較動画 / 3D 姿勢」）。 */
  headerLeft: React.ReactNode;
  /** 比較タブが表示中かつ 3D モードが選択されているか。 */
  isActive: boolean;
  /** 解析タブの解析結果（未解析時は null）。 */
  run: AnalyzedRun | null;
  /** 比較タブ共通の再生速度倍率（0.25 / 0.5 / 1.0）。 */
  playbackRate: number;
  /** 比較タブ共通のマークアップ描画ツール。 */
  drawTool: DrawTool;
  /** 比較タブ共通のマークアップ色。 */
  drawColor: string;
  /** このペイン上のマークアップ図形一覧。 */
  shapes: StrokeShape[];
  onShapesChange: React.Dispatch<React.SetStateAction<StrokeShape[]>>;
  /** 3D トラックの準備完了状態が変わった時の通知（上部再生ボタンの有効化判定用）。 */
  onReadyChange?: (ready: boolean) => void;
  /** 再生が末尾に到達または停止した時の通知。 */
  onEnded: () => void;
  /**
   * 表示枠の縦横比（幅 / 高さ）。隣の動画 A と同じ大きさに揃えるため、解析した動画の縦横比を渡す。
   * 未指定時は 16:9。
   */
  aspectRatio?: number;
}

type LiftState =
  | { status: 'idle' }
  | { status: 'running'; done: number; total: number }
  | { status: 'ready'; track: PoseTrack }
  | { status: 'error'; message: string };

export const ComparePose3DPane = forwardRef<ComparePose3DHandle, ComparePose3DPaneProps>(
  (
    {
      headerLeft,
      isActive,
      run,
      playbackRate,
      drawTool,
      drawColor,
      shapes,
      onShapesChange,
      onReadyChange,
      onEnded,
      aspectRatio = 16 / 9,
    },
    ref,
  ) => {
    const sceneHostRef = useRef<HTMLDivElement | null>(null);
    const viewportRef = useRef<HTMLDivElement | null>(null);
    const pane = usePaneHeight();
    const sceneRef = useRef<Pose3DScene | null>(null);
    const markupCanvasRef = useRef<HTMLCanvasElement | null>(null);
    const jobRef = useRef<{ runId: string; controller: AbortController } | null>(null);

    const [lift, setLift] = useState<LiftState>(() => {
      const cached = run ? getCachedPoseTrack(run.id) : undefined;
      return cached ? { status: 'ready', track: cached } : { status: 'idle' };
    });
    const [retryTick, setRetryTick] = useState(0);
    const [timeSec, setTimeSec] = useState(() => (run ? run.rangeSec.start : 0));
    const [syncOffset, setSyncOffset] = useState(() => (run ? run.rangeSec.start : 0));
    const [playing, setPlaying] = useState(false);

    const [draftShape, setDraftShape] = useState<StrokeShape | null>(null);
    const [angleBuffer, setAngleBuffer] = useState<Array<{ x: number; y: number }>>([]);
    const [canvasTick, setCanvasTick] = useState(0);

    const track = lift.status === 'ready' ? lift.track : null;
    const trackRef = useRef(track);
    trackRef.current = track;
    const timeRef = useRef(timeSec);
    timeRef.current = timeSec;
    const syncOffsetRef = useRef(syncOffset);
    syncOffsetRef.current = syncOffset;
    const playingRef = useRef(playing);
    playingRef.current = playing;
    const playbackRateRef = useRef(playbackRate);
    playbackRateRef.current = playbackRate;
    const isActiveRef = useRef(isActive);
    isActiveRef.current = isActive;
    const onEndedRef = useRef(onEnded);
    onEndedRef.current = onEnded;

    // 3D トラックの利用可否を親へ通知する
    useEffect(() => {
      onReadyChange?.(Boolean(track));
    }, [track, onReadyChange]);

    // ランが変わったら時刻・同期点をそのランの先頭へ合わせ、旧ジョブを止める
    useEffect(() => {
      playingRef.current = false;
      setPlaying(false);
      if (jobRef.current && jobRef.current.runId !== run?.id) {
        jobRef.current.controller.abort();
        jobRef.current = null;
      }
      const start = run ? run.rangeSec.start : 0;
      timeRef.current = start;
      syncOffsetRef.current = start;
      setTimeSec(start);
      setSyncOffset(start);
      const cached = run ? getCachedPoseTrack(run.id) : undefined;
      setLift(cached ? { status: 'ready', track: cached } : { status: 'idle' });
    }, [run]);

    // 表示中かつ解析結果がある時に 3D 化を実行（キャッシュがあれば即時利用）
    useEffect(() => {
      if (!run || !isActive) return;
      const cached = getCachedPoseTrack(run.id);
      if (cached) {
        if (lift.status !== 'ready' || lift.track !== cached) {
          setLift({ status: 'ready', track: cached });
        }
        return;
      }
      if (jobRef.current?.runId === run.id) return;
      const controller = new AbortController();
      jobRef.current = { runId: run.id, controller };
      const isCurrent = () => jobRef.current?.controller === controller;
      setLift({ status: 'running', done: 0, total: 0 });
      liftRunTo3D(
        run,
        (done, total) => {
          if (isCurrent()) setLift({ status: 'running', done, total });
        },
        controller.signal,
      )
        .then((result) => {
          if (!isCurrent()) return;
          jobRef.current = null;
          setLift({ status: 'ready', track: result });
        })
        .catch((err: unknown) => {
          if (!isCurrent()) return;
          jobRef.current = null;
          setLift({ status: 'error', message: err instanceof Error ? err.message : String(err) });
        });
    }, [run, isActive, retryTick, lift]);

    // トラック確定時に現在時刻が範囲外なら先頭へクランプする
    useEffect(() => {
      if (!track) return;
      const end = getPoseTrackEndSec(track);
      if (timeRef.current < track.startSec || timeRef.current > end) {
        timeRef.current = track.startSec;
        setTimeSec(track.startSec);
      }
      if (syncOffsetRef.current < track.startSec || syncOffsetRef.current > end) {
        syncOffsetRef.current = track.startSec;
        setSyncOffset(track.startSec);
      }
    }, [track]);

    useEffect(
      () => () => {
        jobRef.current?.controller.abort();
        jobRef.current = null;
      },
      [],
    );

    // three.js シーンをマウント時に作成（比較タブでは関節編集を無効にし、ドラッグは常に視点回転にする）
    useEffect(() => {
      const host = sceneHostRef.current;
      if (!host) return;
      const scene = new Pose3DScene(host, { editable: false });
      scene.setActive(isActiveRef.current);
      sceneRef.current = scene;
      return () => {
        scene.dispose();
        sceneRef.current = null;
      };
    }, []);

    useEffect(() => {
      sceneRef.current?.setActive(isActive);
      if (!isActive && playingRef.current) {
        playingRef.current = false;
        setPlaying(false);
      }
    }, [isActive]);

    // マークアップ描画中は OrbitControls を無効化して線引きと視点回転の競合を防ぐ
    useEffect(() => {
      sceneRef.current?.setInteractive(drawTool === 'none');
      if (drawTool === 'none') {
        setDraftShape(null);
        setAngleBuffer([]);
      }
    }, [drawTool]);

    const pose = useMemo(
      () => (track ? samplePoseAtTime(track, timeSec) : null),
      [track, timeSec],
    );

    useEffect(() => {
      sceneRef.current?.setPose(pose, null);
    }, [pose]);

    // 同時再生ループ: 実時間 × playbackRate で進め、末尾に達したら停止して親へ通知する
    useEffect(() => {
      if (!playing || !track || !isActive) return;
      let rafId = 0;
      let last = performance.now();
      const endSec = getPoseTrackEndSec(track);
      const tick = (now: number) => {
        const dt = ((now - last) / 1000) * playbackRateRef.current;
        last = now;
        const next = timeRef.current + dt;
        if (next >= endSec) {
          timeRef.current = endSec;
          setTimeSec(endSec);
          playingRef.current = false;
          setPlaying(false);
          onEndedRef.current();
          return;
        }
        const clamped = Math.max(track.startSec, next);
        timeRef.current = clamped;
        setTimeSec(clamped);
        rafId = requestAnimationFrame(tick);
      };
      rafId = requestAnimationFrame(tick);
      return () => cancelAnimationFrame(rafId);
    }, [playing, track, isActive]);

    // 親（CompareTab）からの同期操作インターフェース
    useImperativeHandle(
      ref,
      () => ({
        play: () => {
          const t = trackRef.current;
          if (!t) return;
          const endSec = getPoseTrackEndSec(t);
          if (timeRef.current >= endSec - 0.01) {
            const start = Math.min(endSec, Math.max(t.startSec, syncOffsetRef.current));
            timeRef.current = start;
            setTimeSec(start);
          }
          playingRef.current = true;
          setPlaying(true);
        },
        pause: () => {
          playingRef.current = false;
          setPlaying(false);
        },
        isPlaying: () => playingRef.current,
        jumpToSyncStart: () => {
          playingRef.current = false;
          setPlaying(false);
          const t = trackRef.current;
          if (!t) return;
          const target = Math.min(getPoseTrackEndSec(t), Math.max(t.startSec, syncOffsetRef.current));
          timeRef.current = target;
          setTimeSec(target);
        },
        stepBy: (deltaSec: number) => {
          playingRef.current = false;
          setPlaying(false);
          const t = trackRef.current;
          if (!t) return;
          const target = Math.min(getPoseTrackEndSec(t), Math.max(t.startSec, timeRef.current + deltaSec));
          timeRef.current = target;
          setTimeSec(target);
        },
      }),
      [],
    );

    // マークアップ用 2D Canvas のリサイズ監視と再描画
    useEffect(() => {
      const canvas = markupCanvasRef.current;
      if (!canvas || typeof ResizeObserver === 'undefined') return;
      const observer = new ResizeObserver(() => setCanvasTick((n) => n + 1));
      observer.observe(canvas);
      return () => observer.disconnect();
    }, []);

    useEffect(() => {
      const canvas = markupCanvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;

      const w = Math.max(1, Math.round(rect.width));
      const h = Math.max(1, Math.round(rect.height));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      ctx.clearRect(0, 0, w, h);
      const allShapes = draftShape ? [...shapes, draftShape] : shapes;
      for (const s of allShapes) {
        drawMarkupShape(ctx, s, w, h);
      }
      drawAngleDraft(ctx, angleBuffer, drawColor, w, h);
    }, [shapes, draftShape, angleBuffer, drawColor, isActive, canvasTick]);

    const toNormalizedPoint = (e: React.PointerEvent<HTMLCanvasElement>) => {
      const rect = e.currentTarget.getBoundingClientRect();
      return {
        x: Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width))),
        y: Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(1, rect.height))),
      };
    };

    const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
      if (drawTool === 'none') return;
      e.currentTarget.setPointerCapture(e.pointerId);
      const pt = toNormalizedPoint(e);
      if (drawTool === 'angle') {
        const next = [...angleBuffer, pt];
        if (next.length >= 3) {
          onShapesChange((prev) => [...prev, { tool: 'angle', color: drawColor, points: next.slice(0, 3) }]);
          setAngleBuffer([]);
        } else {
          setAngleBuffer(next);
        }
        return;
      }
      setDraftShape({ tool: drawTool, color: drawColor, points: [pt] });
    };

    const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
      if (!draftShape) return;
      const pt = toNormalizedPoint(e);
      if (draftShape.tool === 'pen') {
        setDraftShape({ ...draftShape, points: [...draftShape.points, pt] });
      } else if (draftShape.tool === 'line') {
        setDraftShape({ ...draftShape, points: [draftShape.points[0], pt] });
      }
    };

    const handlePointerUp = () => {
      if (!draftShape) return;
      if (draftShape.points.length >= 2) {
        onShapesChange((prev) => [...prev, draftShape]);
      }
      setDraftShape(null);
    };

    /** 現在の視点の 3D 描画＋マークアップ線を合成した PNG 画像を保存する。 */
    const handleSaveSnapshot = () => {
      const scene = sceneRef.current;
      if (!scene || !track) return;
      const src = scene.renderNow();
      if (src.width === 0 || src.height === 0) return;
      const out = document.createElement('canvas');
      out.width = src.width;
      out.height = src.height;
      const ctx = out.getContext('2d');
      if (!ctx) return;
      ctx.fillStyle = '#0b1220';
      ctx.fillRect(0, 0, out.width, out.height);
      ctx.drawImage(src, 0, 0, out.width, out.height);
      for (const s of shapes) {
        drawMarkupShape(ctx, s, out.width, out.height);
      }
      void saveCanvasPngWithShare(out, `edgetrace-3d-compare-${timeSec.toFixed(1)}s.png`);
    };

    const endSec = track ? getPoseTrackEndSec(track) : 0;

    return (
      <div className="card">
        <div className="card-title">
          {headerLeft}
          <div className="row">
            {track &&
              (Object.keys(VIEW_PRESETS) as ViewPreset[]).map((key) => {
                const Icon = VIEW_PRESET_ICONS[key];
                return (
                  <button
                    key={key}
                    type="button"
                    className="btn btn-icon"
                    aria-label={VIEW_PRESETS[key].label}
                    title={VIEW_PRESETS[key].label}
                    onClick={() => sceneRef.current?.setView(key)}
                  >
                    <Icon />
                  </button>
                );
              })}
            {track && (
              <button
                type="button"
                className="btn btn-icon"
                aria-label="画像保存"
                title="現在のコマを画像保存（PNG）"
                onClick={handleSaveSnapshot}
              >
                <IconCamera />
              </button>
            )}
          </div>
        </div>

        {!run && (
          <p className="muted" style={{ margin: '12px 0' }}>
            解析タブで動画を解析すると、比較動画の代わりに 3D 姿勢を並べて同期比較できます。
          </p>
        )}

        {run && lift.status === 'running' && (
          <div style={{ marginBottom: 10 }}>
            <div className="row-between muted" style={{ marginBottom: 4 }}>
              <span>2D 骨格から 3D 姿勢を推定中…</span>
              <span>{lift.total > 0 ? `${Math.round((lift.done / lift.total) * 100)}%` : 'モデル読み込み中'}</span>
            </div>
            <div className="progress-track">
              <div
                className="progress-fill"
                style={{ width: `${lift.total > 0 ? (lift.done / lift.total) * 100 : 0}%` }}
              />
            </div>
          </div>
        )}

        {run && lift.status === 'error' && (
          <div className="warning-banner" style={{ marginBottom: 10 }}>
            3D 推定に失敗しました: {lift.message}{' '}
            <button type="button" className="btn btn-sm" onClick={() => setRetryTick((t) => t + 1)}>
              再試行
            </button>
          </div>
        )}

        {/* 動画 A のペインと同じ式（高さ上限 × 縦横比、列幅が上限）で大きさを決め、隣と揃える */}
        <div
          ref={viewportRef}
          className="pose3d-viewport compare-pose3d-viewport"
          style={{
            display: run ? 'block' : 'none',
            width: `min(100%, calc(${pane.heightCss} * ${aspectRatio.toFixed(5)}))`,
            aspectRatio: `${aspectRatio.toFixed(5)}`,
            maxHeight: pane.heightCss,
          }}
        >
          <div className="pose3d-canvas-host" ref={sceneHostRef} />
          <canvas
            ref={markupCanvasRef}
            className={`pose3d-markup-canvas ${drawTool !== 'none' ? 'interactive' : ''}`}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
          />
          {track && !pose && <div className="pose3d-overlay muted">このコマは骨格が検出されていません</div>}
        </div>
        {run && <ResizeGrip targetRef={viewportRef} pane={pane} />}

        {track && (
          <>
            <input
              type="range"
              className="pose3d-slider"
              min={track.startSec}
              max={endSec}
              step={1 / track.fps}
              value={Math.min(endSec, Math.max(track.startSec, timeSec))}
              onChange={(e) => {
                const next = Number(e.target.value);
                playingRef.current = false;
                setPlaying(false);
                timeRef.current = next;
                setTimeSec(next);
                onEndedRef.current();
              }}
              aria-label="比較用 3D 姿勢の再生位置"
            />
            <div className="row-between" style={{ marginTop: 8 }}>
              <span className="muted">
                現在 {timeSec.toFixed(2)}s / 同期点 {syncOffset.toFixed(2)}s
              </span>
              <div className="row">
                <button
                  type="button"
                  className="btn btn-icon"
                  aria-label="ここを同期点にする"
                  title="ここを同期点にする"
                  onClick={() => {
                    syncOffsetRef.current = timeRef.current;
                    setSyncOffset(timeRef.current);
                  }}
                >
                  <IconFlag />
                </button>
              </div>
            </div>
          </>
        )}
      </div>
    );
  },
);

ComparePose3DPane.displayName = 'ComparePose3DPane';
