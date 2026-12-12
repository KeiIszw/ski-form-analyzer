/**
 * 「並列比較＆マークアップ（Compare）」タブコンポーネント。
 *
 * 左側の「動画 A」と、右側の比較対象（「比較動画 B」または解析済みの「3D 姿勢」）を並べて
 * 同期ポイント合わせ・スロー再生・コマ送りを行うとともに、
 * 折りたたみ式マークアップバーを開いて自由線・直線・3点角度計測を描画できる。
 */

import React, { Suspense, lazy, useEffect, useRef, useState } from 'react';
import type { AnalyzedRun } from '../types';
import { drawSkeletonOnCanvas } from '../lib/skeletonDraw';
import { interpolateLandmarksAtTime } from '../lib/trackingView';
import { ColumnSplitter, ResizeGrip, usePaneHeight } from './PaneResize';
import {
  MARKUP_COLORS,
  MARKUP_TOOL_OPTIONS,
  drawAngleDraft,
  drawMarkupShape,
  type DrawTool,
  type StrokeShape,
} from '../lib/markup';
import { saveCanvasPngWithShare } from '../lib/saveMedia';
import type { ComparePose3DHandle } from './ComparePose3DPane';

/** three.js を初回バンドルから分離するため、比較タブで 3D 姿勢を選んだ時に遅延読み込みする。 */
const LazyComparePose3DPane = lazy(() =>
  import('./ComparePose3DPane').then((m) => ({ default: m.ComparePose3DPane })),
);

type CompareTargetMode = 'video' | 'pose3d';

interface CompareTabProps {
  /** タブが現在表示中か（非表示時は自動一時停止・再表示時に Canvas を再計測する）。 */
  isActive: boolean;
  /** 解析タブで読み込み済みの動画 URL（動画Aの初期値として引き継ぐ。破棄は App 側が管理）。 */
  primaryVideoUrl: string | null;
  /** 解析タブの解析結果（比較対象に「3D 姿勢」を選んだ時に使用する）。 */
  currentRun: AnalyzedRun | null;
}

/** 30fps 動画向けの標準1コマ送り幅（秒）。 */
const FRAME_STEP_SEC = 1 / 30;

export const CompareTab: React.FC<CompareTabProps> = ({ isActive, primaryVideoUrl, currentRun }) => {
  const videoARef = useRef<HTMLVideoElement | null>(null);
  const videoBRef = useRef<HTMLVideoElement | null>(null);
  const pose3dRef = useRef<ComparePose3DHandle | null>(null);
  /** 動画Aでユーザーが手動で「ここを同期点に」を押したか（自動引き継ぎ動画と3D姿勢の初期頭出し判定用）。 */
  const manualSyncARef = useRef(false);

  // このタブを一度でも開くまでは解析タブの動画 URL を裏で同時デコードしない（動画切替時の競合防止）
  const [hasActivated, setHasActivated] = useState(isActive);

  const [targetMode, setTargetMode] = useState<CompareTargetMode>('video');
  /** 一度でも 3D モードを開いたらマウントを維持し、視点や同期点が消えないようにする。 */
  const [pose3dMounted, setPose3dMounted] = useState(false);
  const [pose3dReady, setPose3dReady] = useState(false);

  // このタブ内で独自に選んだ動画のみローカル Blob URL として管理・解放する
  const [localUrlA, setLocalUrlA] = useState<string | null>(null);
  const [localUrlB, setLocalUrlB] = useState<string | null>(null);
  const [syncOffsetA, setSyncOffsetA] = useState(0);
  const [syncOffsetB, setSyncOffsetB] = useState(0);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [isPlaying, setIsPlaying] = useState(false);

  const [showMarkupBar, setShowMarkupBar] = useState(false);
  const [drawTool, setDrawTool] = useState<DrawTool>('none');
  const [drawColor, setDrawColor] = useState<string>(MARKUP_COLORS[0]);
  const [shapesA, setShapesA] = useState<StrokeShape[]>([]);
  const [shapesB, setShapesB] = useState<StrokeShape[]>([]);
  /** 動画 A に解析タブと同じ骨格を重ねるか（動画 A が解析した動画の時だけ有効）。 */
  const [showSkeletonA, setShowSkeletonA] = useState(true);
  /** PC の2列表示での左列の幅（%）。 */
  const [leftColumnPct, setLeftColumnPct] = useState(50);
  const gridRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (isActive) {
      setHasActivated(true);
    }
  }, [isActive]);

  useEffect(() => {
    if (targetMode === 'pose3d') {
      setPose3dMounted(true);
    }
  }, [targetMode]);

  const urlA = localUrlA ?? (hasActivated ? primaryVideoUrl : null);
  /** 動画 A が解析タブの動画のままで、解析結果がある（骨格を重ねられる）か。 */
  const isAnalyzedVideoA = !localUrlA && Boolean(primaryVideoUrl) && Boolean(currentRun);
  const urlB = localUrlB;
  const hasActiveTargetB = targetMode === 'pose3d' ? pose3dReady : Boolean(urlB);
  const canTransport = Boolean(urlA || hasActiveTargetB);

  // ローカル生成した Blob URL のメモリリークを防ぐため差し替え・アンマウント時に遅延解放する
  useEffect(() => {
    if (!localUrlA) return;
    const url = localUrlA;
    return () => {
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    };
  }, [localUrlA]);

  useEffect(() => {
    if (!localUrlB) return;
    const url = localUrlB;
    return () => {
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    };
  }, [localUrlB]);

  // 解析タブの動画が変わった際に同期点・描画の整合性を保つ（動画Aを自動引き継ぎ中の場合）
  useEffect(() => {
    if (!localUrlA) {
      manualSyncARef.current = false;
      setSyncOffsetA(0);
      setShapesA([]);
    }
  }, [primaryVideoUrl, localUrlA]);

  // 動画Aが解析元動画（自動引き継ぎ）のまま 3D 姿勢モードを選んだ場合、
  // ユーザーが手動で同期点を設定していなければ解析区間の開始時刻へ動画Aの同期点・再生位置を自動で揃える
  useEffect(() => {
    if (targetMode !== 'pose3d' || localUrlA || manualSyncARef.current || !currentRun) return;
    const start = currentRun.rangeSec.start;
    setSyncOffsetA(start);
    const a = videoARef.current;
    if (a && a.paused && Math.abs(a.currentTime - start) > 0.05) {
      a.currentTime = clampVideoTime(a, start);
    }
  }, [targetMode, localUrlA, currentRun]);

  // 他タブへ切り替えた際は再生を止めてリソース消費を防ぐ
  useEffect(() => {
    if (!isActive && isPlaying) {
      videoARef.current?.pause();
      videoBRef.current?.pause();
      pose3dRef.current?.pause();
      setIsPlaying(false);
    }
  }, [isActive, isPlaying]);

  useEffect(() => {
    if (videoARef.current) videoARef.current.playbackRate = playbackRate;
    if (videoBRef.current) videoBRef.current.playbackRate = playbackRate;
  }, [playbackRate]);

  const pauseAll = () => {
    videoARef.current?.pause();
    videoBRef.current?.pause();
    pose3dRef.current?.pause();
    setIsPlaying(false);
  };

  const handleSwitchTargetMode = (nextMode: CompareTargetMode) => {
    if (nextMode === targetMode) return;
    pauseAll();
    setTargetMode(nextMode);
  };

  const handleToggleMarkupBar = () => {
    setShowMarkupBar((prev) => {
      const next = !prev;
      if (!next) {
        setDrawTool('none');
      }
      return next;
    });
  };

  const handleFilePick = (side: 'A' | 'B', file: File) => {
    const nextUrl = URL.createObjectURL(file);
    if (side === 'A') {
      manualSyncARef.current = false;
      setLocalUrlA(nextUrl);
      setSyncOffsetA(0);
      setShapesA([]);
    } else {
      setLocalUrlB(nextUrl);
      setSyncOffsetB(0);
      setShapesB([]);
    }
  };

  const toggleSyncPlay = () => {
    const a = videoARef.current;
    const b = videoBRef.current;
    if (isPlaying) {
      pauseAll();
    } else {
      if (a) {
        if (a.ended) {
          a.currentTime = clampVideoTime(a, syncOffsetA);
        }
        a.playbackRate = playbackRate;
        a.play().catch(() => {});
      }
      if (targetMode === 'pose3d') {
        pose3dRef.current?.play();
      } else if (b) {
        if (b.ended) {
          b.currentTime = clampVideoTime(b, syncOffsetB);
        }
        b.playbackRate = playbackRate;
        b.play().catch(() => {});
      }
      setIsPlaying(true);
    }
  };

  const jumpToSyncStart = () => {
    pauseAll();
    const a = videoARef.current;
    const b = videoBRef.current;
    if (a) a.currentTime = clampVideoTime(a, syncOffsetA);
    if (targetMode === 'pose3d') {
      pose3dRef.current?.jumpToSyncStart();
    } else if (b) {
      b.currentTime = clampVideoTime(b, syncOffsetB);
    }
  };

  const stepBoth = (deltaSec: number) => {
    pauseAll();
    const a = videoARef.current;
    const b = videoBRef.current;
    if (a) a.currentTime = clampVideoTime(a, a.currentTime + deltaSec);
    if (targetMode === 'pose3d') {
      pose3dRef.current?.stepBy(deltaSec);
    } else if (b) {
      b.currentTime = clampVideoTime(b, b.currentTime + deltaSec);
    }
  };

  const handleAnyTargetEnded = () => {
    const aPaused = !videoARef.current || videoARef.current.paused || videoARef.current.ended;
    const bPaused =
      targetMode === 'pose3d'
        ? !(pose3dRef.current?.isPlaying() ?? false)
        : !videoBRef.current || videoBRef.current.paused || videoBRef.current.ended;
    if (aPaused && bPaused) {
      setIsPlaying(false);
    }
  };

  /** 右側ペインのカード見出し左側に置く「比較動画 / 3D 姿勢」切替ボタン群。 */
  const targetModeSwitcher = (
    <div className="row" role="group" aria-label="比較対象の種類">
      <button
        type="button"
        className={`btn btn-chip ${targetMode === 'video' ? 'active' : ''}`}
        aria-pressed={targetMode === 'video'}
        onClick={() => handleSwitchTargetMode('video')}
      >
        比較動画
      </button>
      <button
        type="button"
        className={`btn btn-chip ${targetMode === 'pose3d' ? 'active' : ''}`}
        aria-pressed={targetMode === 'pose3d'}
        onClick={() => handleSwitchTargetMode('pose3d')}
      >
        3D 姿勢
      </button>
    </div>
  );

  return (
    <>
      <div className="card">
        <div className="card-title">
          <span>並列同期比較</span>
        </div>

        <div className="playback-bar" style={{ marginTop: 0 }}>
          <div className="playback-transport">
            <button
              type="button"
              className="btn btn-icon"
              disabled={!canTransport}
              onClick={jumpToSyncStart}
              aria-label="最初（同期点）に戻る"
              title="最初（同期点）に戻る"
            >
              <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                <rect x="4.5" y="5" width="2.4" height="14" rx="1" />
                <path d="M13.5 5.8L7.2 12l6.3 6.2V5.8z" />
                <path d="M19.8 5.8L13.5 12l6.3 6.2V5.8z" />
              </svg>
            </button>
            <button
              type="button"
              className="btn btn-icon"
              disabled={!canTransport}
              onClick={() => stepBoth(-FRAME_STEP_SEC)}
              aria-label="1コマ戻る"
              title="1コマ戻る"
            >
              <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                <rect x="5" y="5" width="2.5" height="14" rx="1" />
                <path d="M18.5 5.6L9.5 12l9 6.4V5.6z" />
              </svg>
            </button>
            <button
              type="button"
              className={`btn btn-icon ${isPlaying ? 'btn-primary' : ''}`}
              disabled={!canTransport}
              onClick={toggleSyncPlay}
              aria-label={isPlaying ? '同時一時停止' : '同時再生'}
              title={isPlaying ? '同時一時停止' : '同時再生'}
            >
              {isPlaying ? (
                <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                  <rect x="6" y="5" width="4" height="14" rx="1" />
                  <rect x="14" y="5" width="4" height="14" rx="1" />
                </svg>
              ) : (
                <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                  <path d="M7 5.2v13.6L18.5 12 7 5.2z" />
                </svg>
              )}
            </button>
            <button
              type="button"
              className="btn btn-icon"
              disabled={!canTransport}
              onClick={() => stepBoth(FRAME_STEP_SEC)}
              aria-label="1コマ進む"
              title="1コマ進む"
            >
              <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                <path d="M5.5 5.6v12.8l9-6.4-9-6.4z" />
                <rect x="16.5" y="5" width="2.5" height="14" rx="1" />
              </svg>
            </button>
          </div>

          <div className="row">
            <button
              type="button"
              className={`btn btn-chip ${showMarkupBar ? 'active' : ''}`}
              aria-expanded={showMarkupBar}
              onClick={handleToggleMarkupBar}
            >
              マークアップ
            </button>
          </div>

          <div className="playback-speed-group" aria-label="再生速度">
            {[0.25, 0.5, 1.0].map((rate) => (
              <button
                key={rate}
                type="button"
                className={`btn btn-chip ${playbackRate === rate ? 'active' : ''}`}
                onClick={() => setPlaybackRate(rate)}
              >
                {rate}x
              </button>
            ))}
          </div>
        </div>

        {showMarkupBar && (
          <div className="markup-bar" role="toolbar" aria-label="比較タブのマークアップバー">
            <span className="muted">描画:</span>
            {MARKUP_TOOL_OPTIONS.map(([tool, label]) => (
              <button
                key={tool}
                type="button"
                className={`btn btn-chip ${drawTool === tool ? 'active' : ''}`}
                onClick={() => setDrawTool(tool)}
              >
                {label}
              </button>
            ))}
            {MARKUP_COLORS.map((c) => (
              <button
                key={c}
                type="button"
                className={`markup-color-dot ${drawColor === c ? 'active' : ''}`}
                aria-label={`描画色 ${c}`}
                onClick={() => setDrawColor(c)}
                style={{ background: c }}
              />
            ))}
            <button
              type="button"
              className="btn btn-sm"
              disabled={shapesA.length === 0 && shapesB.length === 0}
              onClick={() => {
                setShapesA([]);
                setShapesB([]);
              }}
            >
              描画全消去
            </button>
          </div>
        )}
      </div>

      <div
        ref={gridRef}
        className="compare-grid"
        style={{ '--compare-left': `${leftColumnPct}%` } as React.CSSProperties}
      >
        <ComparePane
          headerLeft={<span>動画 A</span>}
          headerExtra={
            isAnalyzedVideoA ? (
              <button
                type="button"
                className={`btn btn-sm ${showSkeletonA ? 'btn-primary' : ''}`}
                aria-pressed={showSkeletonA}
                onClick={() => setShowSkeletonA((v) => !v)}
              >
                骨格
              </button>
            ) : localUrlA && primaryVideoUrl ? (
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  // 別に選んだ動画をやめ、解析タブの動画（骨格を重ねられる）へ戻す
                  manualSyncARef.current = false;
                  setLocalUrlA(null);
                }}
              >
                解析動画に戻す
              </button>
            ) : null
          }
          skeletonRun={isAnalyzedVideoA && showSkeletonA ? currentRun : null}
          isActive={isActive}
          videoRef={videoARef}
          videoUrl={urlA}
          syncOffset={syncOffsetA}
          playbackRate={playbackRate}
          drawTool={drawTool}
          drawColor={drawColor}
          shapes={shapesA}
          onShapesChange={setShapesA}
          onPickFile={(f) => handleFilePick('A', f)}
          onSetSyncHere={() => {
            if (videoARef.current) {
              manualSyncARef.current = true;
              setSyncOffsetA(videoARef.current.currentTime);
            }
          }}
          onVideoEnded={handleAnyTargetEnded}
        />

        <ColumnSplitter gridRef={gridRef} onChange={setLeftColumnPct} />

        <div style={{ display: targetMode === 'video' ? 'block' : 'none' }}>
          <ComparePane
            headerLeft={targetModeSwitcher}
            isActive={isActive && targetMode === 'video'}
            videoRef={videoBRef}
            videoUrl={urlB}
            syncOffset={syncOffsetB}
            playbackRate={playbackRate}
            drawTool={drawTool}
            drawColor={drawColor}
            shapes={shapesB}
            onShapesChange={setShapesB}
            onPickFile={(f) => handleFilePick('B', f)}
            onSetSyncHere={() => {
              if (videoBRef.current) setSyncOffsetB(videoBRef.current.currentTime);
            }}
            onVideoEnded={handleAnyTargetEnded}
          />
        </div>

        {pose3dMounted && (
          <div style={{ display: targetMode === 'pose3d' ? 'block' : 'none' }}>
            <Suspense
              fallback={
                <div className="card">
                  <div className="card-title">{targetModeSwitcher}</div>
                  <p className="muted">3D 表示を読み込み中…</p>
                </div>
              }
            >
              <LazyComparePose3DPane
                ref={pose3dRef}
                headerLeft={targetModeSwitcher}
                isActive={isActive && targetMode === 'pose3d'}
                run={currentRun}
                playbackRate={playbackRate}
                drawTool={drawTool}
                drawColor={drawColor}
                shapes={shapesB}
                onShapesChange={setShapesB}
                onReadyChange={setPose3dReady}
                onEnded={handleAnyTargetEnded}
                aspectRatio={
                  currentRun && currentRun.videoSize.height > 0
                    ? currentRun.videoSize.width / currentRun.videoSize.height
                    : undefined
                }
              />
            </Suspense>
          </div>
        )}
      </div>
    </>
  );
};

/** 動画の実尺内にシーク時刻を収める。 */
function clampVideoTime(video: HTMLVideoElement, targetSec: number): number {
  const maxSec = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : targetSec;
  return Math.max(0, Math.min(maxSec, targetSec));
}

interface ComparePaneProps {
  headerLeft: React.ReactNode;
  /** 見出し右側の「動画選択」の前に置く追加ボタン（骨格表示の切替など）。 */
  headerExtra?: React.ReactNode;
  /** 指定時、この解析結果の骨格を動画の再生位置に合わせて重ねて描く。 */
  skeletonRun?: AnalyzedRun | null;
  isActive: boolean;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  videoUrl: string | null;
  syncOffset: number;
  playbackRate: number;
  drawTool: DrawTool;
  drawColor: string;
  shapes: StrokeShape[];
  onShapesChange: React.Dispatch<React.SetStateAction<StrokeShape[]>>;
  onPickFile: (file: File) => void;
  onSetSyncHere: () => void;
  onVideoEnded: () => void;
}

/** 1本分の動画＋実アスペクト比一致マークアップ Canvas ペイン。 */
const ComparePane: React.FC<ComparePaneProps> = ({
  headerLeft,
  headerExtra,
  skeletonRun = null,
  isActive,
  videoRef,
  videoUrl,
  syncOffset,
  playbackRate,
  drawTool,
  drawColor,
  shapes,
  onShapesChange,
  onPickFile,
  onSetSyncHere,
  onVideoEnded,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const skeletonCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const pane = usePaneHeight();
  const [draftShape, setDraftShape] = useState<StrokeShape | null>(null);
  const [angleBuffer, setAngleBuffer] = useState<Array<{ x: number; y: number }>>([]);
  const [timeSec, setTimeSec] = useState(0);
  const [videoAspect, setVideoAspect] = useState<{ width: number; height: number } | null>(null);
  const [canvasTick, setCanvasTick] = useState(0);

  // 動画差し替え時にアスペクト比・現在時刻・途中入力を初期化する
  useEffect(() => {
    setVideoAspect(null);
    setTimeSec(0);
    setDraftShape(null);
    setAngleBuffer([]);
  }, [videoUrl]);

  // ツールを操作モードへ戻した際は未確定の角度点入力を破棄する
  useEffect(() => {
    if (drawTool === 'none') {
      setDraftShape(null);
      setAngleBuffer([]);
    }
  }, [drawTool]);

  // ウィンドウリサイズやタブ再表示時に Canvas 実サイズを再計測して線ズレを防ぐ
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => {
      setCanvasTick((n) => n + 1);
    });
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [videoUrl]);

  // 図形一覧・ドラッグ中図形を Canvas へ再描画する
  useEffect(() => {
    const canvas = canvasRef.current;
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
    for (const shape of allShapes) {
      drawMarkupShape(ctx, shape, w, h);
    }

    drawAngleDraft(ctx, angleBuffer, drawColor, w, h);
  }, [shapes, draftShape, angleBuffer, drawColor, videoAspect, isActive, canvasTick]);

  /** 動画の現在のコマに合わせて骨格を描く（解析タブと同じ線、前後の解析コマから補間）。 */
  const drawSkeletonAt = (mediaTimeSec: number) => {
    const canvas = skeletonCanvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width));
    const h = Math.max(1, Math.round(rect.height));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, w, h);
    if (!skeletonRun) return;
    const pose = interpolateLandmarksAtTime(skeletonRun.frames, mediaTimeSec);
    if (pose) drawSkeletonOnCanvas(ctx, pose.landmarks, w, h);
  };

  // 骨格の重ね描き: 再生中は動画のコマごと（requestVideoFrameCallback、無ければ rAF）、停止中は時刻変化ごとに描く
  useEffect(() => {
    const v = videoRef.current as
      | (HTMLVideoElement & {
          requestVideoFrameCallback?: (cb: (now: number, meta: { mediaTime: number }) => void) => number;
          cancelVideoFrameCallback?: (id: number) => void;
        })
      | null;
    drawSkeletonAt(v?.currentTime ?? 0);
    if (!v || !skeletonRun || !isActive) return;
    let cancelled = false;
    let rvfcId: number | null = null;
    let rafId = 0;
    if (typeof v.requestVideoFrameCallback === 'function') {
      const onFrame = (_now: number, meta: { mediaTime: number }) => {
        if (cancelled) return;
        drawSkeletonAt(meta.mediaTime);
        rvfcId = v.requestVideoFrameCallback!(onFrame);
      };
      rvfcId = v.requestVideoFrameCallback(onFrame);
    } else {
      const tick = () => {
        if (cancelled) return;
        if (!v.paused) drawSkeletonAt(v.currentTime);
        rafId = requestAnimationFrame(tick);
      };
      rafId = requestAnimationFrame(tick);
    }
    return () => {
      cancelled = true;
      if (rvfcId !== null) v.cancelVideoFrameCallback?.(rvfcId);
      if (rafId) cancelAnimationFrame(rafId);
    };
  }, [skeletonRun, isActive, videoUrl, timeSec, canvasTick, videoAspect]);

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
        onShapesChange((prev) => [
          ...prev,
          { tool: 'angle', color: drawColor, points: next.slice(0, 3) },
        ]);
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

  /** 動画フレーム＋マークアップ線を合成した PNG を保存する。 */
  const handleSaveSnapshot = () => {
    const video = videoRef.current;
    if (!video || video.videoWidth === 0) return;
    const out = document.createElement('canvas');
    out.width = video.videoWidth;
    out.height = video.videoHeight;
    const ctx = out.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, out.width, out.height);
    for (const s of shapes) {
      drawMarkupShape(ctx, s, out.width, out.height);
    }
    void saveCanvasPngWithShare(out, `edgetrace-markup-${timeSec.toFixed(1)}s.png`);
  };

  const handleLoadedMetadata = () => {
    const v = videoRef.current;
    if (!v) return;
    if (v.videoWidth > 0 && v.videoHeight > 0) {
      setVideoAspect({ width: v.videoWidth, height: v.videoHeight });
    }
    v.playbackRate = playbackRate;
    if (syncOffset > 0 && v.currentTime < 0.05) {
      v.currentTime = clampVideoTime(v, syncOffset);
    }
  };

  return (
    <div className="card">
      <div className="card-title">
        {headerLeft}
        <div className="row">
          {headerExtra}
          <label className="btn btn-sm" style={{ cursor: 'pointer' }}>
            動画選択
            <input
              type="file"
              accept="video/*"
              style={{ display: 'none' }}
              onChange={(e) => {
                const file = e.target.files?.[0];
                e.target.value = '';
                if (file) onPickFile(file);
              }}
            />
          </label>
          {videoUrl && (
            <button type="button" className="btn btn-sm" onClick={handleSaveSnapshot}>
              画像保存
            </button>
          )}
        </div>
      </div>

      {!videoUrl ? (
        <label className="upload-zone" style={{ padding: '18px 12px' }}>
          <span>比較する動画を選択</span>
          <input
            type="file"
            accept="video/*"
            onChange={(e) => {
              const file = e.target.files?.[0];
              e.target.value = '';
              if (file) onPickFile(file);
            }}
          />
        </label>
      ) : (
        <>
          <div className="video-stage">
            <div
              ref={viewportRef}
              className="video-viewport"
              style={
                videoAspect
                  ? {
                      width: `min(100%, calc(${pane.heightCss} * ${(videoAspect.width / videoAspect.height).toFixed(5)}))`,
                      aspectRatio: `${videoAspect.width} / ${videoAspect.height}`,
                      maxHeight: pane.heightCss,
                    }
                  : undefined
              }
            >
              <div className="video-track-layer">
                <video
                  key={videoUrl}
                  ref={videoRef}
                  src={videoUrl}
                  playsInline
                  muted
                  preload="metadata"
                  controls={drawTool === 'none'}
                  onLoadedMetadata={handleLoadedMetadata}
                  onTimeUpdate={(e) => setTimeSec(e.currentTarget.currentTime)}
                  onSeeking={(e) => setTimeSec(e.currentTarget.currentTime)}
                  onSeeked={(e) => setTimeSec(e.currentTarget.currentTime)}
                  onEnded={onVideoEnded}
                />
                <canvas ref={skeletonCanvasRef} />
                <canvas
                  ref={canvasRef}
                  className={drawTool !== 'none' ? 'interactive' : ''}
                  onPointerDown={handlePointerDown}
                  onPointerMove={handlePointerMove}
                  onPointerUp={handlePointerUp}
                />
              </div>
            </div>
          </div>
          <ResizeGrip targetRef={viewportRef} pane={pane} />
          <div className="row-between" style={{ marginTop: 8 }}>
            <span className="muted">
              現在 {timeSec.toFixed(2)}s / 同期点 {syncOffset.toFixed(2)}s
            </span>
            <div className="row">
              <button type="button" className="btn btn-sm" onClick={onSetSyncHere}>
                ここを同期点に
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={shapes.length === 0}
                onClick={() => onShapesChange((prev) => prev.slice(0, -1))}
              >
                戻す
              </button>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
