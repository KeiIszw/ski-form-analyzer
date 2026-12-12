/**
 * 3D 姿勢タブ。解析タブで選んでいるコマの姿勢を 3D の人形（マネキン）で表示し、
 * 関節ドラッグ編集・再生速度切替（0.25x / 0.5x / 1x）・現在視点での 3D 動画保存を行える。
 *
 * - 初めて表示した時に、解析結果の 2D 骨格列を `liftRunTo3D`（MotionAGFormer-XS）で 3D 化する。
 *   結果は `poseLifter.ts` でラン ID ごとに共有キャッシュされるため、比較タブとも即時共有される。
 * - 表示時刻は解析タブの再生位置（`timeSec`）に追従する。タブ内のスライダー・コマ送り・再生でも動かせ、
 *   スライダー・コマ送り・一時停止で決めた時刻は `onSeek` で解析タブへ返す（再生中の毎フレームは送らない）。
 * - 関節をドラッグすると、親関節を中心に骨の長さを保ったまま回転し、子孫の関節も一緒に動く。
 *   編集した姿勢はコマごとに保持するが、解析結果や保存データには書き戻さない（表示・3D 動画書き出しには反映）。
 * - 「動画保存」は操作中の three.js シーンのカメラ視点をそのまま固定して描画・録画するため、
 *   プリセット視点だけでなく自由回転・ズームした現在のアングルのまま MP4 / WebM として保存される。
 */

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { AnalyzedRun } from '../types';
import {
  H36M_JOINT_LABELS,
  computePose3DMetrics,
  frameIndexAtTime,
  getPoseAt,
  getPoseTrackEndSec,
  samplePoseAtTime,
  type PoseTrack,
  type Vec3,
} from '../lib/pose3d';
import { getCachedPoseTrack, liftRunTo3D } from '../lib/poseLifter';
import { FIXED_JOINTS, Pose3DScene, VIEW_PRESETS, type ViewPreset } from '../lib/pose3dScene';
import { MARKUP_COLORS, MARKUP_TOOL_OPTIONS, drawMarkupShape, type DrawTool, type StrokeShape } from '../lib/markup';
import { saveBlobWithShare, saveCanvasPngWithShare } from '../lib/saveMedia';
import { useFullscreen } from '../lib/useFullscreen';
import { exportPose3DVideo } from '../lib/videoExporter';
import {
  IconCamera,
  IconDownload,
  IconExitFullscreen,
  IconFirst,
  IconFullscreen,
  IconNextFrame,
  IconPause,
  IconPen,
  IconPlay,
  IconPrevFrame,
  IconUndo,
  IconUndoAll,
  VIEW_PRESET_ICONS,
} from './icons';
import { MarkupCanvas } from './MarkupCanvas';


interface Pose3DTabProps {
  /** タブが表示中か（非表示中は描画ループを止める）。 */
  isActive: boolean;
  /** 解析タブの現在の解析結果。 */
  run: AnalyzedRun | null;
  /** 解析タブの現在の再生位置（秒）。 */
  timeSec: number;
  /** 3D タブで時刻を動かした時に解析タブへ反映するためのコールバック。 */
  onSeek?: (timeSec: number) => void;
}

type LiftState =
  | { status: 'idle' }
  | { status: 'running'; done: number; total: number }
  | { status: 'ready'; track: PoseTrack }
  | { status: 'error'; message: string };

/** 選択可能な再生速度倍率（解析タブ・比較タブと統一）。 */
const PLAYBACK_RATES = [0.25, 0.5, 1.0] as const;

/** スライダーを連続で動かした時、解析タブへのシーク要求をまとめる待ち時間（ミリ秒）。最後の位置だけを送る。 */
const SYNC_DEBOUNCE_MS = 120;

/**
 * 解析タブへシークを送った後、このタブを表示し続けている間に遅れて戻ってくる timeSec を無視する時間（ミリ秒）。
 * キーフレーム間隔の長い動画では解析タブ側のシーク完了に 1〜2 秒かかることがあり、その戻り値で
 * 3D 側の再生位置や直後の再生が巻き戻るのを防ぐ（他タブへ離れた時点で即時リセットする）。
 */
const ECHO_IGNORE_MS = 2500;

export const Pose3DTab: React.FC<Pose3DTabProps> = ({ isActive, run, timeSec, onSeek }) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<Pose3DScene | null>(null);
  /** コマ番号 → 編集後の姿勢。ランが変わったら破棄する。 */
  const editsRef = useRef(new Map<number, Vec3[]>());
  const isActiveRef = useRef(isActive);
  isActiveRef.current = isActive;
  /** 実行中の 3D 化ジョブ。タブ切替では止めず、ラン変更・アンマウント時だけ中止する。 */
  const jobRef = useRef<{ runId: string; controller: AbortController } | null>(null);
  const exportAbortRef = useRef<AbortController | null>(null);

  const [lift, setLift] = useState<LiftState>(() => {
    const cached = run ? getCachedPoseTrack(run.id) : undefined;
    return cached ? { status: 'ready', track: cached } : { status: 'idle' };
  });
  const [viewTime, setViewTime] = useState(timeSec);
  const [selectedJoint, setSelectedJoint] = useState<number | null>(null);
  const [editTick, setEditTick] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState<number>(1);
  const [retryTick, setRetryTick] = useState(0);
  const [isExporting, setIsExporting] = useState(false);
  const [exportProgress, setExportProgress] = useState<{ percent: number; message: string } | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);
  const [showMarkupBar, setShowMarkupBar] = useState(false);
  const [drawTool, setDrawTool] = useState<DrawTool>('none');
  const [drawColor, setDrawColor] = useState<string>(MARKUP_COLORS[0]);
  const [shapes, setShapes] = useState<StrokeShape[]>([]);
  const drawToolRef = useRef(drawTool);
  drawToolRef.current = drawTool;
  const shellRef = useRef<HTMLDivElement | null>(null);
  const fullscreen = useFullscreen(shellRef);

  const track = lift.status === 'ready' ? lift.track : null;

  const viewTimeRef = useRef(viewTime);
  viewTimeRef.current = viewTime;
  const onSeekRef = useRef(onSeek);
  onSeekRef.current = onSeek;
  const lastLocalSeekMsRef = useRef(0);
  const syncTimerRef = useRef<number | null>(null);

  // 他タブへ離れたらシーク戻り無視タイマーを解除し、解析タブでのシークが即座に反映されるようにする
  useEffect(() => {
    if (!isActive) {
      lastLocalSeekMsRef.current = 0;
    }
  }, [isActive]);

  // 解析タブで選んだコマに追従する（3D 再生中・書き出し中・直前に送ったシークの遅れた戻りは無視する）
  useEffect(() => {
    if (isPlaying || isExporting) return;
    if (performance.now() - lastLocalSeekMsRef.current < ECHO_IGNORE_MS) return;
    setViewTime(timeSec);
  }, [timeSec, isPlaying, isExporting]);

  /** 3D タブで決めた時刻を、少し待ってから解析タブへ送る。連続操作中は最後の値だけを送る。 */
  const syncToAnalyze = useCallback(() => {
    lastLocalSeekMsRef.current = performance.now();
    if (syncTimerRef.current !== null) window.clearTimeout(syncTimerRef.current);
    syncTimerRef.current = window.setTimeout(() => {
      syncTimerRef.current = null;
      lastLocalSeekMsRef.current = performance.now();
      onSeekRef.current?.(viewTimeRef.current);
    }, SYNC_DEBOUNCE_MS);
  }, []);

  useEffect(
    () => () => {
      if (syncTimerRef.current !== null) window.clearTimeout(syncTimerRef.current);
      exportAbortRef.current?.abort();
    },
    [],
  );

  // 1. ランが変わったら編集内容・書き出しを破棄し、別ランの 3D 化が走っていれば止める
  useEffect(() => {
    editsRef.current = new Map();
    setSelectedJoint(null);
    setIsPlaying(false);
    setExportError(null);
    exportAbortRef.current?.abort();
    if (jobRef.current && jobRef.current.runId !== run?.id) {
      jobRef.current.controller.abort();
      jobRef.current = null;
    }
    const cached = run ? getCachedPoseTrack(run.id) : undefined;
    setLift(cached ? { status: 'ready', track: cached } : { status: 'idle' });
  }, [run]);

  // 2. タブを表示した時に 3D 化を開始する。比較タブ側で既にキャッシュ済みなら即座に反映する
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

  // アンマウント時は実行中の 3D 化購読を解除する（StrictMode 再マウント時の誤判定防止のため jobRef も空にする）
  useEffect(
    () => () => {
      jobRef.current?.controller.abort();
      jobRef.current = null;
    },
    [],
  );

  const frameIndex = track ? frameIndexAtTime(track, viewTime) : null;
  const frameIndexRef = useRef(frameIndex);
  frameIndexRef.current = frameIndex;

  const basePose = useMemo(
    () => (track && frameIndex !== null && track.valid[frameIndex] ? getPoseAt(track, frameIndex) : null),
    [track, frameIndex],
  );
  // 停止中は編集対象のコマと 1 対 1 で対応させ、再生中はスローでも滑らかに動くよう前後コマを骨長維持で補間する
  const pose = useMemo(() => {
    if (!track) return null;
    if (isPlaying) {
      return samplePoseAtTime(track, viewTime, editsRef.current);
    }
    return (frameIndex !== null ? editsRef.current.get(frameIndex) : undefined) ?? basePose;
    // editTick はドラッグで editsRef が更新されたことを知らせるためのカウンタ
  }, [track, isPlaying, viewTime, basePose, frameIndex, editTick]);

  const isEdited = frameIndex !== null && editsRef.current.has(frameIndex);
  const metrics = useMemo(() => (pose ? computePose3DMetrics(pose) : null), [pose]);

  // 3. three.js シーンをマウント時に生成する
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const scene = new Pose3DScene(container, {
      editable: true,
      onSelect: (joint) => setSelectedJoint(joint),
      onDrag: (nextPose) => {
        const idx = frameIndexRef.current;
        if (idx === null) return;
        editsRef.current.set(idx, nextPose);
        setEditTick((t) => t + 1);
      },
    });
    scene.setActive(isActiveRef.current);
    sceneRef.current = scene;
    return () => {
      scene.dispose();
      sceneRef.current = null;
    };
  }, []);

  // マークアップを描いている間は、指の操作で視点が回ったり関節が動いたりしないようにする
  useEffect(() => {
    if (!isExporting) sceneRef.current?.setInteractive(drawTool === 'none');
  }, [drawTool, isExporting]);

  // 非表示タブでは描画ループを止める（ただし動画書き出し中は描画を維持する）
  useEffect(() => {
    sceneRef.current?.setActive(isActive || isExporting);
  }, [isActive, isExporting]);

  // 他タブへ切り替えた時は通常再生を止め、止めた位置を解析タブへ同期する
  useEffect(() => {
    if (!isActive && isPlaying) {
      setIsPlaying(false);
      syncToAnalyze();
    }
  }, [isActive, isPlaying, syncToAnalyze]);

  // 4. 姿勢・選択の変化をメッシュへ反映する（動画書き出し中は書き出し側が直接描画するため上書きしない）
  useEffect(() => {
    if (isExporting) return;
    sceneRef.current?.setPose(pose, selectedJoint);
  }, [pose, selectedJoint, isExporting]);

  // 5. タブ内再生: 実時間 × playbackRate で進め、末尾で先頭へ戻る
  useEffect(() => {
    if (!isPlaying || !track || !isActive || isExporting) return;
    let rafId = 0;
    let last = performance.now();
    const endSec = getPoseTrackEndSec(track);
    const tick = (now: number) => {
      const dt = ((now - last) / 1000) * playbackRate;
      last = now;
      setViewTime((t) => (t + dt > endSec ? track.startSec : Math.max(track.startSec, t + dt)));
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, track, isActive, playbackRate, isExporting]);

  const setView = useCallback((preset: ViewPreset) => {
    sceneRef.current?.setView(preset);
  }, []);

  const stepFrame = (delta: number) => {
    if (!track || isExporting) return;
    setIsPlaying(false);
    const endSec = getPoseTrackEndSec(track);
    setViewTime((t) => Math.min(endSec, Math.max(track.startSec, t + delta / track.fps)));
    syncToAnalyze();
  };

  const resetFrame = () => {
    if (frameIndex === null || isExporting) return;
    editsRef.current.delete(frameIndex);
    setEditTick((t) => t + 1);
  };

  const resetAll = () => {
    if (isExporting) return;
    editsRef.current = new Map();
    setEditTick((t) => t + 1);
  };

  /** 現在のカメラ視点・選択中の再生速度のまま 3D 姿勢の再生動画を書き出して保存する。 */
  const handleExportVideo = async () => {
    const scene = sceneRef.current;
    if (!scene || !track || !run || isExporting) return;

    const savedTime = viewTimeRef.current;
    const savedSelected = selectedJoint;
    setIsPlaying(false);
    setExportError(null);
    setIsExporting(true);
    scene.setInteractive(false);

    const controller = new AbortController();
    exportAbortRef.current = controller;

    try {
      const endSec = getPoseTrackEndSec(track);
      const exported = await exportPose3DVideo({
        startSec: track.startSec,
        endSec: Math.max(track.startSec + 0.2, endSec),
        playbackRate,
        renderAtTime: (t) => {
          const sampled = samplePoseAtTime(track, t, editsRef.current);
          // 書き出し映像に関節の黄色ハイライトが映り込まないよう選択無しで描画する
          scene.setPose(sampled, null);
          return scene.renderNow();
        },
        onProgress: (percent, message) => {
          if (!controller.signal.aborted) {
            setExportProgress({ percent, message });
          }
        },
        signal: controller.signal,
      });

      if (!controller.signal.aborted) {
        const baseName = (run.fileName || 'ski-run').replace(/\.[^/.]+$/, '');
        const speedTag = playbackRate === 1 ? '' : `_${playbackRate}x`;
        const fileName = `${baseName}_3d${speedTag}.${exported.extension}`;
        const mime = exported.extension === 'mp4' ? 'video/mp4' : 'video/webm';
        await saveBlobWithShare(exported.blob, fileName, mime);
      }
    } catch (err: unknown) {
      if (!controller.signal.aborted && (err as Error)?.name !== 'AbortError') {
        setExportError(err instanceof Error ? err.message : '3D 動画の書き出しに失敗しました。');
      }
    } finally {
      scene.setInteractive(drawToolRef.current === 'none');
      const restoredIdx = frameIndexAtTime(track, savedTime);
      const restoredPose =
        restoredIdx !== null
          ? editsRef.current.get(restoredIdx) ?? (track.valid[restoredIdx] ? getPoseAt(track, restoredIdx) : null)
          : null;
      scene.setPose(restoredPose, savedSelected);
      if (exportAbortRef.current === controller) {
        setIsExporting(false);
        setExportProgress(null);
        exportAbortRef.current = null;
      }
    }
  };

  /** 現在の視点の 3D 描画とマークアップ線を合成した PNG 画像を保存する。 */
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
    ctx.drawImage(src, 0, 0);
    for (const shape of shapes) drawMarkupShape(ctx, shape, out.width, out.height);
    const baseName = (run?.fileName || 'ski-run').replace(/\.[^/.]+$/, '');
    void saveCanvasPngWithShare(out, `${baseName}_3d_${viewTime.toFixed(2)}s.png`);
  };

  const handleToggleMarkupBar = () => {
    setShowMarkupBar((prev) => {
      if (prev) setDrawTool('none');
      return !prev;
    });
  };

  const jumpToStart = () => {
    if (!track || isExporting) return;
    setIsPlaying(false);
    setViewTime(track.startSec);
    syncToAnalyze();
  };

  const fmt = (deg: number) => `${deg.toFixed(0)}°`;
  const endSec = track ? getPoseTrackEndSec(track) : 0;

  return (
    <>
      <div className="card">
        <div className="card-title">
          <span>3D 姿勢</span>
          {track && (
            <span className="muted" style={{ fontVariantNumeric: 'tabular-nums' }}>
              {viewTime.toFixed(2)} 秒
            </span>
          )}
        </div>

        {!run && <p className="muted">解析タブで動画を解析すると、選んだコマの姿勢をここに 3D で表示します。</p>}

        {lift.status === 'running' && (
          <div style={{ marginBottom: 10 }}>
            <div className="row-between muted" style={{ marginBottom: 4 }}>
              <span>2D 骨格から 3D 姿勢を推定中…</span>
              <span>{lift.total > 0 ? `${Math.round((lift.done / lift.total) * 100)}%` : 'モデル読み込み中'}</span>
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${lift.total > 0 ? (lift.done / lift.total) * 100 : 0}%` }} />
            </div>
          </div>
        )}

        {lift.status === 'error' && (
          <div className="warning-banner">
            3D 推定に失敗しました: {lift.message}{' '}
            <button type="button" className="btn btn-sm" onClick={() => setRetryTick((t) => t + 1)}>
              再試行
            </button>
          </div>
        )}

        <div
          ref={shellRef}
          className={`player-fullscreen-shell pose3d-shell ${fullscreen.isPseudoFullscreen ? 'is-pseudo-fullscreen' : ''}`}
        >
        <div className="pose3d-viewport" ref={containerRef}>
          <MarkupCanvas
            className="pose3d-markup-canvas"
            drawTool={drawTool}
            drawColor={drawColor}
            shapes={shapes}
            onShapesChange={setShapes}
          />
          {track && !pose && !isExporting && (
            <div className="pose3d-overlay muted">このコマは骨格が検出されていません</div>
          )}
          {track && pose && !isExporting && drawTool === 'none' && (
            <div className="pose3d-hint">
              {selectedJoint !== null ? `選択中: ${H36M_JOINT_LABELS[selectedJoint]}` : '関節をドラッグして動かせます'}
              {selectedJoint !== null && FIXED_JOINTS.has(selectedJoint) && '（この関節は固定）'}
            </div>
          )}
        </div>

        {track && (
          <>
            <div className="playback-bar">
              <div className="playback-transport">
                <button
                  type="button"
                  className="btn btn-icon"
                  disabled={isExporting}
                  aria-label="最初に戻る"
                  title="最初に戻る"
                  onClick={jumpToStart}
                >
                  <IconFirst />
                </button>
                <button
                  type="button"
                  className="btn btn-icon"
                  disabled={isExporting}
                  aria-label="1コマ戻る"
                  title="1コマ戻る"
                  onClick={() => stepFrame(-1)}
                >
                  <IconPrevFrame />
                </button>
                <button
                  type="button"
                  className={`btn btn-icon ${isPlaying ? 'btn-primary' : ''}`}
                  disabled={isExporting}
                  aria-label={isPlaying ? '一時停止' : '再生'}
                  title={isPlaying ? '一時停止' : '再生'}
                  onClick={() => {
                    // 一時停止した位置を解析タブへ反映する
                    if (isPlaying) syncToAnalyze();
                    setIsPlaying(!isPlaying);
                  }}
                >
                  {isPlaying ? <IconPause /> : <IconPlay />}
                </button>
                <button
                  type="button"
                  className="btn btn-icon"
                  disabled={isExporting}
                  aria-label="1コマ進む"
                  title="1コマ進む"
                  onClick={() => stepFrame(1)}
                >
                  <IconNextFrame />
                </button>
              </div>

              <div className="row">
                {(Object.keys(VIEW_PRESETS) as ViewPreset[]).map((key) => {
                  const Icon = VIEW_PRESET_ICONS[key];
                  return (
                    <button
                      key={key}
                      type="button"
                      className="btn btn-icon"
                      disabled={isExporting}
                      aria-label={VIEW_PRESETS[key].label}
                      title={VIEW_PRESETS[key].label}
                      onClick={() => setView(key)}
                    >
                      <Icon />
                    </button>
                  );
                })}
                <button
                  type="button"
                  className="btn btn-icon"
                  disabled={!isEdited || isExporting}
                  aria-label="このコマの関節編集を元に戻す"
                  title="このコマの関節編集を元に戻す"
                  onClick={resetFrame}
                >
                  <IconUndo />
                </button>
                {editsRef.current.size > 1 && (
                  <button
                    type="button"
                    className="btn btn-icon"
                    disabled={isExporting}
                    aria-label="すべてのコマの関節編集を元に戻す"
                    title="すべてのコマの関節編集を元に戻す"
                    onClick={resetAll}
                  >
                    <IconUndoAll />
                  </button>
                )}
                <button
                  type="button"
                  className={`btn btn-icon ${showMarkupBar ? 'btn-primary' : ''}`}
                  aria-expanded={showMarkupBar}
                  aria-label="マークアップ"
                  title="マークアップ"
                  onClick={handleToggleMarkupBar}
                >
                  <IconPen />
                </button>
              </div>

              <div className="playback-speed-group" aria-label="再生速度と出力">
                {PLAYBACK_RATES.map((rate) => (
                  <button
                    key={rate}
                    type="button"
                    className={`btn btn-chip ${playbackRate === rate ? 'active' : ''}`}
                    disabled={isExporting}
                    onClick={() => setPlaybackRate(rate)}
                  >
                    {rate}x
                  </button>
                ))}
                <button
                  type="button"
                  className="btn btn-icon"
                  disabled={isExporting}
                  onClick={handleSaveSnapshot}
                  aria-label="現在のコマを画像保存"
                  title="現在のコマを画像保存（PNG）"
                >
                  <IconCamera />
                </button>
                <button
                  type="button"
                  className="btn btn-icon"
                  disabled={isExporting}
                  onClick={() => void handleExportVideo()}
                  aria-label="3D動画を保存"
                  title="現在の視点・再生速度で 3D 再生動画を保存"
                >
                  <IconDownload />
                </button>
                <button
                  type="button"
                  className={`btn btn-icon ${fullscreen.isAnyFullscreen ? 'btn-primary' : ''}`}
                  onClick={() => void fullscreen.toggle()}
                  aria-label={fullscreen.isAnyFullscreen ? '全画面を終了' : '全画面表示'}
                  title={fullscreen.isAnyFullscreen ? '全画面を終了' : '全画面表示'}
                >
                  {fullscreen.isAnyFullscreen ? <IconExitFullscreen /> : <IconFullscreen />}
                </button>
              </div>
            </div>

            {showMarkupBar && (
              <div className="markup-bar" role="toolbar" aria-label="3Dタブのマークアップバー">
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
                  disabled={shapes.length === 0}
                  onClick={() => setShapes((prev) => prev.slice(0, -1))}
                >
                  戻す
                </button>
                <button type="button" className="btn btn-sm" disabled={shapes.length === 0} onClick={() => setShapes([])}>
                  全消去
                </button>
              </div>
            )}

            <input
              type="range"
              className="pose3d-slider"
              min={track.startSec}
              max={endSec}
              step={1 / track.fps}
              disabled={isExporting}
              value={Math.min(endSec, Math.max(track.startSec, viewTime))}
              onChange={(e) => {
                setIsPlaying(false);
                setViewTime(Number(e.target.value));
                syncToAnalyze();
              }}
              aria-label="表示するコマ"
            />
          </>
        )}
        </div>

        {track && (
          <>

            {isExporting && exportProgress && (
              <div style={{ marginTop: 10 }}>
                <div className="row-between muted" style={{ marginBottom: 4 }}>
                  <span>{exportProgress.message}</span>
                  <div className="row">
                    <span>{exportProgress.percent}%</span>
                    <button
                      type="button"
                      className="btn btn-sm btn-danger"
                      onClick={() => exportAbortRef.current?.abort()}
                    >
                      中止
                    </button>
                  </div>
                </div>
                <div className="progress-track">
                  <div className="progress-fill" style={{ width: `${exportProgress.percent}%` }} />
                </div>
              </div>
            )}

            {exportError && (
              <div className="warning-banner" style={{ marginTop: 10 }}>
                {exportError}
              </div>
            )}
          </>
        )}
      </div>

      {metrics && (
        <div className="card">
          <div className="card-title">
            <span>3D 角度{isEdited ? '（編集後）' : ''}</span>
          </div>
          <div className="metrics-grid">
            <div className="metric-box">
              <div className="metric-label">膝の角度 左 / 右</div>
              <div className="metric-value">
                {fmt(metrics.leftKneeDeg)} / {fmt(metrics.rightKneeDeg)}
              </div>
              <div className="metric-sub">180° で伸びきり</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">股関節の角度 左 / 右</div>
              <div className="metric-value">
                {fmt(metrics.leftHipDeg)} / {fmt(metrics.rightHipDeg)}
              </div>
              <div className="metric-sub">肩-腰-膝、小さいほど深く曲げている</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">上体の傾き</div>
              <div className="metric-value">{fmt(metrics.trunkLeanDeg)}</div>
              <div className="metric-sub">画面の上方向に対する骨盤→胸の角度</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">外向（肩と腰のねじれ）</div>
              <div className="metric-value">{fmt(metrics.counterRotationDeg)}</div>
              <div className="metric-sub">上から見た肩ラインと腰ラインの角度差</div>
            </div>
          </div>
          <p className="muted" style={{ marginTop: 10, marginBottom: 0 }}>
            3D は1台のカメラ映像から AI（MotionAGFormer）で奥行きを推定した参考値です。特に奥行き方向は誤差を含みます（正面・追い撮りでは、脛の前傾を映像での脛の縮み方から補正しています）。
          </p>
        </div>
      )}
    </>
  );
};
