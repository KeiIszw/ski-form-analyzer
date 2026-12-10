/**
 * 「解析（Analyze）」タブコンポーネント。
 *
 * ローカル動画の選択 → 解析区間のトリミング → ブラウザ内 AI 骨格解析 →
 * オーバーレイ付きスロー再生・時系列グラフ・ターン一覧・コーチング表示・履歴保存
 * までの一連のフローを提供する。
 */

import React, { useEffect, useMemo, useRef, useState } from 'react';
import type {
  AnalysisSettings,
  AnalyzedRun,
  CameraViewAngle,
  FrameMetrics,
  TurnSegment,
} from '../types';
import { drawSkeletonOnCanvas } from '../lib/motionPhoto';
import { analyzeVideoRange, type AnalysisProgress } from '../lib/poseEngine';
import {
  IDENTITY_VIEWPORT,
  buildSmoothedTrackingCamera,
  interpolateLandmarksAtTime,
  sampleTrackingViewport,
} from '../lib/trackingView';

interface AnalyzeTabProps {
  /** タブが現在表示中か（非表示時は動画再生と rAF ループを一時停止する）。 */
  isActive: boolean;
  /** 共有中の動画 Blob URL（他タブと共有）。 */
  videoUrl: string | null;
  /** 共有中の動画ファイル名。 */
  videoFileName: string;
  /** 動画選択時のコールバック。 */
  onSelectVideo: (file: File) => void;
  /** 現在の解析結果。 */
  currentRun: AnalyzedRun | null;
  /** `currentRun` が現在表示中の `videoUrl` を解析したものと一致するか。 */
  runMatchesVideo: boolean;
  /** 解析完了時のコールバック（履歴保存を含む）。 */
  onRunAnalyzed: (run: AnalyzedRun) => void;
  /** 指定ターン区間で Motion Photo タブへ遷移するコールバック。 */
  onJumpToMotionPhoto: (startSec: number, endSec: number) => void;
}

/** スマホでも安全に完走しやすい推奨最大区間長（秒）。 */
const RECOMMENDED_MAX_RANGE_SEC = 20;

/** 30fps 動画向けの標準1コマ送り幅（秒）。 */
const FRAME_STEP_SEC = 1 / 30;

export const AnalyzeTab: React.FC<AnalyzeTabProps> = ({
  isActive,
  videoUrl,
  videoFileName,
  onSelectVideo,
  currentRun,
  runMatchesVideo,
  onRunAnalyzed,
  onJumpToMotionPhoto,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const [durationSec, setDurationSec] = useState(0);
  const [videoAspect, setVideoAspect] = useState<{ width: number; height: number } | null>(null);
  const [currentTimeSec, setCurrentTimeSec] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(0.5);
  const [showSkeleton, setShowSkeleton] = useState(true);
  const [centerTrack, setCenterTrack] = useState(true);
  const [trackZoom, setTrackZoom] = useState<1.0 | 1.35>(1.0);
  const [targetPoint, setTargetPoint] = useState<{ x: number; y: number } | null>(null);

  const [startSec, setStartSec] = useState(0);
  const [endSec, setEndSec] = useState(15);
  const [sampleFps, setSampleFps] = useState(12);
  const [cameraView, setCameraView] = useState<CameraViewAngle>('rear');
  const [modelVariant, setModelVariant] = useState<'lite' | 'full'>('full');

  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [progress, setProgress] = useState<AnalysisProgress | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // 動画切り替え時に実行中の解析を安全に中断し、メタデータ・区間・初期ロックオン座標を初期化する
  useEffect(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsAnalyzing(false);
    setProgress(null);
    setDurationSec(0);
    setVideoAspect(null);
    setCurrentTimeSec(0);
    setIsPlaying(false);
    setTargetPoint(null);
    setErrorMsg(null);
    if (videoRef.current && videoUrl) {
      videoRef.current.pause();
      videoRef.current.currentTime = 0;
      videoRef.current.load();
    }
  }, [videoUrl]);

  // 再生速度の反映
  useEffect(() => {
    if (videoRef.current) {
      videoRef.current.playbackRate = playbackRate;
    }
  }, [playbackRate]);

  // 他タブへ切り替えた際は再生と rAF 更新を停止してリソースを節約する
  useEffect(() => {
    if (!isActive && isPlaying) {
      videoRef.current?.pause();
      setIsPlaying(false);
    }
  }, [isActive, isPlaying]);

  // 再生中は requestAnimationFrame で高頻度に再生時刻を同期し、追尾カメラと骨格を滑らかに更新する
  useEffect(() => {
    if (!isPlaying || !isActive) return;
    let rafId = 0;
    const tick = () => {
      if (videoRef.current) {
        setCurrentTimeSec(videoRef.current.currentTime);
      }
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [isPlaying, isActive]);

  /** 現在表示中の動画と一致する解析結果のみ動画オーバーレイ・追尾の対象とする。 */
  const activeVideoRun = runMatchesVideo ? currentRun : null;

  /** 解析結果から生成したスキーヤー中央自動追尾カメラ軌跡。 */
  const trackingCamera = useMemo(() => {
    if (!activeVideoRun || activeVideoRun.frames.length === 0) return [];
    return buildSmoothedTrackingCamera(activeVideoRun.frames, trackZoom);
  }, [activeVideoRun, trackZoom]);

  /** 現在時刻の追尾ビューポート（解析中・追尾 OFF・未解析時は等倍全体）。 */
  const activeViewport = useMemo(() => {
    if (isAnalyzing || !centerTrack || trackingCamera.length === 0) return IDENTITY_VIEWPORT;
    return sampleTrackingViewport(trackingCamera, currentTimeSec);
  }, [isAnalyzing, centerTrack, trackingCamera, currentTimeSec]);

  /** 現在時刻に合わせて前後フレームから補間した骨格データと代表メトリクス。 */
  const interpolatedPose = useMemo(() => {
    if (!activeVideoRun || activeVideoRun.frames.length === 0) return null;
    return interpolateLandmarksAtTime(activeVideoRun.frames, currentTimeSec);
  }, [activeVideoRun, currentTimeSec]);

  /** HUD 数値表示用の現在フレームメトリクス。 */
  const activeFrame: FrameMetrics | null = interpolatedPose?.nearestFrame ?? null;

  // 動画の現在フレームに合わせて補間済み骨格オーバーレイを描画する（ズーム倍率に応じて線幅を補正）
  useEffect(() => {
    const canvas = overlayCanvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    const w = video.videoWidth || 640;
    const h = video.videoHeight || 360;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, w, h);

    if (!isAnalyzing && showSkeleton && interpolatedPose) {
      drawSkeletonOnCanvas(
        ctx,
        interpolatedPose.landmarks,
        w,
        h,
        0,
        0.92,
        1 / activeViewport.scale,
      );
    }
  }, [isAnalyzing, interpolatedPose, showSkeleton, currentTimeSec, activeViewport.scale]);

  const handleLoadedMetadata = () => {
    const v = videoRef.current;
    if (!v || !Number.isFinite(v.duration)) return;
    const dur = Math.round(v.duration * 10) / 10;
    setDurationSec(dur);
    if (v.videoWidth > 0 && v.videoHeight > 0) {
      setVideoAspect({ width: v.videoWidth, height: v.videoHeight });
    }
    setStartSec(0);
    setEndSec(Math.min(dur, RECOMMENDED_MAX_RANGE_SEC));
    v.playbackRate = playbackRate;
  };

  /** 等倍表示中の動画タップで、解析対象スキーヤーの初期ロックオン位置を指定する。 */
  const handleViewportClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (isAnalyzing) return;
    // 追尾ズーム表示中は座標誤指定を避けるため等倍表示時のみロックオン変更を受け付ける
    if (centerTrack && trackingCamera.length > 0) return;
    const el = viewportRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    setTargetPoint({ x, y });
  };

  const handleRunAnalysis = async () => {
    if (!videoUrl) return;
    // 再解析時に再生中デコーダと競合しないよう即一時停止し、進行中ジョブがあれば中断する
    abortRef.current?.abort();
    if (videoRef.current) {
      videoRef.current.pause();
    }
    setIsPlaying(false);
    setErrorMsg(null);
    setIsAnalyzing(true);
    const controller = new AbortController();
    abortRef.current = controller;

    const settings: AnalysisSettings = {
      startSec,
      endSec: Math.max(startSec + 0.5, endSec),
      sampleFps,
      modelVariant,
      cameraView,
      initialTargetPoint: targetPoint,
    };

    try {
      const run = await analyzeVideoRange(
        videoUrl,
        videoFileName || 'ski-run.mp4',
        settings,
        (p) => {
          // 動画切り替えで中断された旧ジョブの進捗で画面を上書きしない
          if (!controller.signal.aborted) {
            setProgress(p);
          }
        },
        controller.signal,
        videoRef.current,
      );
      if (!controller.signal.aborted) {
        onRunAnalyzed(run);
        if (run.summary.detectionRatePct > 0) {
          setCenterTrack(true);
        }
        // 解析終了後はすぐ確認再生できるよう開始位置へ戻す
        seekTo(settings.startSec);
      }
    } catch (err) {
      if (!controller.signal.aborted && (err as Error).name !== 'AbortError') {
        setErrorMsg(
          err instanceof Error ? err.message : '解析中に予期しないエラーが発生しました。',
        );
      }
    } finally {
      if (abortRef.current === controller) {
        setIsAnalyzing(false);
        abortRef.current = null;
      }
    }
  };

  const handleCancel = () => {
    abortRef.current?.abort();
  };

  const togglePlay = () => {
    const v = videoRef.current;
    if (!v || isAnalyzing) return;
    if (v.paused || v.ended) {
      if (v.ended || (Number.isFinite(v.duration) && v.currentTime >= v.duration - 0.05)) {
        v.currentTime = startSec;
      }
      v.playbackRate = playbackRate;
      void v.play().catch(() => {
        setIsPlaying(false);
      });
    } else {
      v.pause();
    }
  };

  const handleStop = () => {
    const v = videoRef.current;
    if (!v || isAnalyzing) return;
    v.pause();
    setIsPlaying(false);
    seekTo(startSec);
  };

  const stepFrame = (deltaSec: number) => {
    const v = videoRef.current;
    if (!v) return;
    v.pause();
    const maxSec = Number.isFinite(v.duration) && v.duration > 0 ? v.duration : durationSec;
    v.currentTime = Math.max(0, Math.min(maxSec, v.currentTime + deltaSec));
  };

  const seekTo = (sec: number) => {
    const v = videoRef.current;
    if (!v) return;
    const maxSec = Number.isFinite(v.duration) && v.duration > 0 ? v.duration : durationSec;
    const clamped = Math.max(0, Math.min(maxSec, sec));
    v.currentTime = clamped;
    setCurrentTimeSec(clamped);
  };

  const rangeLength = Math.max(0, endSec - startSec);

  return (
    <>
      <div className="card">
        <div className="card-title">
          <span>1. スキー動画を選択（端末内で完結）</span>
          {videoUrl && (
            <label className="btn btn-sm" style={{ cursor: 'pointer' }}>
              動画を変更
              <input
                type="file"
                accept="video/*"
                style={{ display: 'none' }}
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  e.target.value = '';
                  if (file) onSelectVideo(file);
                }}
              />
            </label>
          )}
        </div>

        {!videoUrl ? (
          <label className="upload-zone">
            <strong>タップしてカメラロール／ファイルから動画を選択</strong>
            <span className="muted">
              MP4 / MOV 対応・サーバー送信なし（すべてブラウザ内で解析します）
            </span>
            <input
              type="file"
              accept="video/*"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) onSelectVideo(file);
              }}
            />
          </label>
        ) : (
          <>
            <div className={activeVideoRun ? 'video-with-gauge' : undefined}>
              <div className="video-stage">
                <div
                  ref={viewportRef}
                  className={`video-viewport ${!(centerTrack && trackingCamera.length > 0) ? 'tap-selectable' : ''}`}
                  style={
                    videoAspect
                      ? {
                          width: `min(100%, calc(62dvh * ${(videoAspect.width / videoAspect.height).toFixed(5)}))`,
                          aspectRatio: `${videoAspect.width} / ${videoAspect.height}`,
                        }
                      : undefined
                  }
                  onClick={handleViewportClick}
                  title={
                    centerTrack && trackingCamera.length > 0
                      ? undefined
                      : '動画上のスキーヤーをタップすると初期ロックオン位置を指定できます'
                  }
                >
                  <div
                    className="video-track-layer"
                    style={
                      activeViewport.scale > 1.001
                        ? {
                            transform: `scale(${activeViewport.scale.toFixed(4)}) translate(${(-activeViewport.cropX * 100).toFixed(3)}%, ${(-activeViewport.cropY * 100).toFixed(3)}%)`,
                          }
                        : undefined
                    }
                  >
                    <video
                      key={videoUrl}
                      ref={videoRef}
                      src={videoUrl}
                      playsInline
                      muted
                      preload="auto"
                      onLoadedMetadata={handleLoadedMetadata}
                      onTimeUpdate={(e) => setCurrentTimeSec(e.currentTarget.currentTime)}
                      onSeeked={(e) => setCurrentTimeSec(e.currentTarget.currentTime)}
                      onPlay={() => setIsPlaying(true)}
                      onPause={() => setIsPlaying(false)}
                      onEnded={() => setIsPlaying(false)}
                    />
                    <canvas ref={overlayCanvasRef} />
                  </div>

                  {targetPoint && !(centerTrack && trackingCamera.length > 0) && (
                    <div
                      className="target-reticle"
                      style={{
                        left: `${targetPoint.x * 100}%`,
                        top: `${targetPoint.y * 100}%`,
                      }}
                    />
                  )}
                </div>

                {(activeFrame?.detected || activeViewport.scale > 1.02) && (
                  <div className="hud-overlay">
                    {activeViewport.scale > 1.02 && (
                      <span className="hud-pill">追尾 {activeViewport.scale.toFixed(1)}x</span>
                    )}
                    {activeFrame?.detected && (
                      <>
                        <span className="hud-pill">内傾 {activeFrame.bodyInclinationDeg}°</span>
                        <span className="hud-pill">外向傾 {activeFrame.angulationDeg}°</span>
                        <span className="hud-pill">膝 {activeFrame.kneeFlexionDeg}°</span>
                      </>
                    )}
                  </div>
                )}
              </div>

              {activeVideoRun && (
                <VerticalInclinationGauge
                  frames={activeVideoRun.frames}
                  turns={activeVideoRun.turns}
                  currentTimeSec={currentTimeSec}
                  currentInclinationDeg={activeFrame?.detected ? activeFrame.bodyInclinationDeg : null}
                  onSeek={seekTo}
                />
              )}
            </div>

            <div className="playback-bar">
              <div className="playback-transport">
                <button
                  type="button"
                  className="btn btn-icon"
                  disabled={isAnalyzing}
                  onClick={() => stepFrame(-FRAME_STEP_SEC)}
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
                  disabled={isAnalyzing}
                  onClick={togglePlay}
                  aria-label={isPlaying ? '一時停止' : '再生'}
                  title={isPlaying ? '一時停止' : '再生'}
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
                  disabled={isAnalyzing}
                  onClick={handleStop}
                  aria-label="停止（開始位置へ戻る）"
                  title="停止（開始位置へ戻る）"
                >
                  <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                    <rect x="6" y="6" width="12" height="12" rx="1.8" />
                  </svg>
                </button>
                <button
                  type="button"
                  className="btn btn-icon"
                  disabled={isAnalyzing}
                  onClick={() => stepFrame(FRAME_STEP_SEC)}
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
                {trackingCamera.length > 0 && (
                  <>
                    <button
                      type="button"
                      className={`btn btn-chip ${centerTrack ? 'active' : ''}`}
                      onClick={() => setCenterTrack((prev) => !prev)}
                    >
                      {centerTrack ? '中央追尾 ON' : '全体表示'}
                    </button>
                    {centerTrack && (
                      <button
                        type="button"
                        className={`btn btn-chip ${trackZoom > 1.1 ? 'active' : ''}`}
                        onClick={() => setTrackZoom((z) => (z === 1.0 ? 1.35 : 1.0))}
                      >
                        {trackZoom > 1.1 ? '拡大ズーム' : '標準ズーム'}
                      </button>
                    )}
                  </>
                )}
                <label className="row muted" style={{ cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={showSkeleton}
                    onChange={(e) => setShowSkeleton(e.target.checked)}
                  />
                  骨格表示
                </label>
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

            {!(centerTrack && trackingCamera.length > 0) && (
              <div className="row-between muted" style={{ marginTop: 6 }}>
                <span>
                  {targetPoint
                    ? `初期ロックオン指定済み (${Math.round(targetPoint.x * 100)}%, ${Math.round(targetPoint.y * 100)}%) — この周辺を中央トリミングして検出します`
                    : '任意: 動画上のスキーヤーをタップすると初回から周辺を中央トリミングして追尾できます'}
                </span>
                {targetPoint && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => setTargetPoint(null)}
                  >
                    解除
                  </button>
                )}
              </div>
            )}

            {durationSec > 0 && (
              <div style={{ marginTop: 12 }}>
                <div className="range-row">
                  <span>開始位置</span>
                  <input
                    type="range"
                    min={0}
                    max={Math.max(0.5, durationSec - 0.5)}
                    step={0.1}
                    value={startSec}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      setStartSec(val);
                      if (val >= endSec - 0.5) setEndSec(Math.min(durationSec, val + 1));
                      seekTo(val);
                    }}
                  />
                  <span>{startSec.toFixed(1)}s</span>
                </div>
                <div className="range-row">
                  <span>終了位置</span>
                  <input
                    type="range"
                    min={Math.min(durationSec, startSec + 0.5)}
                    max={durationSec}
                    step={0.1}
                    value={endSec}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      setEndSec(val);
                      seekTo(val);
                    }}
                  />
                  <span>{endSec.toFixed(1)}s</span>
                </div>

                <div className="row" style={{ marginTop: 6 }}>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => {
                      const nextStart = Math.max(0, Math.min(currentTimeSec, Math.max(0, durationSec - 0.5)));
                      setStartSec(nextStart);
                      if (endSec < nextStart + 0.5) {
                        setEndSec(Math.min(durationSec, nextStart + 0.5));
                      }
                    }}
                  >
                    現在位置を開始点に
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => {
                      const nextEnd = Math.min(durationSec, Math.max(0.5, currentTimeSec));
                      setEndSec(nextEnd);
                      if (startSec > nextEnd - 0.5) {
                        setStartSec(Math.max(0, nextEnd - 0.5));
                      }
                    }}
                  >
                    現在位置を終了点に
                  </button>
                  <span className="muted">解析長: {rangeLength.toFixed(1)}秒</span>
                </div>

                {rangeLength > RECOMMENDED_MAX_RANGE_SEC && (
                  <div className="warning-banner" style={{ marginTop: 8 }}>
                    スマホでは {RECOMMENDED_MAX_RANGE_SEC} 秒以内に絞るとメモリ不足を防ぎ高速に解析できます。
                  </div>
                )}

                <div className="row" style={{ marginTop: 10 }}>
                  <select
                    className="select-input"
                    value={sampleFps}
                    onChange={(e) => setSampleFps(Number(e.target.value))}
                    aria-label="解析FPS"
                  >
                    <option value={10}>10 fps（高速・省メモリ）</option>
                    <option value={12}>12 fps（標準）</option>
                    <option value={20}>20 fps（滑らか）</option>
                  </select>
                  <select
                    className="select-input"
                    value={cameraView}
                    onChange={(e) => setCameraView(e.target.value as CameraViewAngle)}
                    aria-label="撮影視点（左右判定）"
                  >
                    <option value="rear">後ろ・画面基準（左傾=左ターン）</option>
                    <option value="front">正面撮影（本人左右に反転補正）</option>
                  </select>
                  <select
                    className="select-input"
                    value={modelVariant}
                    onChange={(e) => setModelVariant(e.target.value as 'lite' | 'full')}
                    aria-label="AIモデル精度"
                  >
                    <option value="full">DEIMv2-N + ViTPose-Base（最高精度・推奨）</option>
                    <option value="lite">DEIMv2-N + RTMPose-M Body7（高速・足先付き）</option>
                  </select>
                </div>

                <div className="row" style={{ marginTop: 12 }}>
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={isAnalyzing}
                    onClick={handleRunAnalysis}
                  >
                    {isAnalyzing ? '解析中…' : 'AIフォーム解析を実行'}
                  </button>
                  {isAnalyzing && (
                    <button type="button" className="btn btn-danger" onClick={handleCancel}>
                      中止
                    </button>
                  )}
                </div>

                {isAnalyzing && progress && (
                  <div style={{ marginTop: 10 }}>
                    <div className="row-between muted" style={{ marginBottom: 4 }}>
                      <span>{progress.message}</span>
                      <span>{progress.percent}%</span>
                    </div>
                    <div className="progress-track">
                      <div className="progress-fill" style={{ width: `${progress.percent}%` }} />
                    </div>
                  </div>
                )}

                {errorMsg && (
                  <div className="error-banner" style={{ marginTop: 10 }}>
                    {errorMsg}
                  </div>
                )}
              </div>
            )}
          </>
        )}
      </div>

      {currentRun && (
        <>
          {!runMatchesVideo && (
            <div className="warning-banner">
              履歴ラン「{currentRun.fileName}」の解析結果を表示中です（現在選択中の動画とは別ランのため、動画上への骨格・追尾重ね表示はオフにしています）。
            </div>
          )}

          <div className="card">
            <div className="card-title">
              <span>2. フォーム解析サマリー</span>
              <span className="muted">検出率 {currentRun.summary.detectionRatePct}%</span>
            </div>
            <div className="metrics-grid">
              <div className="metric-box">
                <div className="metric-label">総合スコア</div>
                <div className="metric-value" style={{ color: 'var(--accent)' }}>
                  {currentRun.summary.overallScore}
                  <span style={{ fontSize: '0.8rem', fontWeight: 400 }}> / 100</span>
                </div>
                <div className="metric-sub">検出ターン {currentRun.summary.turnCount} 回</div>
              </div>
              <div className="metric-box">
                <div className="metric-label">左右対称性</div>
                <div className="metric-value" style={{ color: 'var(--emerald)' }}>
                  {currentRun.summary.symmetryScore}%
                </div>
                <div className="metric-sub">
                  左 {currentRun.summary.avgLeftMaxInclinationDeg}° / 右{' '}
                  {currentRun.summary.avgRightMaxInclinationDeg}°
                </div>
              </div>
              <div className="metric-box">
                <div className="metric-label">平均外向傾</div>
                <div className="metric-value">{currentRun.summary.avgAngulationDeg}°</div>
                <div className="metric-sub">理想目安: 10〜25°</div>
              </div>
              <div className="metric-box">
                <div className="metric-label">膝屈曲 / 肩傾き</div>
                <div className="metric-value">{currentRun.summary.avgKneeFlexionDeg}°</div>
                <div className="metric-sub">
                  肩傾き {currentRun.summary.avgShoulderTiltDeg}°・平均{' '}
                  {currentRun.summary.avgTurnDurationSec}s/ターン
                </div>
              </div>
            </div>
          </div>

          {currentRun.turns.length > 0 && (
            <div className="card">
              <div className="card-title">
                <span>3. 検出ターン一覧（{currentRun.turns.length} ターン）</span>
              </div>
              <div className="turn-grid">
                {currentRun.turns.map((turn) => (
                  <div key={turn.id} className="turn-card">
                    <div className="row-between">
                      <span
                        className={turn.direction === 'left' ? 'turn-dir-left' : 'turn-dir-right'}
                      >
                        #{turn.id} {turn.direction === 'left' ? '左ターン' : '右ターン'}
                      </span>
                      <span className="muted">{turn.durationSec}s</span>
                    </div>
                    <div className="muted">
                      最大内傾 {turn.maxInclinationDeg}° / 外向傾 {turn.avgAngulationDeg}°
                    </div>
                    <div className="muted">最小膝角 {turn.minKneeAngleDeg}°</div>
                    <div className="row" style={{ marginTop: 4 }}>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => seekTo(turn.peakSec)}
                      >
                        ピークを見る
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => onJumpToMotionPhoto(turn.startSec, turn.endSec)}
                      >
                        分解写真
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="card">
            <div className="card-title">
              <span>4. 優先改善ポイント & 雪上ドリル</span>
            </div>
            <div className="coaching-list">
              {currentRun.coaching.map((item, idx) => (
                <div key={`${item.category}-${idx}`} className={`coaching-item ${item.severity}`}>
                  <div className="coaching-cat">{item.category}</div>
                  <div className="coaching-title">{item.title}</div>
                  <div className="muted">{item.observation}</div>
                  <div className="coaching-drill">
                    <strong>推奨ドリル:</strong> {item.drill}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </>
      )}
    </>
  );
};

/**
 * 動画の横に並べて表示する縦型の内傾角ゲージ／タイムライン。
 *
 * 縦軸を時間（上=開始、下=終了）、横軸を内傾角（左=左傾き、中央=0°、右=右傾き）に取ることで、
 * ゲレンデを滑り降りる S 字シュプールと同じ直感的な向きでフォーム変化を確認できる。
 * 縦方向の任意位置をクリック／タップするとその時刻へシークする。
 */
const VerticalInclinationGauge: React.FC<{
  frames: FrameMetrics[];
  turns: TurnSegment[];
  currentTimeSec: number;
  currentInclinationDeg: number | null;
  onSeek: (sec: number) => void;
}> = ({ frames, turns, currentTimeSec, currentInclinationDeg, onSeek }) => {
  if (frames.length < 2) {
    return (
      <div className="vertical-gauge-panel">
        <div className="vertical-gauge-header">
          <div className="vertical-gauge-title">内傾角</div>
          <div className="muted">--</div>
        </div>
      </div>
    );
  }

  const width = 120;
  const height = 360;
  const padX = 10;
  const padY = 8;
  const minT = frames[0].timeSec;
  const maxT = Math.max(minT + 0.1, frames[frames.length - 1].timeSec);
  const detectedFrames = frames.filter((f) => f.detected);
  const maxAbsDeg = Math.max(
    35,
    ...detectedFrames.map((f) => Math.abs(f.bodyInclinationDeg)),
  );

  // 横軸: 中央が 0°、左が負（左傾き）、右が正（右傾き）
  const toX = (deg: number) => width / 2 + (deg / maxAbsDeg) * (width / 2 - padX);
  // 縦軸: 上が開始時刻、下が終了時刻
  const toY = (t: number) => padY + ((t - minT) / (maxT - minT)) * (height - padY * 2);

  const pathD = detectedFrames
    .map(
      (f, idx) =>
        `${idx === 0 ? 'M' : 'L'} ${toX(f.bodyInclinationDeg).toFixed(1)} ${toY(f.timeSec).toFixed(1)}`,
    )
    .join(' ');

  const clampedTime = Math.max(minT, Math.min(maxT, currentTimeSec));
  const cursorY = toY(clampedTime);
  const cursorX =
    currentInclinationDeg !== null ? toX(currentInclinationDeg) : width / 2;

  const handleSvgClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    onSeek(minT + ratio * (maxT - minT));
  };

  const dirClass =
    currentInclinationDeg === null
      ? ''
      : currentInclinationDeg < -2
        ? 'left'
        : currentInclinationDeg > 2
          ? 'right'
          : '';
  const valueLabel =
    currentInclinationDeg === null
      ? '--°'
      : currentInclinationDeg < -0.5
        ? `左 ${Math.abs(currentInclinationDeg).toFixed(1)}°`
        : currentInclinationDeg > 0.5
          ? `右 ${currentInclinationDeg.toFixed(1)}°`
          : '0.0°';

  return (
    <div className="vertical-gauge-panel">
      <div className="vertical-gauge-header">
        <div className="vertical-gauge-title">内傾角ゲージ</div>
        <div className={`vertical-gauge-value ${dirClass}`}>{valueLabel}</div>
      </div>

      <div className="vertical-gauge-axis">
        <span>←左</span>
        <span>0°</span>
        <span>右→</span>
      </div>

      <div className="vertical-gauge-svg-wrap">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          preserveAspectRatio="none"
          style={{ width: '100%', height: '100%', display: 'block', cursor: 'pointer' }}
          onClick={handleSvgClick}
          role="img"
          aria-label="縦型内傾角ゲージ（タップでシーク）"
        >
          {turns.map((turn) => (
            <rect
              key={turn.id}
              x={padX}
              y={toY(turn.startSec)}
              width={width - padX * 2}
              height={Math.max(2, toY(turn.endSec) - toY(turn.startSec))}
              fill={
                turn.direction === 'left'
                  ? 'rgba(56, 189, 248, 0.14)'
                  : 'rgba(52, 211, 153, 0.14)'
              }
            />
          ))}

          {/* 補助目盛（±25°） */}
          {[-25, 25].map((deg) => (
            <line
              key={deg}
              x1={toX(deg)}
              y1={padY}
              x2={toX(deg)}
              y2={height - padY}
              stroke="rgba(148, 163, 184, 0.18)"
              strokeDasharray="2 4"
            />
          ))}

          {/* 中央 0° 基準線 */}
          <line
            x1={width / 2}
            y1={padY}
            x2={width / 2}
            y2={height - padY}
            stroke="rgba(148, 163, 184, 0.45)"
            strokeDasharray="4 4"
          />

          {/* 内傾角の縦波形（上から下へ滑走軌跡） */}
          <path d={pathD} fill="none" stroke="#38bdf8" strokeWidth={2.5} strokeLinejoin="round" />

          {/* 現在再生位置の横カーソルとマーカー */}
          <line
            x1={padX}
            y1={cursorY}
            x2={width - padX}
            y2={cursorY}
            stroke="#fbbf24"
            strokeWidth={2}
          />
          {currentInclinationDeg !== null && (
            <circle cx={cursorX} cy={cursorY} r={4.5} fill="#fbbf24" stroke="#0b1220" strokeWidth={1.5} />
          )}
        </svg>
      </div>

      <div className="vertical-gauge-footer">
        <span>{minT.toFixed(1)}s</span>
        <span>{maxT.toFixed(1)}s</span>
      </div>
    </div>
  );
};
