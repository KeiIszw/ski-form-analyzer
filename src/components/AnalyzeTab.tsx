/**
 * 「解析（Analyze）」タブコンポーネント。
 *
 * ローカル動画の選択 → 解析区間のトリミング → ブラウザ内 AI 骨格解析 →
 * オーバーレイ付きスロー再生・時系列グラフ・ターン一覧・コーチング表示・履歴保存
 * までの一連のフローを提供する。
 */

import React, { useEffect, useMemo, useRef, useState } from 'react';
import type { AnalysisSettings, AnalyzedRun, FrameMetrics, TurnSegment } from '../types';
import { drawSkeletonOnCanvas } from '../lib/motionPhoto';
import { analyzeVideoRange, type AnalysisProgress } from '../lib/poseEngine';
import {
  IDENTITY_VIEWPORT,
  buildSmoothedTrackingCamera,
  interpolateLandmarksAtTime,
  sampleTrackingViewport,
} from '../lib/trackingView';

interface AnalyzeTabProps {
  /** 共有中の動画 Blob URL（他タブと共有）。 */
  videoUrl: string | null;
  /** 共有中の動画ファイル名。 */
  videoFileName: string;
  /** 動画選択時のコールバック。 */
  onSelectVideo: (file: File) => void;
  /** 現在の解析結果。 */
  currentRun: AnalyzedRun | null;
  /** 解析完了時のコールバック（履歴保存を含む）。 */
  onRunAnalyzed: (run: AnalyzedRun) => void;
  /** 指定ターン区間で Motion Photo タブへ遷移するコールバック。 */
  onJumpToMotionPhoto: (startSec: number, endSec: number) => void;
}

/** スマホでも安全に完走しやすい推奨最大区間長（秒）。 */
const RECOMMENDED_MAX_RANGE_SEC = 20;

export const AnalyzeTab: React.FC<AnalyzeTabProps> = ({
  videoUrl,
  videoFileName,
  onSelectVideo,
  currentRun,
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
  const [maxDimension, setMaxDimension] = useState(640);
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

  // 再生中は requestAnimationFrame で高頻度に再生時刻を同期し、追尾カメラと骨格を滑らかに更新する
  useEffect(() => {
    if (!isPlaying) return;
    let rafId = 0;
    const tick = () => {
      if (videoRef.current) {
        setCurrentTimeSec(videoRef.current.currentTime);
      }
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [isPlaying]);

  /** 解析結果から生成したスキーヤー中央自動追尾カメラ軌跡。 */
  const trackingCamera = useMemo(() => {
    if (!currentRun || currentRun.frames.length === 0) return [];
    return buildSmoothedTrackingCamera(currentRun.frames, trackZoom);
  }, [currentRun, trackZoom]);

  /** 現在時刻の追尾ビューポート（追尾 OFF または未解析時は等倍全体）。 */
  const activeViewport = useMemo(() => {
    if (!centerTrack || trackingCamera.length === 0) return IDENTITY_VIEWPORT;
    return sampleTrackingViewport(trackingCamera, currentTimeSec);
  }, [centerTrack, trackingCamera, currentTimeSec]);

  /** 現在時刻に合わせて前後フレームから補間した骨格データと代表メトリクス。 */
  const interpolatedPose = useMemo(() => {
    if (!currentRun || currentRun.frames.length === 0) return null;
    return interpolateLandmarksAtTime(currentRun.frames, currentTimeSec);
  }, [currentRun, currentTimeSec]);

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

    if (showSkeleton && interpolatedPose) {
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
  }, [interpolatedPose, showSkeleton, currentTimeSec, activeViewport.scale]);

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
    setErrorMsg(null);
    setIsAnalyzing(true);
    const controller = new AbortController();
    abortRef.current = controller;

    const settings: AnalysisSettings = {
      startSec,
      endSec: Math.max(startSec + 0.5, endSec),
      sampleFps,
      maxDimension,
      modelVariant,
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
      );
      if (!controller.signal.aborted) {
        onRunAnalyzed(run);
        if (run.summary.detectionRatePct > 0) {
          setCenterTrack(true);
        }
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
    if (!v) return;
    if (v.paused) {
      void v.play();
    } else {
      v.pause();
    }
  };

  const stepFrame = (deltaSec: number) => {
    const v = videoRef.current;
    if (!v) return;
    v.pause();
    v.currentTime = Math.max(0, Math.min(durationSec, v.currentTime + deltaSec));
  };

  const seekTo = (sec: number) => {
    const v = videoRef.current;
    if (!v) return;
    v.currentTime = Math.max(0, Math.min(durationSec, sec));
    setCurrentTimeSec(sec);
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

            <div className="row-between" style={{ marginTop: 10 }}>
              <div className="row">
                <button type="button" className="btn btn-sm" onClick={togglePlay}>
                  {isPlaying ? '一時停止' : '再生'}
                </button>
                <button type="button" className="btn btn-sm" onClick={() => stepFrame(-1 / 15)}>
                  -1コマ
                </button>
                <button type="button" className="btn btn-sm" onClick={() => stepFrame(1 / 15)}>
                  +1コマ
                </button>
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
                    onClick={() => setStartSec(Math.min(currentTimeSec, Math.max(0, endSec - 0.5)))}
                  >
                    現在位置を開始点に
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => setEndSec(Math.max(currentTimeSec, startSec + 0.5))}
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
                    value={maxDimension}
                    onChange={(e) => setMaxDimension(Number(e.target.value))}
                    aria-label="解析解像度"
                  >
                    <option value={480}>480p（スマホ推奨）</option>
                    <option value={640}>640p（標準）</option>
                    <option value={720}>720p（PC向け）</option>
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

          <div className="card">
            <div className="card-title">
              <span>3. 内傾角タイムライン（タップでシーク）</span>
              <span className="muted">上: 右傾き / 下: 左傾き</span>
            </div>
            <InclinationChart
              frames={currentRun.frames}
              turns={currentRun.turns}
              currentTimeSec={currentTimeSec}
              onSeek={seekTo}
            />
          </div>

          {currentRun.turns.length > 0 && (
            <div className="card">
              <div className="card-title">
                <span>4. 検出ターン一覧（{currentRun.turns.length} ターン）</span>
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
              <span>5. 優先改善ポイント & 雪上ドリル</span>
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
 * 内傾角の時系列波形を SVG で描画する軽量グラフ。
 * クリック／タップ位置に対応する秒数へ動画をシークできる。
 */
const InclinationChart: React.FC<{
  frames: FrameMetrics[];
  turns: TurnSegment[];
  currentTimeSec: number;
  onSeek: (sec: number) => void;
}> = ({ frames, turns, currentTimeSec, onSeek }) => {
  if (frames.length < 2) {
    return <div className="muted">グラフ表示に十分なフレームがありません。</div>;
  }

  const width = 640;
  const height = 160;
  const padX = 12;
  const padY = 14;
  const minT = frames[0].timeSec;
  const maxT = Math.max(minT + 0.1, frames[frames.length - 1].timeSec);
  const maxAbsDeg = Math.max(
    30,
    ...frames.filter((f) => f.detected).map((f) => Math.abs(f.bodyInclinationDeg)),
  );

  const toX = (t: number) => padX + ((t - minT) / (maxT - minT)) * (width - padX * 2);
  const toY = (deg: number) =>
    height / 2 - (deg / maxAbsDeg) * (height / 2 - padY);

  const pathD = frames
    .filter((f) => f.detected)
    .map((f, idx) => `${idx === 0 ? 'M' : 'L'} ${toX(f.timeSec).toFixed(1)} ${toY(f.bodyInclinationDeg).toFixed(1)}`)
    .join(' ');

  const cursorX = toX(Math.max(minT, Math.min(maxT, currentTimeSec)));

  const handleSvgClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    onSeek(minT + ratio * (maxT - minT));
  };

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      style={{ width: '100%', height: 'auto', display: 'block', cursor: 'pointer' }}
      onClick={handleSvgClick}
      role="img"
      aria-label="内傾角の時系列グラフ"
    >
      {turns.map((turn) => (
        <rect
          key={turn.id}
          x={toX(turn.startSec)}
          y={padY}
          width={Math.max(2, toX(turn.endSec) - toX(turn.startSec))}
          height={height - padY * 2}
          fill={turn.direction === 'left' ? 'rgba(56, 189, 248, 0.12)' : 'rgba(52, 211, 153, 0.12)'}
        />
      ))}
      <line
        x1={padX}
        y1={height / 2}
        x2={width - padX}
        y2={height / 2}
        stroke="rgba(148, 163, 184, 0.35)"
        strokeDasharray="4 4"
      />
      <path d={pathD} fill="none" stroke="#38bdf8" strokeWidth={2.5} strokeLinejoin="round" />
      <line x1={cursorX} y1={padY} x2={cursorX} y2={height - padY} stroke="#fbbf24" strokeWidth={2} />
    </svg>
  );
};
