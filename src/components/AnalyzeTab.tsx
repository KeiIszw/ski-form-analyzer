/**
 * 「解析（Analyze）」タブコンポーネント。
 *
 * ローカル動画の選択 → トリミング → ブラウザ内 AI 骨格解析 →
 * 追尾ズーム・骨格オーバーレイ・縦型内傾角ゲージ付きスロー再生・マークアップ・
 * 全画面表示・静止画／動画書き出し・ターン一覧表示までの一連のフローを提供する。
 */

import React, { useEffect, useMemo, useRef, useState } from 'react';
import type {
  AnalysisSettings,
  AnalyzedRun,
  CameraViewAngle,
  FrameMetrics,
  LandmarkPoint,
  TurnSegment,
} from '../types';
import { getDevicePerformanceProfile } from '../lib/device';
import { holdScreenWakeLock } from '../lib/wakeLock';
import {
  MARKUP_COLORS,
  MARKUP_TOOL_OPTIONS,
  drawAngleDraft,
  drawMarkupShape,
  type DrawTool,
  type StrokeShape,
} from '../lib/markup';
import {
  drawMetricAngleHighlight,
  drawSkeletonOnCanvas,
  type HighlightMetricKey,
} from '../lib/skeletonDraw';
import { saveBlobWithShare, saveCanvasPngWithShare } from '../lib/saveMedia';
import { analyzeVideoRange, type AnalysisProgress } from '../lib/poseEngine';
import {
  IDENTITY_VIEWPORT,
  buildSmoothedTrackingCamera,
  interpolateLandmarksAtTime,
  sampleTrackingViewport,
} from '../lib/trackingView';
import { exportAnnotatedVideo } from '../lib/videoExporter';

interface AnalyzeTabProps {
  /** タブが現在表示中か（非表示時は動画再生とフレーム同期ループを一時停止する）。 */
  isActive: boolean;
  /** 共有中の動画 Blob URL（他タブと共有）。 */
  videoUrl: string | null;
  /** 共有中の動画ファイル名。 */
  videoFileName: string;
  /** 動画選択時のコールバック。 */
  onSelectVideo: (file: File) => void;
  /** 現在の解析結果。 */
  currentRun: AnalyzedRun | null;
  /** 解析完了時のコールバック。 */
  onRunAnalyzed: (run: AnalyzedRun) => void;
  /** 再生位置（秒）が変わった時のコールバック（3D タブの表示コマ同期用）。 */
  onTimeChange?: (timeSec: number) => void;
  /** 他タブ（3D タブ）からのシーク要求。id が変わるたびに timeSec へ移動する。 */
  seekRequest?: { timeSec: number; id: number } | null;
}

/** 動画選択からこの時間（ミリ秒）たっても長さが取れなければ、読み込みが止まったとみなして再読み込みボタンを出す。 */
const VIDEO_LOAD_STALL_MS = 8000;

/** HTMLVideoElement.requestVideoFrameCallback の標準型（未定義環境でも型安全に扱う）。 */
type VideoFrameCallbackVideo = HTMLVideoElement & {
  requestVideoFrameCallback?: (
    callback: (now: DOMHighResTimeStamp, metadata: { mediaTime: number }) => void,
  ) => number;
  cancelVideoFrameCallback?: (handle: number) => void;
};

/** 30fps 動画向けの標準1コマ送り幅（秒）。 */
const FRAME_STEP_SEC = 1 / 30;

export const AnalyzeTab: React.FC<AnalyzeTabProps> = ({
  isActive,
  videoUrl,
  videoFileName,
  onSelectVideo,
  currentRun,
  onRunAnalyzed,
  onTimeChange,
  seekRequest,
}) => {
  const deviceProfile = useMemo(() => getDevicePerformanceProfile(), []);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const displayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const markupCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const fullscreenShellRef = useRef<HTMLDivElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const exportAbortRef = useRef<AbortController | null>(null);
  const isBusyRef = useRef(false);
  const isPlayingRef = useRef(false);
  const lastMediaTimeRef = useRef(0);
  const lockOnDraggingRef = useRef(false);
  /** 終端からの再生再開直後に旧時刻で即自動停止しないための猶予期限（performance.now ms）。 */
  const ignoreEndStopUntilRef = useRef(0);
  /** 連続コマ送り中に未完了シークの目標時刻を保持し、連打時の取りこぼしを防ぐ。 */
  const pendingSeekTargetRef = useRef<number | null>(null);
  /** 停止中シークの rVFC 発火を追跡し、同一シークでの重複描画を防ぐトークン。 */
  const seekPaintTokenRef = useRef(0);
  const pendingSeekRvfcRef = useRef<number | null>(null);

  const [durationSec, setDurationSec] = useState(0);
  const [videoAspect, setVideoAspect] = useState<{ width: number; height: number } | null>(null);
  const [currentTimeSec, setCurrentTimeSec] = useState(0);
  useEffect(() => {
    onTimeChange?.(currentTimeSec);
  }, [currentTimeSec, onTimeChange]);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [showSkeleton, setShowSkeleton] = useState(true);
  const [showAngles, setShowAngles] = useState(true);
  const [highlightedMetric, setHighlightedMetric] = useState<HighlightMetricKey | null>(null);
  // スマホでは横幅を確保するため初期状態は内傾角ゲージを閉じて動画全面表示にする
  const [showGauge, setShowGauge] = useState(!deviceProfile.isMobile);
  const [centerTrack, setCenterTrack] = useState(true);
  const [trackZoom, setTrackZoom] = useState<1.0 | 1.35>(1.0);
  const [targetPoint, setTargetPoint] = useState<{ x: number; y: number } | null>(null);
  const [isLockOnMode, setIsLockOnMode] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [isPseudoFullscreen, setIsPseudoFullscreen] = useState(false);

  const [showMarkupBar, setShowMarkupBar] = useState(false);
  const [drawTool, setDrawTool] = useState<DrawTool>('none');
  const [drawColor, setDrawColor] = useState<string>(MARKUP_COLORS[0]);
  const [shapes, setShapes] = useState<StrokeShape[]>([]);
  const [draftShape, setDraftShape] = useState<StrokeShape | null>(null);
  const [angleBuffer, setAngleBuffer] = useState<Array<{ x: number; y: number }>>([]);
  const [markupCanvasTick, setMarkupCanvasTick] = useState(0);

  const [startSec, setStartSec] = useState(0);
  const [endSec, setEndSec] = useState(deviceProfile.recommendedMaxRangeSec);
  const [sampleFps, setSampleFps] = useState(deviceProfile.defaultSampleFps);
  const [cameraView, setCameraView] = useState<CameraViewAngle>('front');
  const [modelVariant, setModelVariant] = useState<'lite' | 'full'>('lite');

  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [progress, setProgress] = useState<AnalysisProgress | null>(null);
  const [isExporting, setIsExporting] = useState(false);
  const [exportProgress, setExportProgress] = useState<{ percent: number; message: string } | null>(
    null,
  );
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  /**
   * 動画の読み込み状態。メタデータ（長さ）が取れないとトリミング・解析ボタンが出せないため、
   * 黒い画面のまま止まらないよう、失敗（error）と長時間の無応答（stalled）を利用者に示す。
   */
  const [videoLoadState, setVideoLoadState] = useState<'loading' | 'stalled' | 'error' | 'ready'>('loading');
  const [videoLoadDetail, setVideoLoadDetail] = useState('');
  /** この動画でメタデータを反映済みか。loadedmetadata 以外の代替イベントで二重にトリミングを初期化しないため。 */
  const metadataAppliedRef = useRef(false);

  const isAnyFullscreen = isFullscreen || isPseudoFullscreen;
  isBusyRef.current = isAnalyzing || isExporting;
  isPlayingRef.current = isPlaying;

  // 動画切り替え時に実行中の解析・書き出しを安全に中断し状態を初期化する
  // `<video key={videoUrl} src={videoUrl} />` が新規マウントされるため、ここでは load() を重複呼び出ししない
  useEffect(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    exportAbortRef.current?.abort();
    exportAbortRef.current = null;
    setIsAnalyzing(false);
    setProgress(null);
    setIsExporting(false);
    setExportProgress(null);
    setDurationSec(0);
    setVideoAspect(null);
    setCurrentTimeSec(0);
    setIsPlaying(false);
    setTargetPoint(null);
    setIsLockOnMode(false);
    setHighlightedMetric(null);
    setShapes([]);
    setDraftShape(null);
    setAngleBuffer([]);
    setDrawTool('none');
    setErrorMsg(null);
    setVideoLoadState('loading');
    setVideoLoadDetail('');
    metadataAppliedRef.current = false;
  }, [videoUrl]);

  // 一定時間たっても動画の長さが取れなければ、再読み込みボタンを出す。
  // iPad の低電力モード等で preload が効かず読み込みが始まらない場合や、デコードが進まない場合に備える。
  useEffect(() => {
    if (!videoUrl || videoLoadState !== 'loading') return;
    const timer = window.setTimeout(() => {
      if (!metadataAppliedRef.current) setVideoLoadState('stalled');
    }, VIDEO_LOAD_STALL_MS);
    return () => window.clearTimeout(timer);
  }, [videoUrl, videoLoadState]);

  // ツールを操作モードへ戻した際は未確定の角度点入力を破棄する
  useEffect(() => {
    if (drawTool === 'none') {
      setDraftShape(null);
      setAngleBuffer([]);
    }
  }, [drawTool]);

  // マークアップ用 Canvas のリサイズ監視（ウィンドウリサイズ・全画面切替・ゲージ開閉に対応）
  useEffect(() => {
    const canvas = markupCanvasRef.current;
    if (!canvas || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => {
      setMarkupCanvasTick((n) => n + 1);
    });
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [videoUrl]);

  // マークアップ図形と入力中プレビューを Canvas へ描画する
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
    for (const shape of allShapes) {
      drawMarkupShape(ctx, shape, w, h);
    }
    drawAngleDraft(ctx, angleBuffer, drawColor, w, h);
  }, [shapes, draftShape, angleBuffer, drawColor, videoAspect, isActive, isAnyFullscreen, showGauge, markupCanvasTick]);

  // ブラウザの Fullscreen API 状態変化と Esc 終了を React 状態へ同期する
  useEffect(() => {
    const onFsChange = () => {
      const fsEl =
        document.fullscreenElement ??
        (document as Document & { webkitFullscreenElement?: Element | null })
          .webkitFullscreenElement;
      setIsFullscreen(Boolean(fsEl && fsEl === fullscreenShellRef.current));
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && isPseudoFullscreen) {
        setIsPseudoFullscreen(false);
      }
    };
    document.addEventListener('fullscreenchange', onFsChange);
    document.addEventListener('webkitfullscreenchange', onFsChange as EventListener);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('fullscreenchange', onFsChange);
      document.removeEventListener('webkitfullscreenchange', onFsChange as EventListener);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [isPseudoFullscreen]);

  // 再生速度の反映
  useEffect(() => {
    if (videoRef.current) {
      videoRef.current.playbackRate = playbackRate;
    }
  }, [playbackRate, videoRef]);

  // 他タブへ切り替えた際は再生と rAF 更新を停止してリソースを節約する
  useEffect(() => {
    if (!isActive && isPlaying) {
      videoRef.current?.pause();
      setIsPlaying(false);
    }
  }, [isActive, isPlaying, videoRef]);

  /** 現在表示中の動画の解析結果。 */
  const activeVideoRun = currentRun;

  /** 解析結果から生成したスキーヤー中央自動追尾カメラ軌跡。 */
  const trackingCamera = useMemo(() => {
    if (!activeVideoRun || activeVideoRun.frames.length === 0) return [];
    return buildSmoothedTrackingCamera(activeVideoRun.frames, trackZoom);
  }, [activeVideoRun, trackZoom]);

  /**
   * 再生中の rVFC コールバックから React 再描画を介さずに骨格 Canvas と追尾ズームを
   * 同一フレーム内で直接同期描画するための最新状態スナップショット。
   */
  const syncRenderStateRef = useRef({
    frames: [] as FrameMetrics[],
    trackingCamera: [] as ReturnType<typeof buildSmoothedTrackingCamera>,
    centerTrack: true,
    showSkeleton: true,
    highlightedMetric: null as HighlightMetricKey | null,
    busy: false,
  });
  syncRenderStateRef.current = {
    frames: activeVideoRun?.frames ?? [],
    trackingCamera,
    centerTrack,
    showSkeleton,
    highlightedMetric,
    busy: isAnalyzing || isExporting,
  };

  /**
   * 映像フレーム・追尾クロップ・骨格・3点角度ハイライトを単一の表示 Canvas へ一括合成描画する。
   *
   * 未解析時（追尾・骨格・ハイライトがいずれも不要な状態）は表示 Canvas を透明にクリアして
   * 背面のネイティブ `<video>`（opacity: 1）をそのまま見せることで、
   * iOS Safari でも動画読み込み直後の黒画面やトリミング時のシーク未追従を防ぐ。
   */
  const renderOverlayAtTime = (mediaTimeSec: number) => {
    const video = videoRef.current;
    const canvas = displayCanvasRef.current;
    if (!canvas || !video) return;

    const state = syncRenderStateRef.current;
    if (state.busy) return;

    lastMediaTimeRef.current = mediaTimeSec;

    const needsComposite =
      state.frames.length > 0 &&
      ((state.centerTrack && state.trackingCamera.length > 0) ||
        state.showSkeleton ||
        state.highlightedMetric !== null);

    if (!needsComposite) {
      // 未解析時・等倍素通し時は Canvas を透明にしてネイティブ <video> を直接表示する
      const ctx = canvas.getContext('2d');
      if (ctx && canvas.width > 0 && canvas.height > 0) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
      }
      return;
    }

    if (video.readyState < 2 || video.videoWidth === 0) return;

    const origW = video.videoWidth;
    const origH = video.videoHeight;
    // iPhone 4K 動画等で Safari の Canvas メモリ上限を超えないよう端末上限長辺へ丸める
    const dispScale = Math.min(1, deviceProfile.maxDisplayLongEdge / Math.max(origW, origH));
    const drawW = Math.max(16, Math.round(origW * dispScale));
    const drawH = Math.max(16, Math.round(origH * dispScale));
    if (canvas.width !== drawW || canvas.height !== drawH) {
      canvas.width = drawW;
      canvas.height = drawH;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const vp =
      state.centerTrack && state.trackingCamera.length > 0
        ? sampleTrackingViewport(state.trackingCamera, mediaTimeSec)
        : IDENTITY_VIEWPORT;

    // WebKit の境界丸め揺れを防ぐため切り出し矩形を [0, origW]×[0, origH] 内へ厳密クランプし、
    // 不透明な drawImage で全面上書きするため clearRect による一瞬の背面透過を避ける
    const sx = Math.max(0, Math.min(origW - 1, vp.cropX * origW));
    const sy = Math.max(0, Math.min(origH - 1, vp.cropY * origH));
    const sw = Math.max(1, Math.min(origW - sx, vp.cropW * origW));
    const sh = Math.max(1, Math.min(origH - sy, vp.cropH * origH));
    ctx.drawImage(video, sx, sy, sw, sh, 0, 0, drawW, drawH);

    if (state.showSkeleton || state.highlightedMetric) {
      const pose = interpolateLandmarksAtTime(state.frames, mediaTimeSec);
      if (pose) {
        // 追尾クロップ領域へランドマークを再射影し、映像と完全同一座標系で描画する
        const projected: LandmarkPoint[] = pose.landmarks.map((pt) => ({
          x: (pt.x - vp.cropX) / vp.cropW,
          y: (pt.y - vp.cropY) / vp.cropH,
          z: pt.z,
          visibility: pt.visibility,
        }));
        if (state.showSkeleton) {
          const baseAlpha = state.highlightedMetric ? 0.42 : 0.9;
          drawSkeletonOnCanvas(ctx, projected, drawW, drawH, 0, baseAlpha, 1);
        }
        if (state.highlightedMetric) {
          drawMetricAngleHighlight(
            ctx,
            state.highlightedMetric,
            projected,
            pose.nearestFrame,
            drawW,
            drawH,
            0,
            1,
          );
        }
      }
    }
  };

  // 再生中は requestVideoFrameCallback 優先＋rAF ウォッチドッグのハイブリッドで同期描画する
  // iOS Safari で rVFC が一時停止・間引きされても rAF が即座に引き継ぎ、追従停止を防ぐ
  useEffect(() => {
    if (!isPlaying || !isActive) return;
    const v = videoRef.current as VideoFrameCallbackVideo | null;
    if (!v) return;

    let cancelled = false;
    let rvfcId: number | null = null;
    let rafId = 0;
    let hasRvfcFired = false;
    let lastRvfcMs = 0;
    const playStartMs = performance.now();

    const handleFrameTime = (mediaTime: number): boolean => {
      // シーク中や開始点への巻き戻し直後は、旧終端時刻で誤って即停止させない
      const canCheckEnd = !v.seeking && performance.now() >= ignoreEndStopUntilRef.current;
      if (canCheckEnd && durationSec > 0 && mediaTime >= endSec - 0.02) {
        v.pause();
        v.currentTime = endSec;
        renderOverlayAtTime(endSec);
        setCurrentTimeSec(endSec);
        setIsPlaying(false);
        return false;
      }
      if (!v.seeking) {
        renderOverlayAtTime(mediaTime);
        setCurrentTimeSec(mediaTime);
      }
      return true;
    };

    if (typeof v.requestVideoFrameCallback === 'function') {
      const onVideoFrame = (_now: DOMHighResTimeStamp, meta: { mediaTime: number }) => {
        if (cancelled) return;
        hasRvfcFired = true;
        lastRvfcMs = performance.now();
        if (handleFrameTime(meta.mediaTime) && !cancelled) {
          rvfcId = v.requestVideoFrameCallback!(onVideoFrame);
        }
      };
      rvfcId = v.requestVideoFrameCallback(onVideoFrame);
    }

    const tick = () => {
      if (cancelled || v.paused) return;
      const now = performance.now();
      // 0.25x/0.5x スロー再生時の正常なフレーム間隔（67〜133ms）を誤って停滞とみなさないよう、
      // 再生速度に応じた十分な閾値を超えた場合だけ rAF フォールバックを動かす（Safari のフレーム間ブレ防止）
      const rate = Math.max(0.2, v.playbackRate || 1);
      const stallThresholdMs = Math.max(260, (1000 / 24 / rate) * 2.5);
      const rvfcStalled = hasRvfcFired
        ? now - lastRvfcMs >= stallThresholdMs
        : now - playStartMs >= 160;
      if (rvfcStalled) {
        if (!handleFrameTime(v.currentTime)) {
          return;
        }
      }
      if (!cancelled) {
        rafId = window.requestAnimationFrame(tick);
      }
    };
    rafId = window.requestAnimationFrame(tick);

    return () => {
      cancelled = true;
      if (rvfcId !== null && v.cancelVideoFrameCallback) {
        try {
          v.cancelVideoFrameCallback(rvfcId);
        } catch {
          // 無視
        }
      }
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, [isPlaying, isActive, endSec, durationSec]);

  /** 現在時刻の追尾ビューポート（静止画保存・DOM 初期スタイル用）。 */
  const activeViewport = useMemo(() => {
    if (isAnalyzing || isExporting || !centerTrack || trackingCamera.length === 0) {
      return IDENTITY_VIEWPORT;
    }
    return sampleTrackingViewport(trackingCamera, currentTimeSec);
  }, [isAnalyzing, isExporting, centerTrack, trackingCamera, currentTimeSec]);

  /** 現在時刻に合わせて前後フレームから補間した骨格データと代表メトリクス。 */
  const interpolatedPose = useMemo(() => {
    if (!activeVideoRun || activeVideoRun.frames.length === 0) return null;
    return interpolateLandmarksAtTime(activeVideoRun.frames, currentTimeSec);
  }, [activeVideoRun, currentTimeSec]);

  /** HUD 数値表示用の現在フレームメトリクス。 */
  const activeFrame: FrameMetrics | null = interpolatedPose?.nearestFrame ?? null;

  // 表示設定（骨格表示・追尾ズーム・ハイライト指標・解析結果など）の変更時に即時再描画する
  // 再生中の時刻更新は rVFC 側が単独で担当し、ここでの二重描画・ブレを起こさない
  useEffect(() => {
    const t = isPlayingRef.current ? lastMediaTimeRef.current : currentTimeSec;
    renderOverlayAtTime(t);
  }, [
    isAnalyzing,
    isExporting,
    activeVideoRun,
    trackingCamera,
    centerTrack,
    showSkeleton,
    highlightedMetric,
  ]);

  // 停止中（シーク完了後など）に時刻が変化した際も同期する
  useEffect(() => {
    if (isPlayingRef.current) return;
    renderOverlayAtTime(currentTimeSec);
  }, [currentTimeSec]);

  const handleLoadedMetadata = () => {
    const v = videoRef.current;
    // 一部の動画は loadedmetadata の時点で長さが Infinity/NaN のままで、後の durationchange で確定する
    if (!v || !Number.isFinite(v.duration) || v.duration <= 0) return;
    if (metadataAppliedRef.current) return;
    metadataAppliedRef.current = true;
    setVideoLoadState('ready');
    const dur = Math.round(v.duration * 10) / 10;
    setDurationSec(dur);
    if (v.videoWidth > 0 && v.videoHeight > 0) {
      setVideoAspect({ width: v.videoWidth, height: v.videoHeight });
    }
    setStartSec(0);
    setEndSec(Math.min(dur, deviceProfile.recommendedMaxRangeSec));
    v.playbackRate = playbackRate;
  };

  /** <video> の読み込み失敗を、原因の手がかり（MediaError のコード）付きで表示する。 */
  const handleVideoError = () => {
    const err = videoRef.current?.error;
    if (!err) return;
    const reason =
      err.code === 4
        ? 'この端末のブラウザが対応していない形式です'
        : err.code === 3
          ? '動画のデコードに失敗しました'
          : err.code === 2
            ? '動画ファイルの読み込みに失敗しました'
            : '読み込みが中断されました';
    setVideoLoadDetail(`${reason}（MediaError ${err.code}${err.message ? `: ${err.message}` : ''}）`);
    setVideoLoadState('error');
  };

  /**
   * タップで動画を読み込み直す。タップ操作の中で load() と無音再生→一時停止を行うと、
   * 自動の先読みが止められている端末（低電力モードの iPad 等）でも読み込みが始まる。
   * 再試行ではメディアフラグメント（#t=0.001）を外した素の Blob URL を使う。
   */
  const handleRetryVideoLoad = () => {
    const v = videoRef.current;
    if (!v || !videoUrl) return;
    setVideoLoadState('loading');
    setVideoLoadDetail('');
    v.src = videoUrl;
    v.load();
    const playPromise = v.play();
    if (playPromise) {
      playPromise.then(() => v.pause()).catch(() => undefined);
    }
  };

  /** スキーヤー指定モード中にタップ／ドラッグ位置を正規化ロックオン座標へ反映する。 */
  const updateLockOnFromPointer = (clientX: number, clientY: number) => {
    const el = viewportRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));
    setTargetPoint({ x, y });
  };

  const handleViewportPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isLockOnMode || isAnalyzing || isExporting || drawTool !== 'none') return;
    if (centerTrack && trackingCamera.length > 0) return;
    lockOnDraggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    updateLockOnFromPointer(e.clientX, e.clientY);
  };

  const handleViewportPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!lockOnDraggingRef.current) return;
    updateLockOnFromPointer(e.clientX, e.clientY);
  };

  const handleViewportPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!lockOnDraggingRef.current) return;
    lockOnDraggingRef.current = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    // 指を離した時点でロックオン確定し、以降のスマホ画面スクロールによる誤操作を防ぐ
    setIsLockOnMode(false);
  };

  const handleToggleLockOnMode = () => {
    setIsLockOnMode((prev) => {
      const next = !prev;
      if (next) {
        setDrawTool('none');
      }
      return next;
    });
  };

  const handleToggleMarkupBar = () => {
    setShowMarkupBar((prev) => {
      const next = !prev;
      if (next) {
        setIsLockOnMode(false);
      } else {
        setDrawTool('none');
      }
      return next;
    });
  };

  const toNormalizedMarkupPoint = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width))),
      y: Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(1, rect.height))),
    };
  };

  const handleMarkupPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (drawTool === 'none') return;
    e.stopPropagation();
    e.currentTarget.setPointerCapture(e.pointerId);
    const pt = toNormalizedMarkupPoint(e);

    if (drawTool === 'angle') {
      const next = [...angleBuffer, pt];
      if (next.length >= 3) {
        setShapes((prev) => [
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

  const handleMarkupPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!draftShape) return;
    const pt = toNormalizedMarkupPoint(e);
    if (draftShape.tool === 'pen') {
      setDraftShape({ ...draftShape, points: [...draftShape.points, pt] });
    } else if (draftShape.tool === 'line') {
      setDraftShape({ ...draftShape, points: [draftShape.points[0], pt] });
    }
  };

  const handleMarkupPointerUp = () => {
    if (!draftShape) return;
    if (draftShape.points.length >= 2) {
      setShapes((prev) => [...prev, draftShape]);
    }
    setDraftShape(null);
  };

  /** 現在の表示フレーム（追尾ズーム・骨格・マークアップ・角度 HUD 込み）を PNG 画像として保存する。 */
  const handleSaveSnapshot = () => {
    const v = videoRef.current;
    if (!v || v.videoWidth === 0 || isAnalyzing || isExporting) return;

    const origW = v.videoWidth;
    const origH = v.videoHeight;
    const out = document.createElement('canvas');
    out.width = origW;
    out.height = origH;
    const ctx = out.getContext('2d');
    if (!ctx) return;

    const vp = activeViewport;
    ctx.drawImage(
      v,
      vp.cropX * origW,
      vp.cropY * origH,
      vp.cropW * origW,
      vp.cropH * origH,
      0,
      0,
      origW,
      origH,
    );

    if ((showSkeleton || highlightedMetric) && interpolatedPose) {
      const projected: LandmarkPoint[] = interpolatedPose.landmarks.map((pt) => ({
        x: (pt.x - vp.cropX) / vp.cropW,
        y: (pt.y - vp.cropY) / vp.cropH,
        z: pt.z,
        visibility: pt.visibility,
      }));
      if (showSkeleton) {
        drawSkeletonOnCanvas(ctx, projected, origW, origH, 0, highlightedMetric ? 0.42 : 0.92, 1);
      }
      if (highlightedMetric) {
        drawMetricAngleHighlight(
          ctx,
          highlightedMetric,
          projected,
          interpolatedPose.nearestFrame,
          origW,
          origH,
          0,
          1,
        );
      }
    }

    for (const shape of shapes) {
      drawMarkupShape(ctx, shape, origW, origH);
    }

    if (showAngles && activeFrame?.detected) {
      const pills = [
        `内傾 ${activeFrame.bodyInclinationDeg}°`,
        `外向傾 ${activeFrame.angulationDeg}°`,
        `肩 ${activeFrame.shoulderTiltDeg}°`,
        `左膝 ${activeFrame.leftKneeFlexionDeg}°`,
        `右膝 ${activeFrame.rightKneeFlexionDeg}°`,
      ];
      ctx.save();
      const fontSize = Math.max(14, Math.round(origW / 54));
      ctx.font = `600 ${fontSize}px -apple-system, BlinkMacSystemFont, sans-serif`;
      let curX = 14;
      const pillY = 14;
      const pillH = fontSize + 10;
      for (const text of pills) {
        const tw = ctx.measureText(text).width + 14;
        ctx.fillStyle = 'rgba(11, 18, 32, 0.78)';
        ctx.fillRect(curX, pillY, tw, pillH);
        ctx.fillStyle = '#f8fafc';
        ctx.fillText(text, curX + 7, pillY + fontSize + 2);
        curX += tw + 6;
      }
      ctx.restore();
    }

    const baseName = (videoFileName || 'ski-run').replace(/\.[^/.]+$/, '');
    const fileName = `${baseName}_${currentTimeSec.toFixed(1)}s.png`;
    void saveCanvasPngWithShare(out, fileName);
  };

  const handleRunAnalysis = async () => {
    if (!videoUrl || isExporting) return;
    abortRef.current?.abort();
    if (videoRef.current) {
      videoRef.current.pause();
    }
    setIsPlaying(false);
    setErrorMsg(null);
    setIsAnalyzing(true);
    const controller = new AbortController();
    abortRef.current = controller;
    // 解析中は画面の自動ロックを止める（ロックされると iPhone は処理を大きく遅くする）
    const releaseWakeLock = await holdScreenWakeLock();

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
          if (!controller.signal.aborted) {
            setProgress(p);
          }
        },
        controller.signal,
        videoRef.current,
      );
      if (!controller.signal.aborted) {
        onRunAnalyzed(run);
        setIsLockOnMode(false);
        if (run.summary.detectionRatePct > 0) {
          setCenterTrack(true);
          if (!deviceProfile.isMobile) {
            setShowGauge(true);
          }
        }
        seekTo(settings.startSec);
      }
    } catch (err) {
      if (!controller.signal.aborted && (err as Error).name !== 'AbortError') {
        setErrorMsg(
          err instanceof Error ? err.message : '解析中に予期しないエラーが発生しました。',
        );
      }
    } finally {
      releaseWakeLock();
      if (abortRef.current === controller) {
        setIsAnalyzing(false);
        abortRef.current = null;
      }
    }
  };

  const handleCancel = () => {
    abortRef.current?.abort();
  };

  /** 現在の表示設定（追尾ズーム・骨格・HUD）でトリミング区間の動画を書き出してダウンロードする。 */
  const handleDownloadVideo = async () => {
    const v = videoRef.current;
    if (!v || !videoUrl || isAnalyzing || isExporting) return;

    setErrorMsg(null);
    setIsExporting(true);
    setIsPlaying(false);
    const controller = new AbortController();
    exportAbortRef.current = controller;

    try {
      const exported = await exportAnnotatedVideo({
        video: v,
        startSec,
        endSec: Math.max(startSec + 0.3, endSec),
        frames: activeVideoRun?.frames ?? [],
        trackingCamera,
        centerTrack,
        showSkeleton,
        showAngles,
        markupShapes: shapes,
        onProgress: (percent, message) => {
          if (!controller.signal.aborted) {
            setExportProgress({ percent, message });
          }
        },
        signal: controller.signal,
      });

      if (!controller.signal.aborted) {
        const baseName = (videoFileName || 'ski-run').replace(/\.[^/.]+$/, '');
        const fileName = `${baseName}_edgetrace.${exported.extension}`;
        const mime = exported.extension === 'mp4' ? 'video/mp4' : 'video/webm';
        await saveBlobWithShare(exported.blob, fileName, mime);
      }
    } catch (err) {
      if (!controller.signal.aborted && (err as Error).name !== 'AbortError') {
        setErrorMsg(
          err instanceof Error ? err.message : '動画のダウンロード書き出しに失敗しました。',
        );
      }
    } finally {
      if (exportAbortRef.current === controller) {
        setIsExporting(false);
        setExportProgress(null);
        exportAbortRef.current = null;
      }
    }
  };

  const handleToggleFullscreen = async () => {
    const shell = fullscreenShellRef.current as
      | (HTMLDivElement & { webkitRequestFullscreen?: () => Promise<void> | void })
      | null;
    if (!shell) return;

    if (isPseudoFullscreen) {
      setIsPseudoFullscreen(false);
      return;
    }

    const doc = document as Document & {
      webkitFullscreenElement?: Element | null;
      webkitExitFullscreen?: () => Promise<void> | void;
    };

    if (doc.fullscreenElement || doc.webkitFullscreenElement) {
      try {
        if (doc.exitFullscreen) {
          await doc.exitFullscreen();
        } else if (doc.webkitExitFullscreen) {
          await doc.webkitExitFullscreen();
        }
      } catch {
        setIsFullscreen(false);
      }
      return;
    }

    try {
      if (shell.requestFullscreen) {
        await shell.requestFullscreen();
      } else if (shell.webkitRequestFullscreen) {
        await shell.webkitRequestFullscreen();
      } else {
        // iOS Safari など div.requestFullscreen 非対応端末では疑似全画面へフォールバックする
        setIsPseudoFullscreen(true);
      }
    } catch {
      setIsPseudoFullscreen(true);
    }
  };

  const togglePlay = () => {
    const v = videoRef.current;
    if (!v || isAnalyzing || isExporting) return;
    if (v.paused || v.ended) {
      pendingSeekTargetRef.current = null;
      // トリミング区間外または終端にいる場合はトリミング開始位置から再生する
      const trimEnd = durationSec > 0 ? endSec : v.duration || endSec;
      const needsRewind =
        v.ended || v.currentTime < startSec - 0.02 || v.currentTime >= trimEnd - 0.05;
      if (needsRewind) {
        // 巻き戻し直後の非同期シーク中に旧終端時刻で即停止するのを防ぐ
        ignoreEndStopUntilRef.current = performance.now() + 350;
        v.currentTime = startSec;
        setCurrentTimeSec(startSec);
      }
      v.playbackRate = playbackRate;
      const playPromise = v.play();
      if (playPromise && typeof playPromise.then === 'function') {
        playPromise
          .then(() => {
            // iOS Safari は play() 開始時に playbackRate を 1.0 へ戻すことがあるため再適用する
            v.playbackRate = playbackRate;
          })
          .catch(() => {
            setIsPlaying(false);
          });
      }
    } else {
      v.pause();
    }
  };

  const handleRewindToStart = () => {
    const v = videoRef.current;
    if (!v || isAnalyzing || isExporting) return;
    v.pause();
    setIsPlaying(false);
    seekTo(startSec);
  };

  /**
   * 停止中のシーク／コマ送り時に、次フレームのデコード完了を待ってから
   * 単一 Canvas へ映像＋ズーム＋骨格を一括反映し、コマ送り時の一瞬ブレを防ぐ。
   */
  const seekWithAtomicPaint = (v: HTMLVideoElement, targetSec: number) => {
    const rvfcVideo = v as VideoFrameCallbackVideo;
    if (pendingSeekRvfcRef.current !== null && rvfcVideo.cancelVideoFrameCallback) {
      try {
        rvfcVideo.cancelVideoFrameCallback(pendingSeekRvfcRef.current);
      } catch {
        // 無視
      }
      pendingSeekRvfcRef.current = null;
    }

    pendingSeekTargetRef.current = targetSec;
    const token = ++seekPaintTokenRef.current;
    if (typeof rvfcVideo.requestVideoFrameCallback === 'function') {
      pendingSeekRvfcRef.current = rvfcVideo.requestVideoFrameCallback((_now, meta) => {
        pendingSeekRvfcRef.current = null;
        // シーク完了前に届いた旧フレームでは描画しない
        if (seekPaintTokenRef.current !== token || isBusyRef.current || v.seeking) return;
        renderOverlayAtTime(meta.mediaTime);
        setCurrentTimeSec(meta.mediaTime);
      });
    }
    v.currentTime = targetSec;
  };

  const stepFrame = (deltaSec: number) => {
    const v = videoRef.current;
    if (!v || isAnalyzing || isExporting) return;
    v.pause();
    setIsPlaying(false);
    const minSec = durationSec > 0 ? startSec : 0;
    const maxSec =
      durationSec > 0
        ? endSec
        : Number.isFinite(v.duration) && v.duration > 0
          ? v.duration
          : durationSec;
    // シーク途中の連続タップでも基準時刻が戻らないよう直近目標時刻から加算する
    const baseTime =
      v.seeking && pendingSeekTargetRef.current !== null
        ? pendingSeekTargetRef.current
        : v.currentTime;
    const next = Math.max(minSec, Math.min(maxSec, baseTime + deltaSec));
    seekWithAtomicPaint(v, next);
  };

  const seekTo = (sec: number) => {
    const v = videoRef.current;
    if (!v) return;
    const maxSec = Number.isFinite(v.duration) && v.duration > 0 ? v.duration : durationSec;
    const clamped = Math.max(0, Math.min(maxSec, sec));
    if (!v.seeking && Math.abs(v.currentTime - clamped) < 0.002) {
      pendingSeekTargetRef.current = null;
      renderOverlayAtTime(clamped);
      setCurrentTimeSec(clamped);
      return;
    }
    seekWithAtomicPaint(v, clamped);
  };

  // 3D タブでのシークを反映する。タブ非表示中でも onSeeked で時刻と描画が同期される
  useEffect(() => {
    if (!seekRequest || isAnalyzing || isExporting) return;
    handleGaugeScrub(seekRequest.timeSec, true);
    // seekRequest の id が変わった時だけ動かす（他の依存で再実行すると利用者の操作を上書きするため）
  }, [seekRequest]);

  /** ゲージのドラッグ／タップ時に再生を止めて指定時刻へ滑らかにスクラブする。 */
  const handleGaugeScrub = (sec: number, pauseIfPlaying: boolean) => {
    const v = videoRef.current;
    if (pauseIfPlaying && v && !v.paused) {
      v.pause();
      setIsPlaying(false);
    }
    seekTo(sec);
  };

  const rangeLength = Math.max(0, endSec - startSec);
  const estimatedFrameCount = Math.max(1, Math.round(rangeLength * sampleFps) + 1);
  const gaugeVisible = Boolean(activeVideoRun && showGauge);
  const viewportHeightExpr = isAnyFullscreen ? '(100dvh - 88px)' : '62dvh';
  const busy = isAnalyzing || isExporting;
  const canLockOn = !(centerTrack && trackingCamera.length > 0);
  const isCompositing = Boolean(
    !busy &&
      activeVideoRun &&
      activeVideoRun.frames.length > 0 &&
      ((centerTrack && trackingCamera.length > 0) || showSkeleton || highlightedMetric !== null),
  );

  return (
    <>
      <div className="card">
        <div className="card-title">
          <span>骨格推定</span>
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
            <span className="muted">MP4 / MOV 対応</span>
            <input
              type="file"
              accept="video/*"
              onChange={(e) => {
                const file = e.target.files?.[0];
                e.target.value = '';
                if (file) onSelectVideo(file);
              }}
            />
          </label>
        ) : (
          <>
            <div
              ref={fullscreenShellRef}
              className={`player-fullscreen-shell ${isPseudoFullscreen ? 'is-pseudo-fullscreen' : ''}`}
            >
              <div className={gaugeVisible ? 'video-with-gauge' : undefined}>
                <div className="video-stage">
                  <div
                    ref={viewportRef}
                    className={`video-viewport ${canLockOn && isLockOnMode ? 'lockon-active' : ''}`}
                    style={
                      videoAspect
                        ? {
                            width: `min(100%, calc(${viewportHeightExpr} * ${(videoAspect.width / videoAspect.height).toFixed(5)}))`,
                            aspectRatio: `${videoAspect.width} / ${videoAspect.height}`,
                          }
                        : undefined
                    }
                    onPointerDown={handleViewportPointerDown}
                    onPointerMove={handleViewportPointerMove}
                    onPointerUp={handleViewportPointerUp}
                    onPointerCancel={handleViewportPointerUp}
                  >
                    <video
                      key={videoUrl}
                      ref={videoRef}
                      src={`${videoUrl}#t=0.001`}
                      className="video-decoder-backing"
                      playsInline
                      muted
                      preload="auto"
                      onLoadedMetadata={handleLoadedMetadata}
                      onDurationChange={handleLoadedMetadata}
                      onCanPlay={handleLoadedMetadata}
                      onError={handleVideoError}
                      onLoadedData={(e) => {
                        handleLoadedMetadata();
                        if (isBusyRef.current) return;
                        const t = e.currentTarget.currentTime;
                        renderOverlayAtTime(t);
                        setCurrentTimeSec(t);
                      }}
                      onTimeUpdate={(e) => {
                        if (isBusyRef.current) return;
                        const v = e.currentTarget;
                        const canCheckEnd =
                          !v.seeking && performance.now() >= ignoreEndStopUntilRef.current;
                        if (canCheckEnd && !v.paused && durationSec > 0 && v.currentTime >= endSec - 0.02) {
                          v.pause();
                          v.currentTime = endSec;
                          renderOverlayAtTime(endSec);
                          setCurrentTimeSec(endSec);
                          setIsPlaying(false);
                          return;
                        }
                        if (v.paused && !v.seeking) {
                          renderOverlayAtTime(v.currentTime);
                          setCurrentTimeSec(v.currentTime);
                        }
                      }}
                      onSeeked={(e) => {
                        if (isBusyRef.current) return;
                        const t = e.currentTarget.currentTime;
                        pendingSeekTargetRef.current = null;
                        // iOS Safari は停止中シークで rVFC が発火しない場合があるため、seeked 完了時に確実に同期描画する
                        renderOverlayAtTime(t);
                        setCurrentTimeSec(t);
                      }}
                      onPlay={(e) => {
                        e.currentTarget.playbackRate = playbackRate;
                        setIsPlaying(true);
                      }}
                      onPause={() => setIsPlaying(false)}
                      onEnded={() => setIsPlaying(false)}
                    />
                    <canvas
                      ref={displayCanvasRef}
                      className={`video-composite-canvas ${isCompositing ? 'is-compositing' : ''}`}
                    />

                    <canvas
                      ref={markupCanvasRef}
                      className={`video-markup-canvas ${drawTool !== 'none' ? 'interactive' : ''}`}
                      onPointerDown={handleMarkupPointerDown}
                      onPointerMove={handleMarkupPointerMove}
                      onPointerUp={handleMarkupPointerUp}
                    />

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

                  {!busy && showAngles && activeFrame?.detected && (
                    <div
                      className="hud-overlay"
                      role="group"
                      aria-label="フォーム角度ハイライト切替"
                      onPointerDown={(e) => e.stopPropagation()}
                    >
                      {(
                        [
                          ['inclination', `内傾 ${activeFrame.bodyInclinationDeg}°`],
                          ['angulation', `外向傾 ${activeFrame.angulationDeg}°`],
                          ['shoulder', `肩 ${activeFrame.shoulderTiltDeg}°`],
                          ['leftKnee', `左膝 ${activeFrame.leftKneeFlexionDeg}°`],
                          ['rightKnee', `右膝 ${activeFrame.rightKneeFlexionDeg}°`],
                        ] as ReadonlyArray<readonly [HighlightMetricKey, string]>
                      ).map(([metricKey, label]) => {
                        const isSelected = highlightedMetric === metricKey;
                        return (
                          <button
                            key={metricKey}
                            type="button"
                            className={`hud-pill ${isSelected ? 'active' : ''}`}
                            aria-pressed={isSelected}
                            title="クリックで該当角度の3点を骨格上にハイライト表示／非表示"
                            onClick={(e) => {
                              e.stopPropagation();
                              setHighlightedMetric((prev) => (prev === metricKey ? null : metricKey));
                            }}
                          >
                            {label}
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>

                {gaugeVisible && activeVideoRun && (
                  <VerticalInclinationGauge
                    frames={activeVideoRun.frames}
                    turns={activeVideoRun.turns}
                    currentTimeSec={currentTimeSec}
                    currentInclinationDeg={
                      activeFrame?.detected ? activeFrame.bodyInclinationDeg : null
                    }
                    onScrub={handleGaugeScrub}
                    onClose={() => setShowGauge(false)}
                  />
                )}
              </div>

              <div className="playback-bar">
                <div className="playback-transport">
                  <button
                    type="button"
                    className="btn btn-icon"
                    disabled={busy}
                    onClick={handleRewindToStart}
                    aria-label="最初に戻る"
                    title="最初に戻る"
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
                    disabled={busy}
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
                    disabled={busy}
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
                    disabled={busy}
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
                  {activeVideoRun && (
                    <button
                      type="button"
                      className={`btn btn-chip ${showGauge ? 'active' : ''}`}
                      onClick={() => setShowGauge((prev) => !prev)}
                    >
                      内傾角ゲージ
                    </button>
                  )}
                  {canLockOn && (
                    <button
                      type="button"
                      className={`btn btn-chip ${isLockOnMode || targetPoint ? 'active' : ''}`}
                      aria-pressed={isLockOnMode}
                      onClick={handleToggleLockOnMode}
                    >
                      {isLockOnMode ? '対象をタップ中…' : targetPoint ? '対象指定済' : '対象指定'}
                    </button>
                  )}
                  <button
                    type="button"
                    className={`btn btn-chip ${showMarkupBar ? 'active' : ''}`}
                    aria-expanded={showMarkupBar}
                    onClick={handleToggleMarkupBar}
                  >
                    マークアップ
                  </button>
                  <label className="row muted" style={{ cursor: 'pointer' }}>
                    <input
                      type="checkbox"
                      checked={showSkeleton}
                      onChange={(e) => setShowSkeleton(e.target.checked)}
                    />
                    骨格表示
                  </label>
                  <label className="row muted" style={{ cursor: 'pointer' }}>
                    <input
                      type="checkbox"
                      checked={showAngles}
                      onChange={(e) => {
                        const next = e.target.checked;
                        setShowAngles(next);
                        if (!next) {
                          setHighlightedMetric(null);
                        }
                      }}
                    />
                    角度表示
                  </label>
                </div>

                <div className="playback-speed-group" aria-label="再生速度と出力">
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
                  <button
                    type="button"
                    className="btn btn-icon"
                    disabled={busy}
                    onClick={handleSaveSnapshot}
                    aria-label="現在のフレームを画像保存"
                    title="現在のフレームを画像保存（PNG）"
                  >
                    <svg
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2.1"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      aria-hidden="true"
                    >
                      <path d="M4 7h3l2-2h6l2 2h3a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2z" />
                      <circle cx="12" cy="13" r="3.5" />
                    </svg>
                  </button>
                  <button
                    type="button"
                    className="btn btn-icon"
                    disabled={busy}
                    onClick={handleDownloadVideo}
                    aria-label="動画をダウンロード"
                    title="動画をダウンロード（現在の表示・骨格を書き出し）"
                  >
                    <svg
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2.2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      aria-hidden="true"
                    >
                      <path d="M12 4v11" />
                      <path d="M7.5 11.5L12 16l4.5-4.5" />
                      <path d="M5 20h14" />
                    </svg>
                  </button>
                  <button
                    type="button"
                    className={`btn btn-icon ${isAnyFullscreen ? 'btn-primary' : ''}`}
                    onClick={() => void handleToggleFullscreen()}
                    aria-label={isAnyFullscreen ? '全画面を終了' : '全画面表示'}
                    title={isAnyFullscreen ? '全画面を終了' : '全画面表示'}
                  >
                    {isAnyFullscreen ? (
                      <svg
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2.2"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        aria-hidden="true"
                      >
                        <path d="M8 3v3a2 2 0 0 1-2 2H3" />
                        <path d="M21 8h-3a2 2 0 0 1-2-2V3" />
                        <path d="M3 16h3a2 2 0 0 1 2 2v3" />
                        <path d="M16 21v-3a2 2 0 0 1 2-2h3" />
                      </svg>
                    ) : (
                      <svg
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2.2"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        aria-hidden="true"
                      >
                        <path d="M8 3H5a2 2 0 0 0-2 2v3" />
                        <path d="M16 3h3a2 2 0 0 1 2 2v3" />
                        <path d="M3 16v3a2 2 0 0 0 2 2h3" />
                        <path d="M21 16v3a2 2 0 0 1-2 2h-3" />
                      </svg>
                    )}
                  </button>
                </div>
              </div>

              {showMarkupBar && (
                <div className="markup-bar" role="toolbar" aria-label="解析タブのマークアップバー">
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
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={shapes.length === 0}
                    onClick={() => {
                      setShapes([]);
                      setDraftShape(null);
                      setAngleBuffer([]);
                    }}
                  >
                    全消去
                  </button>
                </div>
              )}
            </div>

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

            {canLockOn && (isLockOnMode || targetPoint) && (
              <div className="row-between muted" style={{ marginTop: 6 }}>
                <span>
                  {isLockOnMode
                    ? '動画上のスキーヤーをタップ／ドラッグして離すとロックオンします'
                    : `ロックオン済み (${Math.round(targetPoint!.x * 100)}%, ${Math.round(targetPoint!.y * 100)}%)`}
                </span>
                <div className="row">
                  {targetPoint && (
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => {
                        setTargetPoint(null);
                        setIsLockOnMode(false);
                      }}
                    >
                      解除
                    </button>
                  )}
                  {isLockOnMode && (
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => setIsLockOnMode(false)}
                    >
                      キャンセル
                    </button>
                  )}
                </div>
              </div>
            )}

            {durationSec === 0 && videoLoadState !== 'ready' && (
              <div className="trim-block">
                {videoLoadState === 'loading' ? (
                  <div className="muted">動画を読み込み中…</div>
                ) : (
                  <div className="error-banner">
                    <div>
                      {videoLoadState === 'error'
                        ? `動画を読み込めませんでした。${videoLoadDetail}`
                        : '動画の読み込みが進みません。'}
                    </div>
                    <div style={{ marginTop: 6 }}>
                      4K・60fps や HDR（HEVC 10bit）の動画は、古い iPad などでは読み込めないことがあります。
                      写真アプリで 1080p に書き出し直した動画や、カメラ設定の「互換性優先」で撮った動画もお試しください。
                    </div>
                    <button
                      type="button"
                      className="btn btn-primary"
                      style={{ marginTop: 10 }}
                      onClick={handleRetryVideoLoad}
                    >
                      動画を読み込み直す
                    </button>
                  </div>
                )}
              </div>
            )}

            {durationSec > 0 && (
              <div className="trim-block">
                <TrimRangeBar
                  durationSec={durationSec}
                  startSec={startSec}
                  endSec={endSec}
                  currentTimeSec={currentTimeSec}
                  onChangeStart={(val, shouldSeek) => {
                    setStartSec(val);
                    if (shouldSeek) seekTo(val);
                  }}
                  onChangeEnd={(val, shouldSeek) => {
                    setEndSec(val);
                    if (shouldSeek) seekTo(val);
                  }}
                  onSeek={(sec) => handleGaugeScrub(sec, true)}
                />

                {rangeLength > deviceProfile.recommendedMaxRangeSec && (
                  <div className="warning-banner" style={{ marginTop: 8 }}>
                    {deviceProfile.isMobile
                      ? `スマホでは ${deviceProfile.recommendedMaxRangeSec} 秒以内に絞ると待ち時間を短縮し安定動作します。`
                      : `長時間の解析は ${deviceProfile.recommendedMaxRangeSec} 秒以内に絞ると高速に完了します。`}
                  </div>
                )}

                <div className="analysis-settings-grid" style={{ marginTop: 10 }}>
                  <select
                    className="select-input"
                    value={sampleFps}
                    onChange={(e) => setSampleFps(Number(e.target.value))}
                    aria-label="解析FPS"
                  >
                    <option value={8}>8 fps（スマホ高速）</option>
                    <option value={10}>10 fps（高速・省メモリ）</option>
                    <option value={12}>12 fps（標準）</option>
                    <option value={20}>20 fps（滑らか）</option>
                    <option value={30}>30 fps（ズレ最小・全フレーム）</option>
                  </select>
                  <select
                    className="select-input"
                    value={cameraView}
                    onChange={(e) => setCameraView(e.target.value as CameraViewAngle)}
                    aria-label="撮影方向"
                  >
                    <option value="front">正面撮り</option>
                    <option value="rear">追い撮り</option>
                  </select>
                  <select
                    className="select-input"
                    value={modelVariant}
                    onChange={(e) => setModelVariant(e.target.value as 'lite' | 'full')}
                    aria-label="AIモデル"
                  >
                    <option value="lite">高速（推奨）</option>
                    <option value="full">高精度</option>
                  </select>
                </div>

                <div className="row" style={{ marginTop: 12 }}>
                  <button
                    type="button"
                    className="btn btn-primary analysis-run-btn"
                    disabled={busy}
                    onClick={handleRunAnalysis}
                  >
                    {isAnalyzing
                      ? '解析中…'
                      : `AIフォーム解析を実行（約 ${estimatedFrameCount} フレーム）`}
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
                    {deviceProfile.isMobile && (
                      <div className="muted" style={{ marginTop: 6 }}>
                        解析中は画面を開いたままにしてください。画面ロックやほかのアプリへの切り替えで、解析が遅くなります。いつもより極端に遅い時は、ブラウザを一度終了して開き直してください。
                      </div>
                    )}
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
              <span>フォーム解析サマリー</span>
              <span className="muted">検出率 {currentRun.summary.detectionRatePct}%</span>
            </div>
            {currentRun.perf && (
              <div className="muted analysis-perf-note">
                解析 {currentRun.perf.totalSec.toFixed(1)} 秒（{currentRun.perf.frameCount} コマ、1コマあたり
                動画の読み出し待ち {Math.round(currentRun.perf.avgFrameReadMs)} ms ・ AI 推論{' '}
                {Math.round(currentRun.perf.avgInferMs)} ms
                {currentRun.perf.avgModelRunMs !== undefined &&
                  `（うちモデル計算 ${Math.round(currentRun.perf.avgModelRunMs)} ms）`}
                、モデル読み込み {currentRun.perf.modelLoadSec.toFixed(1)} 秒
                {(currentRun.perf.hiddenSec ?? 0) >= 1 &&
                  `、画面ロック・アプリ切り替えで隠れていた時間 ${currentRun.perf.hiddenSec!.toFixed(0)} 秒`}
                ）
              </div>
            )}
            <div className="metrics-grid">
              <div className="metric-box">
                <div className="metric-label">ターン数</div>
                <div className="metric-value" style={{ color: 'var(--accent)' }}>
                  {currentRun.summary.turnCount}
                  <span style={{ fontSize: '0.82rem', fontWeight: 400 }}> 回</span>
                </div>
                <div className="metric-sub">
                  左 {currentRun.summary.leftTurnCount} 回 / 右 {currentRun.summary.rightTurnCount}{' '}
                  回
                </div>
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
                <div className="metric-sub">
                  平均 {currentRun.summary.avgTurnDurationSec}s / ターン
                </div>
              </div>
              <div className="metric-box">
                <div className="metric-label">膝角度（左 / 右）</div>
                <div className="metric-value" style={{ fontSize: '1.08rem' }}>
                  左 {currentRun.summary.avgLeftKneeFlexionDeg}° / 右{' '}
                  {currentRun.summary.avgRightKneeFlexionDeg}°
                </div>
                <div className="metric-sub">左右平均 {currentRun.summary.avgKneeFlexionDeg}°</div>
              </div>
              <div className="metric-box">
                <div className="metric-label">肩傾き</div>
                <div className="metric-value">{currentRun.summary.avgShoulderTiltDeg}°</div>
                <div className="metric-sub">水平基準の平均</div>
              </div>
            </div>
          </div>

          {currentRun.turns.length > 0 && (
            <div className="card">
              <div className="card-title">
                <span>検出ターン一覧（{currentRun.turns.length} ターン）</span>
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
                    <div className="muted">
                      最小膝角 左 {turn.minLeftKneeAngleDeg}° / 右 {turn.minRightKneeAngleDeg}°
                    </div>
                    <div className="row" style={{ marginTop: 4 }}>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => seekTo(turn.peakSec)}
                      >
                        ピークを見る
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </>
  );
};

/**
 * スマホのタッチ操作に最適化した Pointer Events 方式の1本バー「トリミング」スライダー兼シークバー。
 *
 * iOS Safari / Android Chrome で不安定な二重 `<input type="range">` を廃止している。
 * 開始・終了ハンドルの近く（HANDLE_GRAB_PX 以内）を触るとトリミング範囲を変え、それ以外の場所を触ると
 * 黄色い再生位置（プレイヘッド）をその位置へ動かしてドラッグでシークする。指の上に時刻の吹き出しを出す。
 */
type TrimDragTarget = 'start' | 'end' | 'playhead';

/** トリミングハンドルを掴んだとみなす距離（px）。ハンドルの直径 28px に指の誤差を足した値。 */
const HANDLE_GRAB_PX = 20;

/** ドラッグ中のシーク要求の最小間隔（ミリ秒）。連続シークでデコーダが詰まらないよう間引く。 */
const DRAG_SEEK_INTERVAL_MS = 60;

/**
 * 指を離した後、シーク完了を待つ間プレイヘッドを離した位置に留める最大時間（ミリ秒）。
 * 4K 動画や低速端末ではシークに 1〜2 秒かかり、その間に元の位置へ戻って見えるのを防ぐ。
 */
const SCRUB_HOLD_MAX_MS = 3000;

/** シーク後の動画時刻が、離した位置とこの差（秒）以内になったら追従を動画側へ戻す。1コマ（30fps）強。 */
const SCRUB_SETTLE_SEC = 0.06;

const TrimRangeBar: React.FC<{
  durationSec: number;
  startSec: number;
  endSec: number;
  currentTimeSec: number;
  onChangeStart: (sec: number, shouldSeek: boolean) => void;
  onChangeEnd: (sec: number, shouldSeek: boolean) => void;
  /** プレイヘッドのドラッグ・タップによるシーク（秒、トリミング範囲内に丸め済み）。 */
  onSeek: (sec: number) => void;
}> = ({ durationSec, startSec, endSec, currentTimeSec, onChangeStart, onChangeEnd, onSeek }) => {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const draggingHandleRef = useRef<TrimDragTarget | null>(null);
  const [draggingHandle, setDraggingHandle] = useState<TrimDragTarget | null>(null);
  /** プレイヘッドのドラッグ中の位置（秒）。動画のシーク完了を待たずに指へ追従させるため別に持つ。 */
  const [scrubSec, setScrubSec] = useState<number | null>(null);
  const lastSeekMsRef = useRef(0);

  // 指を離した後は、動画のシークが追いつく（または SCRUB_HOLD_MAX_MS が過ぎる）まで離した位置を表示する
  useEffect(() => {
    if (scrubSec === null || draggingHandle === 'playhead') return;
    if (Math.abs(currentTimeSec - scrubSec) < SCRUB_SETTLE_SEC) {
      setScrubSec(null);
      return;
    }
    const timer = window.setTimeout(() => setScrubSec(null), SCRUB_HOLD_MAX_MS);
    return () => window.clearTimeout(timer);
  }, [scrubSec, currentTimeSec, draggingHandle]);

  const safeDur = Math.max(0.5, durationSec);
  const startPct = Math.max(0, Math.min(100, (startSec / safeDur) * 100));
  const endPct = Math.max(startPct, Math.min(100, (endSec / safeDur) * 100));
  const playheadSec = scrubSec ?? currentTimeSec;
  const playheadPct = Math.max(0, Math.min(100, (playheadSec / safeDur) * 100));

  /** クライアント X 座標を動画時刻（秒、丸めなし）へ変換する。 */
  const clientXToRawSec = (clientX: number): number => {
    const el = trackRef.current;
    if (!el) return 0;
    const rect = el.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    return ratio * safeDur;
  };
  /** トリミング用に 0.1 秒単位へ丸めた時刻。 */
  const clientXToSec = (clientX: number): number => Math.round(clientXToRawSec(clientX) * 10) / 10;

  const throttleSeek = (forceSeek: boolean): boolean => {
    const now = performance.now();
    const shouldSeek = forceSeek || now - lastSeekMsRef.current >= DRAG_SEEK_INTERVAL_MS;
    if (shouldSeek) lastSeekMsRef.current = now;
    return shouldSeek;
  };

  const applyHandleSec = (handle: 'start' | 'end', rawSec: number, forceSeek: boolean) => {
    const shouldSeek = throttleSeek(forceSeek);
    if (handle === 'start') {
      const next = Math.max(0, Math.min(rawSec, Math.max(0, endSec - 0.5)));
      onChangeStart(Math.round(next * 10) / 10, shouldSeek);
    } else {
      const next = Math.min(safeDur, Math.max(rawSec, Math.min(safeDur, startSec + 0.5)));
      onChangeEnd(Math.round(next * 10) / 10, shouldSeek);
    }
  };

  /** プレイヘッドを移動する。再生範囲外へは出さない（コマ送りと同じくトリミング範囲内でシークする）。 */
  const applyPlayheadSec = (rawSec: number, forceSeek: boolean) => {
    const sec = Math.max(startSec, Math.min(endSec, rawSec));
    setScrubSec(sec);
    if (throttleSeek(forceSeek)) onSeek(sec);
  };

  const applyDrag = (target: TrimDragTarget, clientX: number, force: boolean) => {
    if (target === 'playhead') applyPlayheadSec(clientXToRawSec(clientX), force);
    else applyHandleSec(target, clientXToSec(clientX), force);
  };

  /** 触った位置から操作対象を決める。近いトリミングハンドルが優先、それ以外はプレイヘッド。 */
  const pickTarget = (clientX: number): TrimDragTarget => {
    const el = trackRef.current;
    if (!el) return 'playhead';
    const rect = el.getBoundingClientRect();
    const x = clientX - rect.left;
    const startX = (startPct / 100) * rect.width;
    const endX = (endPct / 100) * rect.width;
    const distStart = Math.abs(x - startX);
    const distEnd = Math.abs(x - endX);
    if (Math.min(distStart, distEnd) > HANDLE_GRAB_PX) return 'playhead';
    return distStart < distEnd || (distStart === distEnd && x <= startX) ? 'start' : 'end';
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    const chosen = pickTarget(e.clientX);
    draggingHandleRef.current = chosen;
    setDraggingHandle(chosen);
    e.currentTarget.setPointerCapture(e.pointerId);
    applyDrag(chosen, e.clientX, true);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const active = draggingHandleRef.current;
    if (!active) return;
    applyDrag(active, e.clientX, false);
  };

  const handlePointerEnd = (e: React.PointerEvent<HTMLDivElement>) => {
    const active = draggingHandleRef.current;
    if (!active) return;
    applyDrag(active, e.clientX, true);
    draggingHandleRef.current = null;
    setDraggingHandle(null);
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const handleKeyAdjust = (handle: 'start' | 'end', e: React.KeyboardEvent<HTMLDivElement>) => {
    const delta = e.key === 'ArrowRight' || e.key === 'ArrowUp' ? 0.5 : e.key === 'ArrowLeft' || e.key === 'ArrowDown' ? -0.5 : 0;
    if (delta === 0) return;
    e.preventDefault();
    applyHandleSec(handle, (handle === 'start' ? startSec : endSec) + delta, true);
  };

  return (
    <>
      <div className="trim-header">
        <strong>トリミング</strong>
        <span className="muted" style={{ fontVariantNumeric: 'tabular-nums' }}>
          {startSec.toFixed(1)}s – {endSec.toFixed(1)}s（{Math.max(0, endSec - startSec).toFixed(1)}秒）
        </span>
      </div>
      <div
        className="trim-slider-touch"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerEnd}
        onPointerCancel={handlePointerEnd}
      >
        <div ref={trackRef} className="trim-track">
          <div
            className="trim-fill"
            style={{ left: `${startPct}%`, width: `${Math.max(0, endPct - startPct)}%` }}
          />
          <div
            className={`trim-playhead ${draggingHandle === 'playhead' ? 'dragging' : ''}`}
            style={{ left: `${playheadPct}%` }}
          >
            {draggingHandle === 'playhead' && <span className="trim-bubble">{playheadSec.toFixed(2)}s</span>}
          </div>

          <div
            role="slider"
            tabIndex={0}
            aria-label="トリミング開始位置"
            aria-valuemin={0}
            aria-valuemax={safeDur}
            aria-valuenow={startSec}
            className={`trim-handle start ${draggingHandle === 'start' ? 'dragging' : ''}`}
            style={{ left: `${startPct}%`, zIndex: draggingHandle === 'start' ? 5 : 3 }}
            onKeyDown={(e) => handleKeyAdjust('start', e)}
          >
            {draggingHandle === 'start' && (
              <span className="trim-bubble">{startSec.toFixed(1)}s</span>
            )}
          </div>

          <div
            role="slider"
            tabIndex={0}
            aria-label="トリミング終了位置"
            aria-valuemin={0}
            aria-valuemax={safeDur}
            aria-valuenow={endSec}
            className={`trim-handle end ${draggingHandle === 'end' ? 'dragging' : ''}`}
            style={{ left: `${endPct}%`, zIndex: draggingHandle === 'end' ? 5 : 4 }}
            onKeyDown={(e) => handleKeyAdjust('end', e)}
          >
            {draggingHandle === 'end' && (
              <span className="trim-bubble">{endSec.toFixed(1)}s</span>
            )}
          </div>
        </div>
      </div>
    </>
  );
};

/**
 * 動画の横に並べて表示する縦型の内傾角ゲージ／タイムライン（タップ＆ドラッグでスクラブ・閉じるボタン付き）。
 */
const VerticalInclinationGauge: React.FC<{
  frames: FrameMetrics[];
  turns: TurnSegment[];
  currentTimeSec: number;
  currentInclinationDeg: number | null;
  onScrub: (sec: number, pauseIfPlaying: boolean) => void;
  onClose: () => void;
}> = ({ frames, turns, currentTimeSec, currentInclinationDeg, onScrub, onClose }) => {
  const draggingRef = useRef(false);

  if (frames.length < 2) {
    return (
      <div className="vertical-gauge-panel">
        <div className="vertical-gauge-header">
          <div className="vertical-gauge-title">内傾角</div>
          <button
            type="button"
            className="vertical-gauge-close"
            onClick={onClose}
            aria-label="内傾角ゲージを閉じる"
            title="閉じる"
          >
            ×
          </button>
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

  const toX = (deg: number) => width / 2 + (deg / maxAbsDeg) * (width / 2 - padX);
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

  const clientYToTime = (svg: SVGSVGElement, clientY: number): number => {
    const rect = svg.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (clientY - rect.top) / Math.max(1, rect.height)));
    return minT + ratio * (maxT - minT);
  };

  const handlePointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    draggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    onScrub(clientYToTime(e.currentTarget, e.clientY), true);
  };

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!draggingRef.current) return;
    onScrub(clientYToTime(e.currentTarget, e.clientY), false);
  };

  const handlePointerEnd = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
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
        <button
          type="button"
          className="vertical-gauge-close"
          onClick={onClose}
          aria-label="内傾角ゲージを閉じる"
          title="閉じる"
        >
          ×
        </button>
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
          style={{
            width: '100%',
            height: '100%',
            display: 'block',
            cursor: 'ns-resize',
            touchAction: 'none',
          }}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerEnd}
          onPointerCancel={handlePointerEnd}
          role="slider"
          aria-label="縦型内傾角ゲージ（ドラッグで再生位置を選択）"
          aria-valuemin={minT}
          aria-valuemax={maxT}
          aria-valuenow={clampedTime}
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

          <line
            x1={width / 2}
            y1={padY}
            x2={width / 2}
            y2={height - padY}
            stroke="rgba(148, 163, 184, 0.45)"
            strokeDasharray="4 4"
          />

          <path d={pathD} fill="none" stroke="#38bdf8" strokeWidth={2.5} strokeLinejoin="round" />

          <line
            x1={padX}
            y1={cursorY}
            x2={width - padX}
            y2={cursorY}
            stroke="#fbbf24"
            strokeWidth={2}
          />
          {currentInclinationDeg !== null && (
            <circle
              cx={cursorX}
              cy={cursorY}
              r={4.5}
              fill="#fbbf24"
              stroke="#0b1220"
              strokeWidth={1.5}
            />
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
