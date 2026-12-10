/**
 * DEIMv2-Wholebody34 + RTMPose-WholeBody によるブラウザ内 2段階（Top-Down）骨格解析エンジン。
 *
 * 動画をサーバーへ送信せず、クライアントのオフスクリーン Canvas と
 * ONNX Runtime Web（WebGPU 優先、非対応環境は WASM フォールバック）で解析を完結する。
 *
 * 精度改善とモバイル制約の両立方針:
 *   1. 第1段（DEIMv2-Wholebody34）: 長辺 maxDimension 以下の縮小キャンバスでスキーヤーの全身枠を検出。
 *      CD-COCO 系のノイズ・逆光・雪面ハレーション耐性により遠景でも取りこぼしを抑える。
 *   2. 第2段（RTMPose-WholeBody M）: 検出した全身枠を「元動画のネイティブ解像度」から直接 192×256 へ
 *      クロップして推論するため、遠景の小さなスキーヤーでも関節解像度が潰れない。
 *   3. メモリ対策: 作業用 Canvas と入力 Float32Array バッファを使い回し、ONNX Tensor は毎フレーム dispose する。
 *
 * なお Motion Photo の人物切り抜きマスク生成のみ、従来の MediaPipe Pose Landmarker を補助利用する。
 */

import { FilesetResolver, PoseLandmarker } from '@mediapipe/tasks-vision';
import * as ort from 'onnxruntime-web';
import type { AnalysisSettings, AnalyzedRun, FrameMetrics, LandmarkPoint } from '../types';
import {
  computeFrameMetrics,
  detectTurns,
  generateCoachingFeedback,
  summarizeRun,
} from './skiMetrics';
import {
  RTMPOSE_INPUT_HEIGHT,
  RTMPOSE_INPUT_WIDTH,
  computeInitialTapRoi,
  computeRtmposeCropSpec,
  computeTrackingRoi,
  mapCocoWholeBody133ToLandmarks33,
  parseDeimv2BodyBoxesInRoi,
  rgbaToDeimv2BgrTensor,
  rgbaToRtmposeRgbTensor,
  selectTargetSkierBox,
  type DetectedBox,
  type PixelRect,
} from './topDownPose';

/** ONNX Runtime Web の WASM/JSEP ランタイム配信元（package.json の onnxruntime-web バージョンと一致させる）。 */
const ORT_WASM_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';

/** MediaPipe WASM ランタイム配信元（Motion Photo のセグメンテーション切り抜き補助用）。 */
const MEDIAPIPE_WASM_CDN =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm';

/** Google 公式ストレージの Pose Landmarker モデル URL（Motion Photo 切り抜き専用）。 */
const MEDIAPIPE_MODEL_URLS: Record<'lite' | 'full', string> = {
  lite: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
  full: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task',
};

/** DEIMv2 人物検出モデルの相対パス（public/models/ 配下に配置）。 */
const DEIMV2_MODEL_PATHS: Record<'lite' | 'full', string> = {
  lite: 'models/deimv2-wholebody34-atto-320.onnx',
  full: 'models/deimv2-wholebody34-pico-640.onnx',
};

/** RTMPose WholeBody 骨格推定モデルの相対パス（public/models/ 配下に配置）。 */
const RTMPOSE_MODEL_PATH = 'models/rtmpose-wholebody-m-256x192.onnx';

/** 雪煙やモーションブラーで一時的に人物検出が途切れた際、直前枠を維持して骨格推定を粘る最大フレーム数。 */
const MAX_MISSED_DETECTION_HOLD = 3;

/** 初期化済み ONNX セッションと利用中の実行プロバイダ種別。 */
interface TopDownRuntime {
  detector: ort.InferenceSession;
  pose: ort.InferenceSession;
  provider: 'webgpu' | 'wasm';
}

/** ロード済み ONNX セッションキャッシュ（モデル種別ごとに再利用する）。 */
const topDownRuntimeCache = new Map<string, Promise<TopDownRuntime>>();

/** ロード済み MediaPipe PoseLandmarker キャッシュ（Motion Photo 補助用）。 */
const landmarkerCache = new Map<string, Promise<PoseLandmarker>>();

/** ONNX Runtime 環境設定を1度だけ適用したかのフラグ。 */
let ortConfigured = false;

/** 解析進捗の通知ペイロード。 */
export interface AnalysisProgress {
  /** 現在のフェーズ。 */
  phase: 'loading-model' | 'analyzing' | 'finalizing';
  /** 0〜100 の進捗率。 */
  percent: number;
  /** ユーザー向け状況テキスト。 */
  message: string;
}

/** 1フレームの Top-Down 骨格推定結果。 */
export interface SingleFramePoseResult {
  landmarks: LandmarkPoint[] | null;
  box: DetectedBox | null;
}

/**
 * ONNX Runtime Web の WASM パスとスレッド数を現在のブラウザ環境に合わせて構成する。
 *
 * COOP/COEP ヘッダーが無効な環境（crossOriginIsolated=false）では SharedArrayBuffer が使えないため、
 * numThreads=1 を明示して不要な Worker 初期化エラーを防ぐ。
 */
function configureOrtEnvironment(): void {
  if (ortConfigured) return;
  ort.env.wasm.wasmPaths = ORT_WASM_CDN;
  const isolated = typeof self !== 'undefined' && Boolean(self.crossOriginIsolated);
  ort.env.wasm.numThreads = isolated
    ? Math.min(4, (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) || 2)
    : 1;
  ortConfigured = true;
}

/** アプリの BASE_URL を考慮して静的アセットの URL を解決する。 */
function resolveAssetUrl(relativePath: string): string {
  const base = import.meta.env.BASE_URL || '/';
  return `${base.endsWith('/') ? base : `${base}/`}${relativePath}`;
}

/**
 * ONNX モデルを取得し、WebGPU 優先・WASM フォールバックで InferenceSession を生成する。
 *
 * @param modelUrl モデルの公開 URL
 * @param preferWebGpu WebGPU プロバイダを優先試行するか
 */
async function createOrtSessionWithFallback(
  modelUrl: string,
  preferWebGpu: boolean,
): Promise<{ session: ort.InferenceSession; provider: 'webgpu' | 'wasm' }> {
  configureOrtEnvironment();

  const res = await fetch(modelUrl);
  if (!res.ok) {
    throw new Error(`ONNX モデルの読み込みに失敗しました (${res.status}): ${modelUrl}`);
  }
  const buffer = new Uint8Array(await res.arrayBuffer());

  const hasWebGpu =
    preferWebGpu && typeof navigator !== 'undefined' && 'gpu' in navigator;

  if (hasWebGpu) {
    try {
      const session = await ort.InferenceSession.create(buffer, {
        executionProviders: ['webgpu', 'wasm'],
        graphOptimizationLevel: 'all',
      });
      return { session, provider: 'webgpu' };
    } catch {
      // 一部 GPU ドライバや Safari 環境では WebGPU 初期化に失敗するため WASM へフォールバックする
    }
  }

  const session = await ort.InferenceSession.create(buffer, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  return { session, provider: 'wasm' };
}

/**
 * 指定バリアントの DEIMv2 + RTMPose セッション一式を取得（初回ロード＆キャッシュ）する。
 *
 * @param variant 検出モデル精度（lite: DEIMv2-Atto 320 / full: DEIMv2-Pico 640）
 * @param forceWasm WebGPU 推論エラー発生時に WASM 固定で再構築するためのフラグ
 */
async function getTopDownRuntime(
  variant: 'lite' | 'full',
  forceWasm = false,
): Promise<TopDownRuntime> {
  const cacheKey = `${variant}:${forceWasm ? 'wasm' : 'auto'}`;
  const cached = topDownRuntimeCache.get(cacheKey);
  if (cached) {
    return cached;
  }

  const loaderPromise = (async () => {
    const detUrl = resolveAssetUrl(DEIMV2_MODEL_PATHS[variant]);
    const poseUrl = resolveAssetUrl(RTMPOSE_MODEL_PATH);
    const preferWebGpu = !forceWasm;

    const [detResult, poseResult] = await Promise.all([
      createOrtSessionWithFallback(detUrl, preferWebGpu),
      createOrtSessionWithFallback(poseUrl, preferWebGpu),
    ]);

    const provider: 'webgpu' | 'wasm' =
      detResult.provider === 'webgpu' && poseResult.provider === 'webgpu' ? 'webgpu' : 'wasm';

    return {
      detector: detResult.session,
      pose: poseResult.session,
      provider,
    };
  })();

  topDownRuntimeCache.set(cacheKey, loaderPromise);
  loaderPromise.catch(() => {
    topDownRuntimeCache.delete(cacheKey);
  });
  return loaderPromise;
}

/**
 * 指定 ROI（または全画面）を `detCanvas` に描画して DEIMv2-Wholebody34 で人物枠を検出する。
 *
 * ROI 切り出し領域の縦横比を維持したまま `detCanvas` に収めることで、
 * 人物が極端に歪んで検出精度が落ちるのを防ぐ。
 */
async function runDeimv2OnRegion(params: {
  detector: ort.InferenceSession;
  source: HTMLVideoElement | HTMLCanvasElement;
  roi: PixelRect;
  maxDetSide: number;
  detCanvas: HTMLCanvasElement;
  detCtx: CanvasRenderingContext2D;
  detBuffer?: Float32Array;
}): Promise<{ bodies: DetectedBox[]; detBuffer: Float32Array }> {
  const { detector, source, roi, maxDetSide, detCanvas, detCtx } = params;
  const scale = Math.min(1, maxDetSide / Math.max(roi.width, roi.height));
  const targetW = Math.max(64, Math.round(roi.width * scale));
  const targetH = Math.max(64, Math.round(roi.height * scale));

  if (detCanvas.width !== targetW || detCanvas.height !== targetH) {
    detCanvas.width = targetW;
    detCanvas.height = targetH;
  }

  detCtx.drawImage(
    source,
    roi.x,
    roi.y,
    roi.width,
    roi.height,
    0,
    0,
    targetW,
    targetH,
  );
  const detImageData = detCtx.getImageData(0, 0, targetW, targetH);
  const detBuffer = rgbaToDeimv2BgrTensor(detImageData.data, targetW, targetH, params.detBuffer);

  const detInputName = detector.inputNames[0] ?? 'input_bgr';
  const detOutputName = detector.outputNames[0] ?? 'label_xyxy_score';
  const detTensor = new ort.Tensor('float32', detBuffer, [1, 3, targetH, targetW]);

  try {
    const detResults = await detector.run({ [detInputName]: detTensor });
    const outTensor = detResults[detOutputName];
    try {
      const outData = outTensor.data as Float32Array;
      const numQueries = Number(outTensor.dims[1] ?? Math.floor(outData.length / 6));
      const bodies = parseDeimv2BodyBoxesInRoi(outData, numQueries, roi, 0.3);
      return { bodies, detBuffer };
    } finally {
      outTensor.dispose();
    }
  } finally {
    detTensor.dispose();
  }
}

/**
 * 1フレームの描画ソースに対して追尾 ROI DEIMv2 人物検出 → ネイティブ解像度クロップ → RTMPose 骨格推定を実行する。
 *
 * 1. 前フレーム枠（または初期タップ位置）がある場合は、その周辺を元解像度から中央トリミングした ROI で
 *    DEIMv2 を実行する（遠景スキーヤーを拡大して検出精度を上げる）。
 * 2. ROI 内で見つからなかった場合は、同フレーム内で自動的に全画面検出へフォールバックする。
 * 3. 見つかった枠を元動画ネイティブ解像度から 192×256 へクロップして RTMPose を実行する。
 */
async function inferTopDownSingleFrame(params: {
  runtime: TopDownRuntime;
  source: HTMLVideoElement | HTMLCanvasElement;
  origWidth: number;
  origHeight: number;
  maxDetSide: number;
  detCanvas: HTMLCanvasElement;
  detCtx: CanvasRenderingContext2D;
  cropCtx: CanvasRenderingContext2D;
  prevBox: DetectedBox | null;
  missedCount: number;
  targetHintNorm?: { x: number; y: number } | null;
  detBuffer?: Float32Array;
  poseBuffer?: Float32Array;
}): Promise<{
  landmarks: LandmarkPoint[] | null;
  activeBox: DetectedBox | null;
  detectedThisFrame: boolean;
  detBuffer: Float32Array;
  poseBuffer: Float32Array;
}> {
  const {
    runtime,
    source,
    origWidth,
    origHeight,
    maxDetSide,
    detCanvas,
    detCtx,
    cropCtx,
    prevBox,
    missedCount,
    targetHintNorm,
  } = params;

  const fullRoi: PixelRect = { x: 0, y: 0, width: origWidth, height: origHeight };
  const focusedRoi = prevBox
    ? computeTrackingRoi(prevBox, origWidth, origHeight)
    : targetHintNorm
      ? computeInitialTapRoi(targetHintNorm, origWidth, origHeight)
      : null;

  // 1. 第1段: 追尾 ROI（ある場合）で DEIMv2 を実行し、ロスト時は全画面探索へフォールバックする
  let detBuffer = params.detBuffer;
  let targetBox: DetectedBox | null = null;

  if (focusedRoi) {
    const roiRun = await runDeimv2OnRegion({
      detector: runtime.detector,
      source,
      roi: focusedRoi,
      maxDetSide,
      detCanvas,
      detCtx,
      detBuffer,
    });
    detBuffer = roiRun.detBuffer;
    targetBox = selectTargetSkierBox(
      roiRun.bodies,
      prevBox,
      origWidth,
      origHeight,
      prevBox ? null : targetHintNorm,
    );
  }

  if (!targetBox) {
    const fullRun = await runDeimv2OnRegion({
      detector: runtime.detector,
      source,
      roi: fullRoi,
      maxDetSide,
      detCanvas,
      detCtx,
      detBuffer,
    });
    detBuffer = fullRun.detBuffer;
    targetBox = selectTargetSkierBox(
      fullRun.bodies,
      prevBox,
      origWidth,
      origHeight,
      prevBox ? null : targetHintNorm,
    );
  }

  // 一時的な雪煙などで検出が途切れた直後は、直前枠を最大 MAX_MISSED_DETECTION_HOLD フレーム維持する
  const detectedThisFrame = targetBox !== null;
  const activeBox =
    targetBox ?? (prevBox && missedCount < MAX_MISSED_DETECTION_HOLD ? prevBox : null);

  const poseBuffer =
    params.poseBuffer ?? new Float32Array(RTMPOSE_INPUT_WIDTH * RTMPOSE_INPUT_HEIGHT * 3);

  if (!activeBox) {
    return {
      landmarks: null,
      activeBox: null,
      detectedThisFrame: false,
      detBuffer: detBuffer ?? new Float32Array(0),
      poseBuffer,
    };
  }

  // 2. 第2段: 元動画のネイティブ解像度から 192×256 クロップを作成し RTMPose WholeBody で骨格推定する
  const cropSpec = computeRtmposeCropSpec(activeBox, origWidth, origHeight);
  cropCtx.fillStyle = '#000000';
  cropCtx.fillRect(0, 0, RTMPOSE_INPUT_WIDTH, RTMPOSE_INPUT_HEIGHT);

  if (cropSpec.srcRect.width > 0 && cropSpec.srcRect.height > 0) {
    cropCtx.drawImage(
      source,
      cropSpec.srcRect.x,
      cropSpec.srcRect.y,
      cropSpec.srcRect.width,
      cropSpec.srcRect.height,
      cropSpec.dstRect.x,
      cropSpec.dstRect.y,
      cropSpec.dstRect.width,
      cropSpec.dstRect.height,
    );
  }

  const cropImageData = cropCtx.getImageData(0, 0, RTMPOSE_INPUT_WIDTH, RTMPOSE_INPUT_HEIGHT);
  rgbaToRtmposeRgbTensor(
    cropImageData.data,
    RTMPOSE_INPUT_WIDTH,
    RTMPOSE_INPUT_HEIGHT,
    poseBuffer,
  );

  const poseInputName = runtime.pose.inputNames[0] ?? 'input';
  const whInputName = runtime.pose.inputNames[1] ?? 'bboxes_width_height';
  const poseOutputName = runtime.pose.outputNames[0] ?? 'keypoints_xy_score';

  const poseTensor = new ort.Tensor('float32', poseBuffer, [
    1,
    3,
    RTMPOSE_INPUT_HEIGHT,
    RTMPOSE_INPUT_WIDTH,
  ]);
  const whTensor = new ort.Tensor(
    'int64',
    BigInt64Array.from([BigInt(cropSpec.bboxWidthInt), BigInt(cropSpec.bboxHeightInt)]),
    [1, 2],
  );

  let landmarks: LandmarkPoint[] | null = null;
  try {
    const poseResults = await runtime.pose.run({
      [poseInputName]: poseTensor,
      [whInputName]: whTensor,
    });
    const kpTensor = poseResults[poseOutputName];
    try {
      const kpData = kpTensor.data as Float32Array;
      landmarks = mapCocoWholeBody133ToLandmarks33(
        kpData,
        cropSpec.boxOriginX,
        cropSpec.boxOriginY,
        origWidth,
        origHeight,
      );
    } finally {
      kpTensor.dispose();
    }
  } finally {
    poseTensor.dispose();
    whTensor.dispose();
  }

  return {
    landmarks,
    activeBox,
    detectedThisFrame,
    detBuffer: detBuffer ?? new Float32Array(0),
    poseBuffer,
  };
}

/**
 * Motion Photo 等の単発フレーム向けに DEIMv2 + RTMPose の骨格推定を実行するヘルパー。
 *
 * @param source 描画元の Canvas または Video 要素
 * @param variant 検出モデル精度（既定 `'full'`）
 * @param prevBox 連続フレーム追跡用の直前人物枠（省略可）
 */
export async function detectSkierPoseOnCanvas(
  source: HTMLCanvasElement,
  variant: 'lite' | 'full' = 'full',
  prevBox: DetectedBox | null = null,
): Promise<SingleFramePoseResult> {
  let runtime = await getTopDownRuntime(variant, false);
  const origWidth = source.width || 640;
  const origHeight = source.height || 360;
  const detCap = variant === 'lite' ? 384 : 640;
  const scale = Math.min(1, detCap / Math.max(origWidth, origHeight));

  const detCanvas = document.createElement('canvas');
  detCanvas.width = Math.max(64, Math.round(origWidth * scale));
  detCanvas.height = Math.max(64, Math.round(origHeight * scale));
  const detCtx = detCanvas.getContext('2d', { willReadFrequently: true });

  const cropCanvas = document.createElement('canvas');
  cropCanvas.width = RTMPOSE_INPUT_WIDTH;
  cropCanvas.height = RTMPOSE_INPUT_HEIGHT;
  const cropCtx = cropCanvas.getContext('2d', { willReadFrequently: true });

  if (!detCtx || !cropCtx) {
    return { landmarks: null, box: null };
  }

  try {
    const out = await inferTopDownSingleFrame({
      runtime,
      source,
      origWidth,
      origHeight,
      maxDetSide: detCap,
      detCanvas,
      detCtx,
      cropCtx,
      prevBox,
      missedCount: 0,
    });
    return { landmarks: out.landmarks, box: out.activeBox };
  } catch (err) {
    if (runtime.provider === 'webgpu') {
      runtime = await getTopDownRuntime(variant, true);
      const out = await inferTopDownSingleFrame({
        runtime,
        source,
        origWidth,
        origHeight,
        maxDetSide: detCap,
        detCanvas,
        detCtx,
        cropCtx,
        prevBox,
        missedCount: 0,
      });
      return { landmarks: out.landmarks, box: out.activeBox };
    }
    throw err;
  }
}

/**
 * Motion Photo 用の人物セグメンテーションマスク取得専用 MediaPipe PoseLandmarker を返す。
 *
 * 骨格推定自体は DEIMv2 + RTMPose に移行したが、軽量な人物切り抜きマスクは
 * 既存 Motion Photo 機能との互換維持のため本関数を残している。
 */
export async function getPoseLandmarker(
  variant: 'lite' | 'full',
  withSegmentation = false,
): Promise<PoseLandmarker> {
  const cacheKey = `${variant}:${withSegmentation ? 'seg' : 'pose'}`;
  const cached = landmarkerCache.get(cacheKey);
  if (cached) {
    return cached;
  }

  const loaderPromise = (async () => {
    const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_CDN);
    try {
      return await PoseLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: MEDIAPIPE_MODEL_URLS[variant],
          delegate: 'GPU',
        },
        runningMode: 'IMAGE',
        numPoses: 1,
        minPoseDetectionConfidence: 0.45,
        minPosePresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
        outputSegmentationMasks: withSegmentation,
      });
    } catch {
      return await PoseLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: MEDIAPIPE_MODEL_URLS[variant],
          delegate: 'CPU',
        },
        runningMode: 'IMAGE',
        numPoses: 1,
        minPoseDetectionConfidence: 0.45,
        minPosePresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
        outputSegmentationMasks: withSegmentation,
      });
    }
  })();

  landmarkerCache.set(cacheKey, loaderPromise);
  loaderPromise.catch(() => {
    landmarkerCache.delete(cacheKey);
  });
  return loaderPromise;
}

/**
 * `<video>` 要素を指定時刻へシークし、デコード完了を待つ。
 *
 * iOS Safari では `seeked` イベント直後に描画が間に合わない場合があるため、
 * わずかなフレーム待機を挟んで確実に描画可能にする。
 */
export async function seekVideoTo(video: HTMLVideoElement, timeSec: number): Promise<void> {
  const clamped = Math.max(0, Math.min(timeSec, Math.max(0, video.duration - 0.02)));
  if (Math.abs(video.currentTime - clamped) < 0.004 && video.readyState >= 2) {
    return;
  }

  await new Promise<void>((resolve, reject) => {
    const timeoutId = window.setTimeout(() => {
      cleanup();
      resolve();
    }, 4000);

    const onSeeked = () => {
      cleanup();
      requestAnimationFrame(() => resolve());
    };
    const onError = () => {
      cleanup();
      reject(new Error('動画フレームのシークに失敗しました。'));
    };
    const cleanup = () => {
      window.clearTimeout(timeoutId);
      video.removeEventListener('seeked', onSeeked);
      video.removeEventListener('error', onError);
    };

    video.addEventListener('seeked', onSeeked, { once: true });
    video.addEventListener('error', onError, { once: true });
    video.currentTime = clamped;
  });
}

/**
 * ローカル動画ファイルに対して区間指定の 2段階骨格解析（DEIMv2 + RTMPose）を実行し、AnalyzedRun を返す。
 *
 * @param videoUrl `URL.createObjectURL(file)` で生成したローカル Blob URL
 * @param fileName 元の動画ファイル名
 * @param settings 解析区間・FPS・解像度・モデル設定
 * @param onProgress 進捗通知コールバック
 * @param signal ユーザーによる中断用 AbortSignal
 */
export async function analyzeVideoRange(
  videoUrl: string,
  fileName: string,
  settings: AnalysisSettings,
  onProgress: (progress: AnalysisProgress) => void,
  signal?: AbortSignal,
): Promise<AnalyzedRun> {
  const detLabel =
    settings.modelVariant === 'lite' ? 'DEIMv2-Atto + RTMPose-M' : 'DEIMv2-Pico + RTMPose-M';

  onProgress({
    phase: 'loading-model',
    percent: 5,
    message: `AIモデル（${detLabel}）を読み込み中…`,
  });

  let runtime = await getTopDownRuntime(settings.modelVariant, false);
  if (signal?.aborted) {
    throw new DOMException('解析がキャンセルされました。', 'AbortError');
  }

  // 解析専用の非表示 video 要素を用意する（表示用プレイヤーと干渉しないため）
  const video = document.createElement('video');
  video.src = videoUrl;
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';

  await new Promise<void>((resolve, reject) => {
    video.onloadeddata = () => resolve();
    video.onerror = () =>
      reject(new Error('動画の読み込みに失敗しました。対応形式（MP4/MOV）か確認してください。'));
  });

  const origWidth = video.videoWidth || 640;
  const origHeight = video.videoHeight || 360;

  // DEIMv2 検出用キャンバス（lite は 384px 上限、full は設定解像度まで）
  const detCap =
    settings.modelVariant === 'lite' ? Math.min(settings.maxDimension, 384) : settings.maxDimension;
  const detScale = Math.min(1, detCap / Math.max(origWidth, origHeight));
  const detWidth = Math.max(64, Math.round(origWidth * detScale));
  const detHeight = Math.max(64, Math.round(origHeight * detScale));

  const detCanvas = document.createElement('canvas');
  detCanvas.width = detWidth;
  detCanvas.height = detHeight;
  const detCtx = detCanvas.getContext('2d', { willReadFrequently: true });

  // RTMPose 専用の 192×256 クロップキャンバス（毎フレーム使い回す）
  const cropCanvas = document.createElement('canvas');
  cropCanvas.width = RTMPOSE_INPUT_WIDTH;
  cropCanvas.height = RTMPOSE_INPUT_HEIGHT;
  const cropCtx = cropCanvas.getContext('2d', { willReadFrequently: true });

  if (!detCtx || !cropCtx) {
    throw new Error('解析用 Canvas 2D コンテキストを初期化できませんでした。');
  }

  const startSec = Math.max(0, settings.startSec);
  const endSec = Math.min(video.duration, Math.max(startSec + 0.5, settings.endSec));
  const stepSec = 1 / Math.max(4, settings.sampleFps);
  const timestamps: number[] = [];
  for (let t = startSec; t <= endSec + 1e-4; t += stepSec) {
    timestamps.push(Math.min(t, endSec));
  }

  const frames: FrameMetrics[] = [];
  let thumbnailDataUrl = '';
  const thumbIndex = Math.floor(timestamps.length * 0.35);

  let prevBox: DetectedBox | null = null;
  let missedCount = 0;
  let detBuffer: Float32Array | undefined;
  let poseBuffer: Float32Array | undefined;

  for (let i = 0; i < timestamps.length; i += 1) {
    if (signal?.aborted) {
      throw new DOMException('解析がキャンセルされました。', 'AbortError');
    }

    const t = timestamps[i];
    await seekVideoTo(video, t);

    let stepOut;
    try {
      stepOut = await inferTopDownSingleFrame({
        runtime,
        source: video,
        origWidth,
        origHeight,
        maxDetSide: detCap,
        detCanvas,
        detCtx,
        cropCtx,
        prevBox,
        missedCount,
        targetHintNorm: settings.initialTargetPoint,
        detBuffer,
        poseBuffer,
      });
    } catch (err) {
      // WebGPU 推論中に一部環境でシェーダ・オペレータ非対応エラーが起きた場合は WASM へ自動切替する
      if (runtime.provider === 'webgpu') {
        runtime = await getTopDownRuntime(settings.modelVariant, true);
        stepOut = await inferTopDownSingleFrame({
          runtime,
          source: video,
          origWidth,
          origHeight,
          maxDetSide: detCap,
          detCanvas,
          detCtx,
          cropCtx,
          prevBox,
          missedCount,
          targetHintNorm: settings.initialTargetPoint,
          detBuffer,
          poseBuffer,
        });
      } else {
        throw err;
      }
    }

    detBuffer = stepOut.detBuffer;
    poseBuffer = stepOut.poseBuffer;

    if (stepOut.detectedThisFrame) {
      prevBox = stepOut.activeBox;
      missedCount = 0;
    } else if (stepOut.activeBox) {
      missedCount += 1;
    } else {
      prevBox = null;
      missedCount = 0;
    }

    if (i === thumbIndex || (i === 0 && !thumbnailDataUrl)) {
      thumbnailDataUrl = createThumbnailDataUrl(video, origWidth, origHeight, 320);
    }

    const frameMetric = computeFrameMetrics(stepOut.landmarks, t);
    if (stepOut.activeBox) {
      frameMetric.bbox = {
        x: Math.round((stepOut.activeBox.x1 / origWidth) * 10000) / 10000,
        y: Math.round((stepOut.activeBox.y1 / origHeight) * 10000) / 10000,
        width: Math.round(((stepOut.activeBox.x2 - stepOut.activeBox.x1) / origWidth) * 10000) / 10000,
        height:
          Math.round(((stepOut.activeBox.y2 - stepOut.activeBox.y1) / origHeight) * 10000) / 10000,
      };
    }
    frames.push(frameMetric);

    const pct = 10 + Math.round(((i + 1) / timestamps.length) * 85);
    const epTag = runtime.provider === 'webgpu' ? 'WebGPU' : 'WASM';
    onProgress({
      phase: 'analyzing',
      percent: pct,
      message: `${detLabel} (${epTag}) 解析中 (${i + 1} / ${timestamps.length})`,
    });

    // UI スレッドが固まらないよう毎フレーム描画機会を譲る
    await new Promise<void>((r) => window.setTimeout(r, 0));
  }

  onProgress({
    phase: 'finalizing',
    percent: 98,
    message: 'ターン自動検出とコーチングを集計中…',
  });

  const turns = detectTurns(frames);
  const summary = summarizeRun(frames, turns);
  const coaching = generateCoachingFeedback(summary);

  // 非表示 video の参照を解放してモバイルのメモリを節約する
  video.removeAttribute('src');
  video.load();

  return {
    id: generateId(),
    createdAt: new Date().toISOString(),
    fileName,
    rangeSec: { start: startSec, end: endSec },
    videoSize: { width: origWidth, height: origHeight },
    thumbnailDataUrl,
    frames,
    turns,
    summary,
    coaching,
  };
}

/** サムネイル保存用に動画全体から軽量な JPEG Data URL を作成する。 */
function createThumbnailDataUrl(
  source: HTMLVideoElement | HTMLCanvasElement,
  sourceWidth: number,
  sourceHeight: number,
  maxWidth: number,
): string {
  const ratio = Math.min(1, maxWidth / Math.max(1, sourceWidth));
  const thumbCanvas = document.createElement('canvas');
  thumbCanvas.width = Math.max(1, Math.round(sourceWidth * ratio));
  thumbCanvas.height = Math.max(1, Math.round(sourceHeight * ratio));
  const tctx = thumbCanvas.getContext('2d');
  if (!tctx) return '';
  tctx.drawImage(source, 0, 0, thumbCanvas.width, thumbCanvas.height);
  return thumbCanvas.toDataURL('image/jpeg', 0.72);
}

/** ブラウザ互換のランダム ID を生成する。 */
function generateId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `run_${Date.now()}_${Math.random().toString(36).slice(2, 9)}`;
}
