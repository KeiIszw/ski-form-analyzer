/**
 * DEIMv2-N (COCO) + ViTPose-Base / RTMPose-M Body7 によるブラウザ内 2段階（Top-Down）骨格解析エンジン。
 *
 * 動画をサーバーへ送信せず、クライアントのオフスクリーン Canvas と
 * ONNX Runtime Web（WebGPU 優先、非対応環境・量子化モデルは WASM）で解析を完結する。
 *
 * パイプライン構成（実スキー動画ベンチマークに基づき選定）:
 *   1. 第1段（DEIMv2-N COCO 640×640）:
 *      前フレーム枠（または初期タップ位置）の周辺を元解像度から追尾 ROI トリミングして検出し、
 *      未検出時のみ全画面探索へ自動フォールバックする。
 *   2. 第2段（元動画ネイティブ解像度から 192×256 クロップ）:
 *      - `full`（既定・最高精度）: ViTPose-Base (UINT8)。全身黒ウェアや 50°超の深い内傾・
 *        横向き姿勢でもグローバル注意機構により左右脚と体幹を安定推定する。
 *      - `lite`（高速・足先付き）: RTMPose-M Body7-Halpe26 (FP32)。WebGPU 対応で高速に動作し、
 *        かかと・つま先を含む 26 関節を出力する。
 *   3. メモリ対策: 作業用 Canvas と Float32Array 入力バッファを使い回し、ONNX Tensor は毎フレーム dispose する。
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
  DEIMV2_COCO_INPUT_SIZE,
  RTMPOSE_INPUT_HEIGHT,
  RTMPOSE_INPUT_WIDTH,
  computeInitialTapRoi,
  computeRtmposeCropSpec,
  computeTrackingRoi,
  decodeRtmposeSimccToLandmarks33,
  decodeVitPoseHeatmapsToLandmarks33,
  parseDeimv2CocoPersonBoxesInRoi,
  rgbaToDeimv2CocoRgbTensor,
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

/** 第1段 人物検出モデル（DEIMv2-N COCO 640×640）の公開相対パス。 */
const DEIMV2_MODEL_PATH = 'models/deimv2-n-coco-640.onnx';

/** 第2段 骨格推定モデルの種別とメタデータ。 */
interface PoseModelSpec {
  path: string;
  kind: 'vitpose' | 'rtmpose-simcc';
  label: string;
  /** UINT8 量子化モデルは WebGPU だと GPU<->CPU 転送が頻発して遅くなるため WASM 固定にする。 */
  preferWebGpu: boolean;
}

/** モード別の第2段骨格推定モデル定義。 */
const POSE_MODEL_SPECS: Record<'lite' | 'full', PoseModelSpec> = {
  lite: {
    path: 'models/rtmpose-m-halpe26-256x192.onnx',
    kind: 'rtmpose-simcc',
    label: '高速モデル',
    // 動的バッチの SimCC グラフは macOS WebGPU で不安定になり得るため WASM で安定・高速実行する
    preferWebGpu: false,
  },
  full: {
    path: 'models/vitpose-base-u8-256x192.onnx',
    kind: 'vitpose',
    label: '高精度モデル',
    preferWebGpu: false,
  },
};

/** 雪煙やモーションブラーで一時的に人物検出が途切れた際、直前枠を維持して骨格推定を粘る最大フレーム数。 */
const MAX_MISSED_DETECTION_HOLD = 3;

/** 初期化済み ONNX セッション一式と実行プロバイダ種別。 */
interface TopDownRuntime {
  detector: ort.InferenceSession;
  pose: ort.InferenceSession;
  poseKind: 'vitpose' | 'rtmpose-simcc';
  detectorProvider: 'webgpu' | 'wasm';
  poseProvider: 'webgpu' | 'wasm';
}

/** 共有検出器キャッシュ（full/lite 間で DEIMv2-N セッションを再利用する）。 */
const detectorSessionCache = new Map<
  string,
  Promise<{ session: ort.InferenceSession; provider: 'webgpu' | 'wasm' }>
>();

/** 第2段骨格モデルキャッシュ。 */
const poseSessionCache = new Map<
  string,
  Promise<{ session: ort.InferenceSession; provider: 'webgpu' | 'wasm' }>
>();

/** ロード済み MediaPipe PoseLandmarker キャッシュ（Motion Photo 補助用）。 */
const landmarkerCache = new Map<string, Promise<PoseLandmarker>>();

/** ONNX Runtime 環境設定を1度だけ適用したかのフラグ。 */
let ortConfigured = false;

/**
 * ONNX Runtime Web の同一セッションへ並行 `run()` が走るのを防ぐ直列化キュー。
 * 動画変更や再解析が直前の推論終了と重なっても WASM/WebGPU 側がデッドロックしないようにする。
 */
let ortRunTail: Promise<void> = Promise.resolve();

/** ONNX 推論ブロックを直列実行する。 */
async function withOrtLock<T>(fn: () => Promise<T>): Promise<T> {
  const prev = ortRunTail;
  let release!: () => void;
  ortRunTail = new Promise<void>((resolve) => {
    release = resolve;
  });
  await prev;
  try {
    return await fn();
  } finally {
    release();
  }
}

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
    let webgpuTimer: number | undefined;
    try {
      const timeout = new Promise<never>((_, reject) => {
        webgpuTimer = window.setTimeout(
          () => reject(new Error('WebGPU 初期化タイムアウト')),
          12000,
        );
      });
      const session = await Promise.race([
        ort.InferenceSession.create(buffer, {
          executionProviders: ['webgpu', 'wasm'],
          graphOptimizationLevel: 'all',
        }),
        timeout,
      ]);
      return { session, provider: 'webgpu' };
    } catch {
      // 一部 GPU ドライバや Safari 環境では WebGPU 初期化が失敗・遅延するため WASM へフォールバックする
    } finally {
      if (webgpuTimer !== undefined) {
        window.clearTimeout(webgpuTimer);
      }
    }
  }

  const session = await ort.InferenceSession.create(buffer, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  return { session, provider: 'wasm' };
}

/** 検出器セッションを取得（キャッシュ共有）する。 */
function getDetectorSession(
  forceWasm: boolean,
): Promise<{ session: ort.InferenceSession; provider: 'webgpu' | 'wasm' }> {
  const key = forceWasm ? 'wasm' : 'auto';
  const cached = detectorSessionCache.get(key);
  if (cached) return cached;

  const p = createOrtSessionWithFallback(resolveAssetUrl(DEIMV2_MODEL_PATH), !forceWasm);
  detectorSessionCache.set(key, p);
  p.catch(() => detectorSessionCache.delete(key));
  return p;
}

/** 指定バリアントの骨格モデルセッションを取得（キャッシュ）する。 */
function getPoseSession(
  variant: 'lite' | 'full',
  forceWasm: boolean,
): Promise<{ session: ort.InferenceSession; provider: 'webgpu' | 'wasm' }> {
  const spec = POSE_MODEL_SPECS[variant];
  const useWebGpu = !forceWasm && spec.preferWebGpu;
  const key = `${variant}:${useWebGpu ? 'auto' : 'wasm'}`;
  const cached = poseSessionCache.get(key);
  if (cached) return cached;

  const p = createOrtSessionWithFallback(resolveAssetUrl(spec.path), useWebGpu);
  poseSessionCache.set(key, p);
  p.catch(() => poseSessionCache.delete(key));
  return p;
}

/**
 * 指定バリアントの検出器＋骨格推定器ランタイムを取得する。
 */
async function getTopDownRuntime(
  variant: 'lite' | 'full',
  forceWasm = false,
): Promise<TopDownRuntime> {
  const [detRes, poseRes] = await Promise.all([
    getDetectorSession(forceWasm),
    getPoseSession(variant, forceWasm),
  ]);
  return {
    detector: detRes.session,
    pose: poseRes.session,
    poseKind: POSE_MODEL_SPECS[variant].kind,
    detectorProvider: detRes.provider,
    poseProvider: poseRes.provider,
  };
}

/**
 * 指定 ROI（または全画面）を `640×640` の `detCanvas` へ描画し、DEIMv2-N (COCO) で人物枠を検出する。
 */
async function runDeimv2OnRegion(params: {
  detector: ort.InferenceSession;
  source: HTMLVideoElement | HTMLCanvasElement;
  roi: PixelRect;
  detCanvas: HTMLCanvasElement;
  detCtx: CanvasRenderingContext2D;
  detBuffer?: Float32Array;
}): Promise<{ bodies: DetectedBox[]; detBuffer: Float32Array }> {
  const { detector, source, roi, detCanvas, detCtx } = params;

  if (detCanvas.width !== DEIMV2_COCO_INPUT_SIZE || detCanvas.height !== DEIMV2_COCO_INPUT_SIZE) {
    detCanvas.width = DEIMV2_COCO_INPUT_SIZE;
    detCanvas.height = DEIMV2_COCO_INPUT_SIZE;
  }

  detCtx.drawImage(
    source,
    roi.x,
    roi.y,
    roi.width,
    roi.height,
    0,
    0,
    DEIMV2_COCO_INPUT_SIZE,
    DEIMV2_COCO_INPUT_SIZE,
  );
  const detImageData = detCtx.getImageData(0, 0, DEIMV2_COCO_INPUT_SIZE, DEIMV2_COCO_INPUT_SIZE);
  const detBuffer = rgbaToDeimv2CocoRgbTensor(
    detImageData.data,
    DEIMV2_COCO_INPUT_SIZE,
    DEIMV2_COCO_INPUT_SIZE,
    params.detBuffer,
  );

  const imgInputName = detector.inputNames[0] ?? 'images';
  const sizeInputName = detector.inputNames[1] ?? 'orig_target_sizes';
  const labelsOutName = detector.outputNames[0] ?? 'labels';
  const boxesOutName = detector.outputNames[1] ?? 'boxes';
  const scoresOutName = detector.outputNames[2] ?? 'scores';

  const imgTensor = new ort.Tensor('float32', detBuffer, [
    1,
    3,
    DEIMV2_COCO_INPUT_SIZE,
    DEIMV2_COCO_INPUT_SIZE,
  ]);
  const sizeTensor = new ort.Tensor(
    'int64',
    BigInt64Array.from([
      BigInt(Math.max(1, Math.round(roi.width))),
      BigInt(Math.max(1, Math.round(roi.height))),
    ]),
    [1, 2],
  );

  try {
    const results = await withOrtLock(() =>
      detector.run({
        [imgInputName]: imgTensor,
        [sizeInputName]: sizeTensor,
      }),
    );
    const labelsTensor = results[labelsOutName];
    const boxesTensor = results[boxesOutName];
    const scoresTensor = results[scoresOutName];
    try {
      const bodies = parseDeimv2CocoPersonBoxesInRoi(
        labelsTensor.data as BigInt64Array | Int32Array,
        boxesTensor.data as Float32Array,
        scoresTensor.data as Float32Array,
        roi,
        0.3,
      );
      return { bodies, detBuffer };
    } finally {
      labelsTensor.dispose();
      boxesTensor.dispose();
      scoresTensor.dispose();
    }
  } finally {
    imgTensor.dispose();
    sizeTensor.dispose();
  }
}

/**
 * 1フレームの描画ソースに対して追尾 ROI DEIMv2 検出 → ネイティブ解像度クロップ → 骨格推定を実行する。
 */
async function inferTopDownSingleFrame(params: {
  runtime: TopDownRuntime;
  source: HTMLVideoElement | HTMLCanvasElement;
  origWidth: number;
  origHeight: number;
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

  // 1. 第1段: 追尾 ROI（ある場合）で DEIMv2-N を実行し、未検出時は全画面探索へフォールバックする
  let detBuffer = params.detBuffer;
  let targetBox: DetectedBox | null = null;

  if (focusedRoi) {
    const roiRun = await runDeimv2OnRegion({
      detector: runtime.detector,
      source,
      roi: focusedRoi,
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

  // 2. 第2段: 元動画のネイティブ解像度から 192×256 クロップを作成し骨格推定を実行する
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
  const poseTensor = new ort.Tensor('float32', poseBuffer, [
    1,
    3,
    RTMPOSE_INPUT_HEIGHT,
    RTMPOSE_INPUT_WIDTH,
  ]);

  let landmarks: LandmarkPoint[] | null = null;
  try {
    const poseResults = await withOrtLock(() =>
      runtime.pose.run({ [poseInputName]: poseTensor }),
    );
    if (runtime.poseKind === 'vitpose') {
      const hmName = runtime.pose.outputNames[0] ?? 'heatmaps';
      const hmTensor = poseResults[hmName];
      try {
        const numKp = Number(hmTensor.dims[1] ?? 17);
        const hmH = Number(hmTensor.dims[2] ?? 64);
        const hmW = Number(hmTensor.dims[3] ?? 48);
        landmarks = decodeVitPoseHeatmapsToLandmarks33(
          hmTensor.data as Float32Array,
          cropSpec,
          origWidth,
          origHeight,
          numKp,
          hmW,
          hmH,
        );
      } finally {
        hmTensor.dispose();
      }
    } else {
      const sxName = runtime.pose.outputNames[0] ?? 'simcc_x';
      const syName = runtime.pose.outputNames[1] ?? 'simcc_y';
      const sxTensor = poseResults[sxName];
      const syTensor = poseResults[syName];
      try {
        const numKp = Number(sxTensor.dims[1] ?? 26);
        landmarks = decodeRtmposeSimccToLandmarks33(
          sxTensor.data as Float32Array,
          syTensor.data as Float32Array,
          numKp,
          cropSpec,
          origWidth,
          origHeight,
        );
      } finally {
        sxTensor.dispose();
        syTensor.dispose();
      }
    }
  } finally {
    poseTensor.dispose();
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
 * Motion Photo 等の単発フレーム向けに 2段階骨格推定を実行するヘルパー。
 */
export async function detectSkierPoseOnCanvas(
  source: HTMLCanvasElement,
  variant: 'lite' | 'full' = 'lite',
  prevBox: DetectedBox | null = null,
): Promise<SingleFramePoseResult> {
  let runtime = await getTopDownRuntime(variant, false);
  const origWidth = source.width || 640;
  const origHeight = source.height || 360;

  const detCanvas = document.createElement('canvas');
  detCanvas.width = DEIMV2_COCO_INPUT_SIZE;
  detCanvas.height = DEIMV2_COCO_INPUT_SIZE;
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
      detCanvas,
      detCtx,
      cropCtx,
      prevBox,
      missedCount: 0,
    });
    return { landmarks: out.landmarks, box: out.activeBox };
  } catch (err) {
    if (runtime.detectorProvider === 'webgpu' || runtime.poseProvider === 'webgpu') {
      runtime = await getTopDownRuntime(variant, true);
      const out = await inferTopDownSingleFrame({
        runtime,
        source,
        origWidth,
        origHeight,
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
 * `<video>` 要素を指定時刻へシークし、デコード済みフレームが Canvas へ確実に転送できる状態まで待つ。
 *
 * Safari / Chrome では `seeked` 直後に GPU 側のフレーム差し替えが1フレーム遅れる場合があるため、
 * 2回の `requestAnimationFrame`（`seeked` 後に描画フレームが確定するまで）を挟む。
 */
export async function seekVideoTo(
  video: HTMLVideoElement,
  timeSec: number,
  signal?: AbortSignal,
): Promise<void> {
  if (signal?.aborted) {
    throw new DOMException('解析がキャンセルされました。', 'AbortError');
  }

  const maxTime = Number.isFinite(video.duration) && video.duration > 0 ? Math.max(0, video.duration - 0.02) : timeSec;
  const clamped = Math.max(0, Math.min(timeSec, maxTime));
  if (Math.abs(video.currentTime - clamped) < 0.004 && video.readyState >= 2) {
    await new Promise<void>((r) => requestAnimationFrame(() => r()));
    return;
  }

  await new Promise<void>((resolve, reject) => {
    let settled = false;
    const finish = (err?: unknown) => {
      if (settled) return;
      settled = true;
      cleanup();
      if (err) {
        reject(err);
      } else {
        resolve();
      }
    };

    const timeoutId = window.setTimeout(() => {
      finish();
    }, 5000);

    const onSeeked = () => {
      // 2フレーム待機してデコード済みピクセルが Canvas drawImage に反映されるのを待つ
      requestAnimationFrame(() => {
        requestAnimationFrame(() => finish());
      });
    };
    const onError = () => {
      finish(new Error('動画フレームのシークに失敗しました。'));
    };
    const onAbort = () => {
      finish(new DOMException('解析がキャンセルされました。', 'AbortError'));
    };
    const cleanup = () => {
      window.clearTimeout(timeoutId);
      video.removeEventListener('seeked', onSeeked);
      video.removeEventListener('error', onError);
      signal?.removeEventListener('abort', onAbort);
    };

    video.addEventListener('seeked', onSeeked, { once: true });
    video.addEventListener('error', onError, { once: true });
    signal?.addEventListener('abort', onAbort, { once: true });
    video.currentTime = clamped;
  });
}

/**
 * 解析専用の非表示 `<video>` 要素を DOM へ一時接続して確実にデコード可能な状態（readyState >= 2）まで待つ。
 *
 * Safari / モバイルブラウザでは DOM に未接続の `<video>` に `src` を差し替えた際、
 * `loadeddata` が発火せず永久待機になることがあるため、画面外へ一時マウントし `load()` とタイムアウトを明示する。
 */
export async function loadAnalysisVideoElement(
  videoUrl: string,
  signal?: AbortSignal,
): Promise<{ video: HTMLVideoElement; dispose: () => void }> {
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';
  // Safari / Chrome でフレームデコードが間引かれないよう、画面端の極小・ほぼ透明要素として可視領域に配置する
  video.style.position = 'fixed';
  video.style.right = '0';
  video.style.bottom = '0';
  video.style.width = '2px';
  video.style.height = '2px';
  video.style.opacity = '0.01';
  video.style.pointerEvents = 'none';
  video.style.zIndex = '-1';
  document.body.appendChild(video);

  const dispose = () => {
    try {
      video.pause();
      video.removeAttribute('src');
      video.load();
    } catch {
      // 破棄時エラーは無視
    }
    if (video.parentNode) {
      video.parentNode.removeChild(video);
    }
  };

  try {
    await new Promise<void>((resolve, reject) => {
      if (signal?.aborted) {
        reject(new DOMException('解析がキャンセルされました。', 'AbortError'));
        return;
      }

      let settled = false;
      const finish = (err?: unknown) => {
        if (settled) return;
        settled = true;
        cleanup();
        if (err) {
          reject(err);
        } else {
          resolve();
        }
      };

      const timeoutId = window.setTimeout(() => {
        // readyState >= 1 かつ映像サイズが取れていれば継続を試みる
        if (video.readyState >= 1 && video.videoWidth > 0) {
          finish();
        } else {
          finish(
            new Error(
              '動画の読み込みがタイムアウトしました。別形式（H.264 MP4）か再選択をお試しください。',
            ),
          );
        }
      }, 15000);

      const onReady = () => {
        if (video.readyState >= 2 && video.videoWidth > 0) {
          finish();
        }
      };
      const onError = () => {
        finish(new Error('動画の読み込みに失敗しました。対応形式（MP4/MOV）か確認してください。'));
      };
      const onAbort = () => {
        finish(new DOMException('解析がキャンセルされました。', 'AbortError'));
      };
      const cleanup = () => {
        window.clearTimeout(timeoutId);
        video.removeEventListener('loadeddata', onReady);
        video.removeEventListener('canplay', onReady);
        video.removeEventListener('error', onError);
        signal?.removeEventListener('abort', onAbort);
      };

      video.addEventListener('loadeddata', onReady);
      video.addEventListener('canplay', onReady);
      video.addEventListener('error', onError, { once: true });
      signal?.addEventListener('abort', onAbort, { once: true });

      // リスナー登録後に src を設定して load() を明示呼び出しする
      video.src = videoUrl;
      video.load();
      onReady();
    });

    return { video, dispose };
  } catch (err) {
    dispose();
    throw err;
  }
}

/**
 * ローカル動画ファイルに対して区間指定の 2段階骨格解析を実行し、AnalyzedRun を返す。
 *
 * @param existingVideo すでに画面上にマウント済みの `<video>` 要素（渡した場合は複製せず再利用し、
 *   Safari / Chrome で同一 Blob URL に対する多重デコーダ生成による再生フリーズを防ぐ）
 */
export async function analyzeVideoRange(
  videoUrl: string,
  fileName: string,
  settings: AnalysisSettings,
  onProgress: (progress: AnalysisProgress) => void,
  signal?: AbortSignal,
  existingVideo?: HTMLVideoElement | null,
): Promise<AnalyzedRun> {
  const spec = POSE_MODEL_SPECS[settings.modelVariant];

  onProgress({
    phase: 'loading-model',
    percent: 5,
    message: `AIモデル（${spec.label}）を読み込み中…`,
  });

  let runtime = await getTopDownRuntime(settings.modelVariant, false);
  if (signal?.aborted) {
    throw new DOMException('解析がキャンセルされました。', 'AbortError');
  }

  onProgress({
    phase: 'loading-model',
    percent: 8,
    message: '動画フレームをデコード準備中…',
  });

  // 既存 <video> がデコード済みならそのまま再利用して多重デコーダ衝突を回避する
  const canReuseExisting = Boolean(
    existingVideo && existingVideo.readyState >= 2 && existingVideo.videoWidth > 0,
  );
  let video: HTMLVideoElement;
  let disposeVideo: () => void;

  if (canReuseExisting && existingVideo) {
    existingVideo.pause();
    video = existingVideo;
    disposeVideo = () => {
      // 画面表示用 <video> 自体は破棄せず、再生可能な停止状態に保つ
      video.pause();
    };
  } else {
    const loaded = await loadAnalysisVideoElement(videoUrl, signal);
    video = loaded.video;
    disposeVideo = loaded.dispose;
  }

  try {
    const origWidth = video.videoWidth || 640;
    const origHeight = video.videoHeight || 360;

    const detCanvas = document.createElement('canvas');
    detCanvas.width = DEIMV2_COCO_INPUT_SIZE;
    detCanvas.height = DEIMV2_COCO_INPUT_SIZE;
    const detCtx = detCanvas.getContext('2d', { willReadFrequently: true });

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
      await seekVideoTo(video, t, signal);
      // 実際にデコード着地した時刻を記録することで、GOP 境界や 29.97fps 丸めによる骨格ズレを防ぐ
      const actualTimeSec = Number.isFinite(video.currentTime) ? video.currentTime : t;

      let stepOut;
      try {
        stepOut = await inferTopDownSingleFrame({
          runtime,
          source: video,
          origWidth,
          origHeight,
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
        if (runtime.detectorProvider === 'webgpu' || runtime.poseProvider === 'webgpu') {
          runtime = await getTopDownRuntime(settings.modelVariant, true);
          stepOut = await inferTopDownSingleFrame({
            runtime,
            source: video,
            origWidth,
            origHeight,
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

      const frameMetric = computeFrameMetrics(
        stepOut.landmarks,
        actualTimeSec,
        settings.cameraView ?? 'rear',
      );
      if (stepOut.activeBox) {
        frameMetric.bbox = {
          x: Math.round((stepOut.activeBox.x1 / origWidth) * 10000) / 10000,
          y: Math.round((stepOut.activeBox.y1 / origHeight) * 10000) / 10000,
          width:
            Math.round(((stepOut.activeBox.x2 - stepOut.activeBox.x1) / origWidth) * 10000) / 10000,
          height:
            Math.round(((stepOut.activeBox.y2 - stepOut.activeBox.y1) / origHeight) * 10000) / 10000,
        };
      }
      frames.push(frameMetric);

      const pct = 10 + Math.round(((i + 1) / timestamps.length) * 85);
      const epTag =
        runtime.detectorProvider === 'webgpu' || runtime.poseProvider === 'webgpu'
          ? runtime.poseProvider === 'webgpu'
            ? 'WebGPU'
            : 'WebGPU+WASM'
          : 'WASM';
      onProgress({
        phase: 'analyzing',
        percent: pct,
        message: `${spec.label} (${epTag}) 解析中 (${i + 1} / ${timestamps.length})`,
      });

      await new Promise<void>((r) => window.setTimeout(r, 0));
    }

    // 稀にシーク着地時刻が前後した場合でも補間・ターン検出が壊れないよう昇順に整える
    frames.sort((a, b) => a.timeSec - b.timeSec);

    onProgress({
      phase: 'finalizing',
      percent: 98,
      message: 'ターン自動検出とコーチングを集計中…',
    });

    const turns = detectTurns(frames);
    const summary = summarizeRun(frames, turns);
    const coaching = generateCoachingFeedback(summary);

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
  } finally {
    disposeVideo();
  }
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
