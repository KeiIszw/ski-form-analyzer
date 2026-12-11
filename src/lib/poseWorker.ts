/**
 * DEIMv2-N (COCO) + RTMPose-M / ViTPose-Base の 2段階 ONNX 骨格推論を実行する専用 Web Worker。
 *
 * ONNX Runtime Web の WASM 推論をメイン UI スレッドから完全に分離することで、
 * 動画変更後の再解析や長尺クリップ解析中でもブラウザタブの応答停止（フリーズ）を防ぐ。
 * また、macOS 等で動画切替時に不安定になりやすい WebGPU を使わず Worker 内 WASM で安定実行する。
 */

import * as ort from 'onnxruntime-web/wasm';
import type { LandmarkPoint } from '../types';
import { fetchModelBytesWithCache } from './modelLoader';
import {
  DEIMV2_COCO_INPUT_SIZE,
  RTMPOSE_INPUT_HEIGHT,
  RTMPOSE_INPUT_WIDTH,
  computeInitialTapRoi,
  computeRtmposeCropSpec,
  computeTrackingRoi,
  decodeRtmposeSimccToLandmarks33,
  decodeVitPoseHeatmapsToLandmarks33,
  evaluatePoseTrackingConfidence,
  parseDeimv2CocoPersonBoxesInRoi,
  rgbaToDeimv2CocoRgbTensor,
  rgbaToRtmposeRgbTensor,
  selectTargetSkierBox,
  type DetectedBox,
  type PixelRect,
} from './topDownPose';

/** ONNX Runtime Web の WASM ランタイム配信元（package.json の onnxruntime-web バージョンと一致させる）。 */
const ORT_WASM_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';

/** 雪煙やモーションブラーで一時的に人物検出が途切れた際、直前枠を維持して骨格推定を粘る最大フレーム数。 */
const MAX_MISSED_DETECTION_HOLD = 3;

export type PoseModelKind = 'vitpose' | 'rtmpose-simcc';

/** メインスレッドから Worker へ送るメッセージ。 */
export type PoseWorkerRequest =
  | {
      type: 'init';
      id: number;
      detectorUrl: string;
      poseUrl: string;
      poseKind: PoseModelKind;
    }
  | {
      type: 'infer';
      id: number;
      detectorUrl: string;
      poseUrl: string;
      poseKind: PoseModelKind;
      bitmap: ImageBitmap;
      origWidth: number;
      origHeight: number;
      prevBox: DetectedBox | null;
      missedCount: number;
      targetHintNorm: { x: number; y: number } | null;
      /** true の場合、直前骨格から推定した prevBox で DEIMv2 検出を省略し、低信頼時のみ自動フォールバックする。 */
      skipDetector?: boolean;
    };

/** Worker からメインスレッドへ返すメッセージ。 */
export type PoseWorkerResponse =
  | {
      type: 'init-ok';
      id: number;
    }
  | {
      type: 'infer-ok';
      id: number;
      landmarks: LandmarkPoint[] | null;
      activeBox: DetectedBox | null;
      detectedThisFrame: boolean;
      usedDetector: boolean;
      /** このコマで ONNX モデルの計算（session.run）にかかった時間（ミリ秒）。前処理の遅さと切り分けるため。 */
      modelRunMs: number;
    }
  | {
      type: 'error';
      id: number;
      message: string;
    };

const sessionCache = new Map<string, Promise<ort.InferenceSession>>();
let ortInitialized = false;

let detCanvas: OffscreenCanvas | null = null;
let detCtx: OffscreenCanvasRenderingContext2D | null = null;
let cropCanvas: OffscreenCanvas | null = null;
let cropCtx: OffscreenCanvasRenderingContext2D | null = null;
let detBuffer: Float32Array | undefined;
let poseBuffer: Float32Array | undefined;

/** Worker 内の ONNX Runtime Web WASM 環境を初期化する。 */
function ensureOrtEnv(): void {
  if (ortInitialized) return;
  ort.env.wasm.wasmPaths = ORT_WASM_CDN;
  // Worker 内では単一スレッド SIMD WASM とすることで SharedArrayBuffer や多重 Worker 起因のハングを避ける
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ortInitialized = true;
}

/** 指定 URL の ONNX セッションをキャッシュ付きで取得する。 */
function getOrCreateSession(modelUrl: string): Promise<ort.InferenceSession> {
  const cached = sessionCache.get(modelUrl);
  if (cached) return cached;

  ensureOrtEnv();
  const promise = (async () => {
    const buffer = await fetchModelBytesWithCache(modelUrl);
    return ort.InferenceSession.create(buffer, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
  })();

  sessionCache.set(modelUrl, promise);
  promise.catch(() => sessionCache.delete(modelUrl));
  return promise;
}

/** 使い回す OffscreenCanvas 2D コンテキストを初期化する。 */
function ensureCanvases(): {
  dCtx: OffscreenCanvasRenderingContext2D;
  cCtx: OffscreenCanvasRenderingContext2D;
} {
  if (!detCanvas || !detCtx) {
    detCanvas = new OffscreenCanvas(DEIMV2_COCO_INPUT_SIZE, DEIMV2_COCO_INPUT_SIZE);
    detCtx = detCanvas.getContext('2d', { willReadFrequently: true });
  }
  if (!cropCanvas || !cropCtx) {
    cropCanvas = new OffscreenCanvas(RTMPOSE_INPUT_WIDTH, RTMPOSE_INPUT_HEIGHT);
    cropCtx = cropCanvas.getContext('2d', { willReadFrequently: true });
  }
  if (!detCtx || !cropCtx) {
    throw new Error('Worker 内で OffscreenCanvas 2D コンテキストを初期化できませんでした。');
  }
  return { dCtx: detCtx, cCtx: cropCtx };
}

/** 指定 ROI（または全画面）に対して DEIMv2-N で人物枠を検出する。 */
async function runDetectorOnRoi(
  detector: ort.InferenceSession,
  bitmap: ImageBitmap,
  roi: PixelRect,
  dCtx: OffscreenCanvasRenderingContext2D,
): Promise<DetectedBox[]> {
  dCtx.drawImage(
    bitmap,
    roi.x,
    roi.y,
    roi.width,
    roi.height,
    0,
    0,
    DEIMV2_COCO_INPUT_SIZE,
    DEIMV2_COCO_INPUT_SIZE,
  );
  const detImageData = dCtx.getImageData(0, 0, DEIMV2_COCO_INPUT_SIZE, DEIMV2_COCO_INPUT_SIZE);
  detBuffer = rgbaToDeimv2CocoRgbTensor(
    detImageData.data,
    DEIMV2_COCO_INPUT_SIZE,
    DEIMV2_COCO_INPUT_SIZE,
    detBuffer,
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
    const runStartMs = performance.now();
    const results = await detector.run({
      [imgInputName]: imgTensor,
      [sizeInputName]: sizeTensor,
    });
    modelRunMsThisFrame += performance.now() - runStartMs;
    const labelsTensor = results[labelsOutName];
    const boxesTensor = results[boxesOutName];
    const scoresTensor = results[scoresOutName];
    try {
      return parseDeimv2CocoPersonBoxesInRoi(
        labelsTensor.data as BigInt64Array | Int32Array,
        boxesTensor.data as Float32Array,
        scoresTensor.data as Float32Array,
        roi,
        0.3,
      );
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

/** 指定クロップ枠に対して第2段骨格推定モデル（RTMPose-M / ViTPose-Base）を実行する。 */
async function runPoseOnBox(
  pose: ort.InferenceSession,
  poseKind: PoseModelKind,
  bitmap: ImageBitmap,
  box: DetectedBox,
  origWidth: number,
  origHeight: number,
  cCtx: OffscreenCanvasRenderingContext2D,
): Promise<LandmarkPoint[] | null> {
  const cropSpec = computeRtmposeCropSpec(box, origWidth, origHeight);
  cCtx.fillStyle = '#000000';
  cCtx.fillRect(0, 0, RTMPOSE_INPUT_WIDTH, RTMPOSE_INPUT_HEIGHT);
  if (cropSpec.srcRect.width > 0 && cropSpec.srcRect.height > 0) {
    cCtx.drawImage(
      bitmap,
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

  const cropImageData = cCtx.getImageData(0, 0, RTMPOSE_INPUT_WIDTH, RTMPOSE_INPUT_HEIGHT);
  poseBuffer = rgbaToRtmposeRgbTensor(
    cropImageData.data,
    RTMPOSE_INPUT_WIDTH,
    RTMPOSE_INPUT_HEIGHT,
    poseBuffer,
  );

  const poseInputName = pose.inputNames[0] ?? 'input';
  const poseTensor = new ort.Tensor('float32', poseBuffer, [
    1,
    3,
    RTMPOSE_INPUT_HEIGHT,
    RTMPOSE_INPUT_WIDTH,
  ]);

  try {
    const runStartMs = performance.now();
    const poseResults = await pose.run({ [poseInputName]: poseTensor });
    modelRunMsThisFrame += performance.now() - runStartMs;
    if (poseKind === 'vitpose') {
      const hmName = pose.outputNames[0] ?? 'heatmaps';
      const hmTensor = poseResults[hmName];
      try {
        const numKp = Number(hmTensor.dims[1] ?? 17);
        const hmH = Number(hmTensor.dims[2] ?? 64);
        const hmW = Number(hmTensor.dims[3] ?? 48);
        return decodeVitPoseHeatmapsToLandmarks33(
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
      const sxName = pose.outputNames[0] ?? 'simcc_x';
      const syName = pose.outputNames[1] ?? 'simcc_y';
      const sxTensor = poseResults[sxName];
      const syTensor = poseResults[syName];
      try {
        const numKp = Number(sxTensor.dims[1] ?? 26);
        return decodeRtmposeSimccToLandmarks33(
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
}

/** 1フレームの ImageBitmap に対して追尾 ROI 検出（または骨格追尾省略）→ 骨格推定を実行する。 */
/** 処理中のコマで session.run にかかった累計時間（ミリ秒）。直列キューで1コマずつ処理するので共有変数で足りる。 */
let modelRunMsThisFrame = 0;

async function inferFrameInWorker(req: Extract<PoseWorkerRequest, { type: 'infer' }>): Promise<{
  landmarks: LandmarkPoint[] | null;
  activeBox: DetectedBox | null;
  detectedThisFrame: boolean;
  usedDetector: boolean;
}> {
  const { bitmap, origWidth, origHeight, prevBox, missedCount, targetHintNorm, skipDetector } = req;
  try {
    const [detector, pose] = await Promise.all([
      getOrCreateSession(req.detectorUrl),
      getOrCreateSession(req.poseUrl),
    ]);
    const { dCtx, cCtx } = ensureCanvases();

    // 高速化パス: 直前骨格から推定した枠が十分信頼できる間は DEIMv2-N を省略して直接骨格推定する
    if (skipDetector && prevBox) {
      const trackedLandmarks = await runPoseOnBox(
        pose,
        req.poseKind,
        bitmap,
        prevBox,
        origWidth,
        origHeight,
        cCtx,
      );
      const { avgCoreConfidence, coreAllVisible } =
        evaluatePoseTrackingConfidence(trackedLandmarks);
      if (coreAllVisible && avgCoreConfidence >= 0.48) {
        return {
          landmarks: trackedLandmarks,
          activeBox: prevBox,
          detectedThisFrame: true,
          usedDetector: false,
        };
      }
      // 信頼度が下がったフレームはそのまま DEIMv2-N 再検出へ自動フォールバックする
    }

    const fullRoi: PixelRect = { x: 0, y: 0, width: origWidth, height: origHeight };
    const focusedRoi = prevBox
      ? computeTrackingRoi(prevBox, origWidth, origHeight)
      : targetHintNorm
        ? computeInitialTapRoi(targetHintNorm, origWidth, origHeight)
        : null;

    let targetBox: DetectedBox | null = null;
    if (focusedRoi) {
      const bodies = await runDetectorOnRoi(detector, bitmap, focusedRoi, dCtx);
      targetBox = selectTargetSkierBox(
        bodies,
        prevBox,
        origWidth,
        origHeight,
        prevBox ? null : targetHintNorm,
      );
    }

    if (!targetBox) {
      const bodies = await runDetectorOnRoi(detector, bitmap, fullRoi, dCtx);
      targetBox = selectTargetSkierBox(
        bodies,
        prevBox,
        origWidth,
        origHeight,
        prevBox ? null : targetHintNorm,
      );
    }

    const detectedThisFrame = targetBox !== null;
    const activeBox =
      targetBox ?? (prevBox && missedCount < MAX_MISSED_DETECTION_HOLD ? prevBox : null);

    if (!activeBox) {
      return { landmarks: null, activeBox: null, detectedThisFrame: false, usedDetector: true };
    }

    const landmarks = await runPoseOnBox(
      pose,
      req.poseKind,
      bitmap,
      activeBox,
      origWidth,
      origHeight,
      cCtx,
    );

    return { landmarks, activeBox, detectedThisFrame, usedDetector: true };
  } finally {
    // 転送された ImageBitmap は毎フレーム即座に解放して GPU/RAM 圧迫を防ぐ
    bitmap.close();
  }
}

/** 同一 Worker 内でのセッション並列実行を防ぐ直列キュー。 */
let workerQueue: Promise<void> = Promise.resolve();

self.onmessage = (event: MessageEvent<PoseWorkerRequest>) => {
  const req = event.data;
  workerQueue = workerQueue.then(async () => {
    try {
      if (req.type === 'init') {
        await Promise.all([
          getOrCreateSession(req.detectorUrl),
          getOrCreateSession(req.poseUrl),
        ]);
        const msg: PoseWorkerResponse = { type: 'init-ok', id: req.id };
        self.postMessage(msg);
      } else {
        modelRunMsThisFrame = 0;
        const out = await inferFrameInWorker(req);
        const msg: PoseWorkerResponse = {
          type: 'infer-ok',
          id: req.id,
          landmarks: out.landmarks,
          activeBox: out.activeBox,
          detectedThisFrame: out.detectedThisFrame,
          usedDetector: out.usedDetector,
          modelRunMs: modelRunMsThisFrame,
        };
        self.postMessage(msg);
      }
    } catch (err) {
      if (req.type === 'infer') {
        try {
          req.bitmap.close();
        } catch {
          // 既に close 済みの場合は無視
        }
      }
      const msg: PoseWorkerResponse = {
        type: 'error',
        id: req.id,
        message: err instanceof Error ? err.message : 'Worker 推論中にエラーが発生しました。',
      };
      self.postMessage(msg);
    }
  });
};
