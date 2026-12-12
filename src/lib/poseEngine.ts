/**
 * DEIMv2-N (COCO) + RTMPose-M Body7 / ViTPose-Base によるブラウザ内 2段階（Top-Down）骨格解析エンジン。
 *
 * 推論本体を専用 Web Worker（`poseWorker.ts`）へ完全オフロードすることで、
 * 動画変更後の再解析や長尺クリップ解析中でもブラウザのメイン UI スレッドが一切ブロックされないようにする。
 *
 * パイプライン構成（実スキー動画ベンチマークに基づき選定）:
 *   1. 第1段（DEIMv2-N COCO 640×640）:
 *      前フレーム枠（または初期タップ位置）の周辺を元解像度から追尾 ROI トリミングして検出し、
 *      未検出時のみ全画面探索へ自動フォールバックする。
 *   2. 第2段（元動画ネイティブ解像度から 192×256 クロップ）:
 *      - `lite`（高速・推奨）: RTMPose-M Body7-Halpe26 (FP32)。かかと・つま先を含む 26 関節を出力。
 *      - `full`（高精度）: ViTPose-Base (UINT8)。深い内傾や黒ウェアでも左右脚と体幹を安定推定。
 *   3. メモリ・デコーダ対策:
 *      画面上の既存 `<video>` をそのまま再利用し、各フレームは `ImageBitmap` でゼロコピー転送後即解放する。
 */

import * as ort from 'onnxruntime-web/wasm';
import type { AnalysisSettings, AnalyzedRun, FrameMetrics, LandmarkPoint } from '../types';
import { getDevicePerformanceProfile } from './device';
import { fetchModelBytesWithCache, resolveModelUrl } from './modelLoader';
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
  estimateTrackingBoxFromLandmarks,
  parseDeimv2CocoPersonBoxesInRoi,
  rgbaToDeimv2CocoRgbTensor,
  rgbaToRtmposeRgbTensor,
  selectTargetSkierBox,
  type DetectedBox,
  type PixelRect,
} from './topDownPose';
import type { PoseModelKind, PoseWorkerRequest, PoseWorkerResponse } from './poseWorker';

/** ONNX Runtime Web の WASM ランタイム配信元（package.json の onnxruntime-web バージョンと一致させる）。 */
const ORT_WASM_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';

/** 第1段 人物検出モデル（DEIMv2-N COCO 640×640）のファイル名。 */
const DEIMV2_MODEL_FILE = 'deimv2-n-coco-640.onnx';

/** 第2段 骨格推定モデルの種別とメタデータ。 */
interface PoseModelSpec {
  fileName: string;
  kind: PoseModelKind;
  label: string;
}

/** モード別の第2段骨格推定モデル定義。 */
const POSE_MODEL_SPECS: Record<'lite' | 'full', PoseModelSpec> = {
  lite: {
    fileName: 'rtmpose-m-halpe26-256x192.onnx',
    kind: 'rtmpose-simcc',
    label: '高速モデル',
  },
  full: {
    fileName: 'vitpose-base-u8-256x192.onnx',
    kind: 'vitpose',
    label: '高精度モデル',
  },
};

/** 雪煙やモーションブラーで一時的に人物検出が途切れた際、直前枠を維持して骨格推定を粘る最大フレーム数。 */
const MAX_MISSED_DETECTION_HOLD = 3;

/** 解析進捗の通知ペイロード。 */
export interface AnalysisProgress {
  /** 現在のフェーズ。 */
  phase: 'loading-model' | 'analyzing' | 'finalizing';
  /** 0〜100 の進捗率。 */
  percent: number;
  /** ユーザー向け状況テキスト。 */
  message: string;
}

/** 1フレームの Top-Down 推論結果。 */
interface FrameInferenceOutput {
  landmarks: LandmarkPoint[] | null;
  activeBox: DetectedBox | null;
  detectedThisFrame: boolean;
  usedDetector: boolean;
  /** ONNX モデルの計算時間（ミリ秒）。Worker 経路のみ計測する。 */
  modelRunMs?: number;
}

/** Worker + OffscreenCanvas + createImageBitmap による完全非ブロッキング推論が利用可能か判定する。 */
function supportsWorkerInference(): boolean {
  return (
    typeof Worker !== 'undefined' &&
    typeof OffscreenCanvas !== 'undefined' &&
    typeof createImageBitmap === 'function'
  );
}

/**
 * 推論専用 Web Worker へのリクエスト／タイムアウト／異常時リセットを管理するクライアント。
 */
class PoseWorkerClient {
  private worker: Worker | null = null;
  private nextId = 1;
  private pending = new Map<
    number,
    {
      resolve: (res: PoseWorkerResponse) => void;
      reject: (err: Error) => void;
    }
  >();

  private ensureWorker(): Worker {
    if (this.worker) return this.worker;
    const worker = new Worker(new URL('./poseWorker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (ev: MessageEvent<PoseWorkerResponse>) => {
      const msg = ev.data;
      const entry = this.pending.get(msg.id);
      if (!entry) return;
      this.pending.delete(msg.id);
      if (msg.type === 'error') {
        entry.reject(new Error(msg.message));
      } else {
        entry.resolve(msg);
      }
    };
    worker.onerror = (ev) => {
      const err = new Error(ev.message || 'AI 解析 Worker で予期しないエラーが発生しました。');
      this.resetWithError(err);
    };
    this.worker = worker;
    return worker;
  }

  /** Worker が応答不能・クラッシュした際に破棄して次回リクエストで再生成できるようにする。 */
  private resetWithError(err: Error): void {
    if (this.worker) {
      try {
        this.worker.terminate();
      } catch {
        // 終了エラーは無視
      }
      this.worker = null;
    }
    for (const entry of this.pending.values()) {
      entry.reject(err);
    }
    this.pending.clear();
  }

  private send(
    req: PoseWorkerRequest,
    transfer: Transferable[],
    timeoutMs: number,
    signal?: AbortSignal,
  ): Promise<PoseWorkerResponse> {
    if (signal?.aborted) {
      for (const item of transfer) {
        if ('close' in item && typeof (item as ImageBitmap).close === 'function') {
          (item as ImageBitmap).close();
        }
      }
      return Promise.reject(new DOMException('解析がキャンセルされました。', 'AbortError'));
    }

    const worker = this.ensureWorker();
    return new Promise<PoseWorkerResponse>((resolve, reject) => {
      let settled = false;
      const cleanup = () => {
        window.clearTimeout(timerId);
        signal?.removeEventListener('abort', onAbort);
      };
      const finishResolve = (res: PoseWorkerResponse) => {
        if (settled) return;
        settled = true;
        cleanup();
        resolve(res);
      };
      const finishReject = (err: Error) => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(err);
      };

      const onAbort = () => {
        this.pending.delete(req.id);
        finishReject(new DOMException('解析がキャンセルされました。', 'AbortError'));
      };

      const timerId = window.setTimeout(() => {
        this.pending.delete(req.id);
        // 単一リクエストが長時間応答しない場合のみ Worker を再起動して固着を防ぐ
        this.resetWithError(new Error('AI モデルの推論がタイムアウトしました。'));
        finishReject(new Error('AI モデルの推論がタイムアウトしました。'));
      }, timeoutMs);

      this.pending.set(req.id, { resolve: finishResolve, reject: finishReject });
      signal?.addEventListener('abort', onAbort, { once: true });

      try {
        worker.postMessage(req, transfer);
      } catch (err) {
        this.pending.delete(req.id);
        finishReject(err instanceof Error ? err : new Error('Worker へのフレーム転送に失敗しました。'));
      }
    });
  }

  async init(
    detectorUrl: string,
    poseUrl: string,
    poseKind: PoseModelKind,
    signal?: AbortSignal,
  ): Promise<void> {
    const id = this.nextId++;
    // 初回のモバイル回線で R2 から 70〜100 MB のモデルを取得するケースを見込み 180 秒の余裕を持たせる
    await this.send({ type: 'init', id, detectorUrl, poseUrl, poseKind }, [], 180_000, signal);
  }

  async inferFrame(params: {
    detectorUrl: string;
    poseUrl: string;
    poseKind: PoseModelKind;
    bitmap: ImageBitmap;
    origWidth: number;
    origHeight: number;
    prevBox: DetectedBox | null;
    missedCount: number;
    targetHintNorm: { x: number; y: number } | null;
    skipDetector?: boolean;
    signal?: AbortSignal;
  }): Promise<FrameInferenceOutput> {
    const id = this.nextId++;
    const res = await this.send(
      {
        type: 'infer',
        id,
        detectorUrl: params.detectorUrl,
        poseUrl: params.poseUrl,
        poseKind: params.poseKind,
        bitmap: params.bitmap,
        origWidth: params.origWidth,
        origHeight: params.origHeight,
        prevBox: params.prevBox,
        missedCount: params.missedCount,
        targetHintNorm: params.targetHintNorm,
        skipDetector: params.skipDetector,
      },
      [params.bitmap],
      30_000,
      params.signal,
    );
    if (res.type !== 'infer-ok') {
      throw new Error('Worker から予期しない応答を受け取りました。');
    }
    return {
      landmarks: res.landmarks,
      activeBox: res.activeBox,
      detectedThisFrame: res.detectedThisFrame,
      usedDetector: res.usedDetector,
      modelRunMs: res.modelRunMs,
    };
  }
}

const workerClient = new PoseWorkerClient();

/* --- OffscreenCanvas 非対応ブラウザ向けメインスレッド WASM フォールバック --- */

const fallbackSessionCache = new Map<string, Promise<ort.InferenceSession>>();
let fallbackOrtConfigured = false;
let fallbackOrtTail: Promise<void> = Promise.resolve();

async function withFallbackOrtLock<T>(fn: () => Promise<T>): Promise<T> {
  const prev = fallbackOrtTail;
  let release!: () => void;
  fallbackOrtTail = new Promise<void>((resolve) => {
    release = resolve;
  });
  await prev;
  try {
    return await fn();
  } finally {
    release();
  }
}

function getFallbackSession(modelUrl: string): Promise<ort.InferenceSession> {
  const cached = fallbackSessionCache.get(modelUrl);
  if (cached) return cached;
  if (!fallbackOrtConfigured) {
    ort.env.wasm.wasmPaths = ORT_WASM_CDN;
    ort.env.wasm.numThreads = 1;
    fallbackOrtConfigured = true;
  }
  const p = (async () => {
    const buffer = await fetchModelBytesWithCache(modelUrl);
    return ort.InferenceSession.create(buffer, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
  })();
  fallbackSessionCache.set(modelUrl, p);
  p.catch(() => fallbackSessionCache.delete(modelUrl));
  return p;
}

async function runFallbackDetectorOnRegion(params: {
  detector: ort.InferenceSession;
  source: HTMLVideoElement;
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
    const results = await withFallbackOrtLock(() =>
      detector.run({ [imgInputName]: imgTensor, [sizeInputName]: sizeTensor }),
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

async function inferFrameFallback(params: {
  detector: ort.InferenceSession;
  pose: ort.InferenceSession;
  poseKind: PoseModelKind;
  source: HTMLVideoElement;
  origWidth: number;
  origHeight: number;
  detCanvas: HTMLCanvasElement;
  detCtx: CanvasRenderingContext2D;
  cropCtx: CanvasRenderingContext2D;
  prevBox: DetectedBox | null;
  missedCount: number;
  targetHintNorm: { x: number; y: number } | null;
  detBuffer?: Float32Array;
  poseBuffer?: Float32Array;
}): Promise<FrameInferenceOutput & { detBuffer: Float32Array; poseBuffer: Float32Array }> {
  const {
    detector,
    pose,
    poseKind,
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

  let detBuffer = params.detBuffer;
  let targetBox: DetectedBox | null = null;
  if (focusedRoi) {
    const roiRun = await runFallbackDetectorOnRegion({
      detector,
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
    const fullRun = await runFallbackDetectorOnRegion({
      detector,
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
      usedDetector: true,
      detBuffer: detBuffer ?? new Float32Array(0),
      poseBuffer,
    };
  }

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

  const poseInputName = pose.inputNames[0] ?? 'input';
  const poseTensor = new ort.Tensor('float32', poseBuffer, [
    1,
    3,
    RTMPOSE_INPUT_HEIGHT,
    RTMPOSE_INPUT_WIDTH,
  ]);

  let landmarks: LandmarkPoint[] | null = null;
  try {
    const poseResults = await withFallbackOrtLock(() => pose.run({ [poseInputName]: poseTensor }));
    if (poseKind === 'vitpose') {
      const hmName = pose.outputNames[0] ?? 'heatmaps';
      const hmTensor = poseResults[hmName];
      try {
        landmarks = decodeVitPoseHeatmapsToLandmarks33(
          hmTensor.data as Float32Array,
          cropSpec,
          origWidth,
          origHeight,
          Number(hmTensor.dims[1] ?? 17),
          Number(hmTensor.dims[3] ?? 48),
          Number(hmTensor.dims[2] ?? 64),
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
        landmarks = decodeRtmposeSimccToLandmarks33(
          sxTensor.data as Float32Array,
          syTensor.data as Float32Array,
          Number(sxTensor.dims[1] ?? 26),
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
    usedDetector: true,
    detBuffer: detBuffer ?? new Float32Array(0),
    poseBuffer,
  };
}

/** HTMLVideoElement.requestVideoFrameCallback の標準型（未定義環境でも型安全に扱う）。 */
type VideoFrameCallbackVideo = HTMLVideoElement & {
  requestVideoFrameCallback?: (
    callback: (now: DOMHighResTimeStamp, metadata: { mediaTime: number }) => void,
  ) => number;
  cancelVideoFrameCallback?: (handle: number) => void;
};

/**
 * `<video>` 要素を指定時刻へシークし、デコード済みフレームが描画可能な状態まで待った上で、
 * 実際に提示されたフレームの正確なタイムスタンプ（`mediaTime` 優先、未対応時は `currentTime`）を返す。
 *
 * iOS Safari 等では `seeked` より前に旧フレームの `requestVideoFrameCallback` が発火する場合があるため、
 * `seeked` 完了を必須条件としつつ、目標時刻近傍で届いた `metadata.mediaTime` のみ採用する。
 */
export async function seekVideoTo(
  video: HTMLVideoElement,
  timeSec: number,
  signal?: AbortSignal,
): Promise<number> {
  if (signal?.aborted) {
    throw new DOMException('解析がキャンセルされました。', 'AbortError');
  }

  const maxTime =
    Number.isFinite(video.duration) && video.duration > 0 ? Math.max(0, video.duration - 0.02) : timeSec;
  const clamped = Math.max(0, Math.min(timeSec, maxTime));
  if (Math.abs(video.currentTime - clamped) < 0.004 && video.readyState >= 2 && !video.seeking) {
    await new Promise<void>((r) => requestAnimationFrame(() => r()));
    return Number.isFinite(video.currentTime) ? video.currentTime : clamped;
  }

  const rvfcVideo = video as VideoFrameCallbackVideo;

  return new Promise<number>((resolve, reject) => {
    let settled = false;
    let seekedDone = false;
    let matchedMediaTime: number | undefined;
    let rvfcHandle: number | null = null;
    let fallbackRaf1 = 0;
    let fallbackRaf2 = 0;

    const cleanup = () => {
      window.clearTimeout(timeoutId);
      if (rvfcHandle !== null && rvfcVideo.cancelVideoFrameCallback) {
        try {
          rvfcVideo.cancelVideoFrameCallback(rvfcHandle);
        } catch {
          // 既に発火済みなら無視
        }
        rvfcHandle = null;
      }
      if (fallbackRaf1) window.cancelAnimationFrame(fallbackRaf1);
      if (fallbackRaf2) window.cancelAnimationFrame(fallbackRaf2);
      video.removeEventListener('seeked', onSeeked);
      video.removeEventListener('error', onError);
      signal?.removeEventListener('abort', onAbort);
    };

    const finish = (presentedTime?: number, err?: unknown) => {
      if (settled) return;
      settled = true;
      cleanup();
      if (err) {
        reject(err);
      } else {
        const safeTime =
          presentedTime !== undefined && Number.isFinite(presentedTime)
            ? presentedTime
            : Number.isFinite(video.currentTime)
              ? video.currentTime
              : clamped;
        resolve(safeTime);
      }
    };

    const timeoutId = window.setTimeout(() => {
      finish(matchedMediaTime ?? video.currentTime);
    }, 5000);

    const scheduleRvfc = () => {
      if (typeof rvfcVideo.requestVideoFrameCallback !== 'function' || settled) return;
      rvfcHandle = rvfcVideo.requestVideoFrameCallback((_now, metadata) => {
        rvfcHandle = null;
        if (settled) return;
        // 目標時刻近傍のフレームが届いた場合のみ PTS を記録（旧フレームの誤採用を防ぐ）
        if (Math.abs(metadata.mediaTime - clamped) <= 0.15) {
          matchedMediaTime = metadata.mediaTime;
          if (seekedDone && !video.seeking) {
            finish(matchedMediaTime);
            return;
          }
        }
        if (!settled) {
          scheduleRvfc();
        }
      });
    };

    scheduleRvfc();

    const onSeeked = () => {
      seekedDone = true;
      if (matchedMediaTime !== undefined) {
        finish(matchedMediaTime);
        return;
      }
      // 2フレーム待って GPU 側のフレーム差し替えと rVFC 通知を待つ
      fallbackRaf1 = window.requestAnimationFrame(() => {
        fallbackRaf2 = window.requestAnimationFrame(() => {
          finish(matchedMediaTime ?? video.currentTime);
        });
      });
    };
    const onError = () => {
      finish(undefined, new Error('動画フレームのシークに失敗しました。'));
    };
    const onAbort = () => {
      finish(undefined, new DOMException('解析がキャンセルされました。', 'AbortError'));
    };

    video.addEventListener('seeked', onSeeked, { once: true });
    video.addEventListener('error', onError, { once: true });
    signal?.addEventListener('abort', onAbort, { once: true });
    video.currentTime = clamped;
  });
}

/** 既存 `<video>` 要素のデコード準備（readyState >= 2）が完了するまで短時間待機する。 */
async function waitVideoReady(
  video: HTMLVideoElement,
  timeoutMs: number,
  signal?: AbortSignal,
): Promise<boolean> {
  if (video.readyState >= 2 && video.videoWidth > 0) return true;
  if (signal?.aborted) {
    throw new DOMException('解析がキャンセルされました。', 'AbortError');
  }
  return new Promise<boolean>((resolve, reject) => {
    let settled = false;
    const finish = (ok: boolean, err?: unknown) => {
      if (settled) return;
      settled = true;
      cleanup();
      if (err) reject(err);
      else resolve(ok);
    };
    const timer = window.setTimeout(
      () => finish(video.readyState >= 2 && video.videoWidth > 0),
      timeoutMs,
    );
    const onReady = () => {
      if (video.readyState >= 2 && video.videoWidth > 0) finish(true);
    };
    const onAbort = () => finish(false, new DOMException('解析がキャンセルされました。', 'AbortError'));
    const cleanup = () => {
      window.clearTimeout(timer);
      video.removeEventListener('loadeddata', onReady);
      video.removeEventListener('canplay', onReady);
      signal?.removeEventListener('abort', onAbort);
    };
    video.addEventListener('loadeddata', onReady);
    video.addEventListener('canplay', onReady);
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

/**
 * 解析専用の非表示 `<video>` 要素を DOM へ一時接続してデコード可能になるまで待つ（フォールバック用）。
 */
export async function loadAnalysisVideoElement(
  videoUrl: string,
  signal?: AbortSignal,
): Promise<{ video: HTMLVideoElement; dispose: () => void }> {
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';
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
        if (err) reject(err);
        else resolve();
      };

      const timeoutId = window.setTimeout(() => {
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
        if (video.readyState >= 2 && video.videoWidth > 0) finish();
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
 * @param existingVideo すでに画面上にマウント済みの `<video>` 要素（URL 一致時は複製せず再利用し、
 *   同一 Blob URL に対する多重デコーダ競合を防ぐ）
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
  const detectorUrl = resolveModelUrl(DEIMV2_MODEL_FILE);
  const poseUrl = resolveModelUrl(spec.fileName);
  const useWorker = supportsWorkerInference();
  const analysisStartMs = performance.now();
  // 画面ロックやアプリ切り替えでページが隠れていた時間を測る（iPhone はその間の処理を大きく遅くするため）
  let hiddenMs = 0;
  let hiddenSinceMs: number | null = document.visibilityState === 'hidden' ? analysisStartMs : null;
  const onVisibilityChange = () => {
    if (document.visibilityState === 'hidden') {
      hiddenSinceMs ??= performance.now();
    } else if (hiddenSinceMs !== null) {
      hiddenMs += performance.now() - hiddenSinceMs;
      hiddenSinceMs = null;
    }
  };
  document.addEventListener('visibilitychange', onVisibilityChange);
  try {

    onProgress({
      phase: 'loading-model',
      percent: 5,
      message: `AIモデル（${spec.label}）を読み込み中…`,
    });

    let fallbackSessions: { detector: ort.InferenceSession; pose: ort.InferenceSession } | null = null;
    if (useWorker) {
      await workerClient.init(detectorUrl, poseUrl, spec.kind, signal);
    } else {
      const [detector, pose] = await Promise.all([
        getFallbackSession(detectorUrl),
        getFallbackSession(poseUrl),
      ]);
      fallbackSessions = { detector, pose };
    }

    if (signal?.aborted) {
      throw new DOMException('解析がキャンセルされました。', 'AbortError');
    }
    const modelLoadSec = (performance.now() - analysisStartMs) / 1000;

    onProgress({
      phase: 'loading-model',
      percent: 8,
      message: '動画フレームをデコード準備中…',
    });

    // 既存 <video> が同一 URL であればデコード完了を待って再利用し、多重デコーダ生成を避ける
    const existingSrc = existingVideo?.getAttribute('src') ?? '';
    const existingMatchesUrl = Boolean(
      existingVideo &&
        (existingVideo.currentSrc.startsWith(videoUrl) || existingSrc.startsWith(videoUrl)),
    );
    const canReuseExisting =
      existingMatchesUrl && existingVideo ? await waitVideoReady(existingVideo, 6000, signal) : false;

    let video: HTMLVideoElement;
    let disposeVideo: () => void;

    if (canReuseExisting && existingVideo) {
      existingVideo.pause();
      video = existingVideo;
      disposeVideo = () => {
        video.pause();
      };
    } else {
      const loaded = await loadAnalysisVideoElement(videoUrl, signal);
      video = loaded.video;
      disposeVideo = loaded.dispose;
    }

    try {
      const profile = getDevicePerformanceProfile();
      const origWidth = video.videoWidth || 640;
      const origHeight = video.videoHeight || 360;
      // 4K 動画等のスマホメモリ圧迫を防ぎつつ、iOS Safari の createImageBitmap(video, resize) 未対応や
      // 縦動画回転メタデータ無視を回避するため、メインスレッドの軽量作業 Canvas 経由で確実に縮小・回転反映する
      const inferScale = Math.min(1, profile.maxInferenceLongEdge / Math.max(origWidth, origHeight));
      const inferWidth = Math.max(16, Math.round(origWidth * inferScale));
      const inferHeight = Math.max(16, Math.round(origHeight * inferScale));

      let captureCanvas: HTMLCanvasElement | null = null;
      let captureCtx: CanvasRenderingContext2D | null = null;
      if (useWorker) {
        captureCanvas = document.createElement('canvas');
        captureCanvas.width = inferWidth;
        captureCanvas.height = inferHeight;
        captureCtx = captureCanvas.getContext('2d');
        if (!captureCtx) {
          throw new Error('フレーム転送用 Canvas コンテキストを初期化できませんでした。');
        }
      }

      // フォールバック経路のみメインスレッド作業用 Canvas を確保する
      let detCanvas: HTMLCanvasElement | null = null;
      let detCtx: CanvasRenderingContext2D | null = null;
      let cropCtx: CanvasRenderingContext2D | null = null;
      if (!useWorker) {
        detCanvas = document.createElement('canvas');
        detCanvas.width = DEIMV2_COCO_INPUT_SIZE;
        detCanvas.height = DEIMV2_COCO_INPUT_SIZE;
        detCtx = detCanvas.getContext('2d', { willReadFrequently: true });

        const cropCanvas = document.createElement('canvas');
        cropCanvas.width = RTMPOSE_INPUT_WIDTH;
        cropCanvas.height = RTMPOSE_INPUT_HEIGHT;
        cropCtx = cropCanvas.getContext('2d', { willReadFrequently: true });

        if (!detCtx || !cropCtx) {
          throw new Error('解析用 Canvas 2D コンテキストを初期化できませんでした。');
        }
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
      let prevCenter: { x: number; y: number } | null = null;
      let velocityPx = { vx: 0, vy: 0 };
      let prevLandmarks: LandmarkPoint[] | null = null;
      let framesSinceDetector = 0;
      let missedCount = 0;
      let detBuffer: Float32Array | undefined;
      let poseBuffer: Float32Array | undefined;
      const loopStartMs = performance.now();
      /** 端末ごとの遅さの内訳を調べるための累計時間（ミリ秒）。コマの読み出し待ちと AI 推論待ち。 */
      let frameReadMs = 0;
      let inferMs = 0;
      let modelRunMs = 0;

      /**
       * 指定時刻へシークし、推論用に縮小したコマを ImageBitmap として取り出す（Worker 経路専用）。
       * seeked + rVFC で実デコードフレームの正確な PTS を記録し、GOP 境界ズレ・旧フレーム誤取得を防ぐ。
       * Canvas へ1度描画してから createImageBitmap することで、iOS Safari でも回転・リサイズ・実解像度が一致する。
       */
      const captureFrame = async (timeSec: number): Promise<{ actualTimeSec: number; bitmap: ImageBitmap }> => {
        const actualTimeSec = await seekVideoTo(video, timeSec, signal);
        captureCtx!.drawImage(video, 0, 0, inferWidth, inferHeight);
        const bitmap = await createImageBitmap(captureCanvas!);
        return { actualTimeSec, bitmap };
      };

      /**
       * 先読み中の次コマ。Worker が推論している間にメインスレッドで次のコマをシーク・取り出しておき、
       * 「シーク → 推論 → シーク → 推論」の直列待ちを重ねて短縮する。
       * iPhone の HEVC 動画はシーク1回ごとにキーフレームからのデコードが要り、推論と同程度の時間がかかるため効果が大きい。
       */
      let prefetched: Promise<{ actualTimeSec: number; bitmap: ImageBitmap }> | null = null;

      try {
        for (let i = 0; i < timestamps.length; i += 1) {
          if (signal?.aborted) {
            throw new DOMException('解析がキャンセルされました。', 'AbortError');
          }

          const t = timestamps[i];
          let actualTimeSec: number;
          let capturedBitmap: ImageBitmap | null = null;
          const readStartMs = performance.now();
          if (useWorker) {
            const captured = await (prefetched ?? captureFrame(t));
            prefetched = null;
            actualTimeSec = captured.actualTimeSec;
            capturedBitmap = captured.bitmap;
          } else {
            actualTimeSec = await seekVideoTo(video, t, signal);
          }
          frameReadMs += performance.now() - readStartMs;

          // サムネイルは <video> がこのコマにある間に作る（次コマの先読みでシーク位置が変わる前）
          if (i === thumbIndex || (i === 0 && !thumbnailDataUrl)) {
            thumbnailDataUrl = createThumbnailDataUrl(video, origWidth, origHeight, 320);
          }
          if (useWorker && i + 1 < timestamps.length) {
            prefetched = captureFrame(timestamps[i + 1]);
            // 推論側の失敗で await されないまま終わっても未処理の reject として報告させない
            prefetched.catch(() => undefined);
          }

          // 直前骨格の信頼度が高い間は DEIMv2-N をスキップし、骨格から予測したクロップ枠で直接第2段を回す
          let trackedBox: DetectedBox | null = null;
          let skipDetector = false;
          if (
            useWorker &&
            prevBox &&
            prevLandmarks &&
            framesSinceDetector < profile.detectorRefreshInterval - 1
          ) {
            trackedBox = estimateTrackingBoxFromLandmarks(
              prevLandmarks,
              inferWidth,
              inferHeight,
              prevBox,
              velocityPx,
            );
            if (trackedBox) {
              skipDetector = true;
            }
          }

          let stepOut: FrameInferenceOutput;
          let usedWidth = inferWidth;
          let usedHeight = inferHeight;
          const inferStartMs = performance.now();
          if (useWorker && capturedBitmap) {
            const bitmap = capturedBitmap;
            usedWidth = bitmap.width || inferWidth;
            usedHeight = bitmap.height || inferHeight;
            const sizeMatches = usedWidth === inferWidth && usedHeight === inferHeight;
            stepOut = await workerClient.inferFrame({
              detectorUrl,
              poseUrl,
              poseKind: spec.kind,
              bitmap,
              origWidth: usedWidth,
              origHeight: usedHeight,
              prevBox: skipDetector && trackedBox && sizeMatches ? trackedBox : sizeMatches ? prevBox : null,
              missedCount,
              targetHintNorm: settings.initialTargetPoint ?? null,
              skipDetector: skipDetector && sizeMatches,
              signal,
            });
          } else {
            usedWidth = origWidth;
            usedHeight = origHeight;
            const fb = await inferFrameFallback({
              detector: fallbackSessions!.detector,
              pose: fallbackSessions!.pose,
              poseKind: spec.kind,
              source: video,
              origWidth,
              origHeight,
              detCanvas: detCanvas!,
              detCtx: detCtx!,
              cropCtx: cropCtx!,
              prevBox,
              missedCount,
              targetHintNorm: settings.initialTargetPoint ?? null,
              detBuffer,
              poseBuffer,
            });
            detBuffer = fb.detBuffer;
            poseBuffer = fb.poseBuffer;
            stepOut = fb;
          }
          inferMs += performance.now() - inferStartMs;
          modelRunMs += stepOut.modelRunMs ?? 0;

          if (stepOut.detectedThisFrame && stepOut.activeBox) {
            const nextCenter = {
              x: (stepOut.activeBox.x1 + stepOut.activeBox.x2) * 0.5,
              y: (stepOut.activeBox.y1 + stepOut.activeBox.y2) * 0.5,
            };
            if (prevCenter) {
              velocityPx = {
                vx: nextCenter.x - prevCenter.x,
                vy: nextCenter.y - prevCenter.y,
              };
            }
            prevCenter = nextCenter;
            prevBox = stepOut.activeBox;
            prevLandmarks = stepOut.landmarks;
            missedCount = 0;
            framesSinceDetector = stepOut.usedDetector ? 0 : framesSinceDetector + 1;
          } else if (stepOut.activeBox) {
            missedCount += 1;
            prevLandmarks = null;
            framesSinceDetector = profile.detectorRefreshInterval;
          } else {
            prevBox = null;
            prevCenter = null;
            velocityPx = { vx: 0, vy: 0 };
            prevLandmarks = null;
            missedCount = 0;
            framesSinceDetector = profile.detectorRefreshInterval;
          }

          const frameMetric = computeFrameMetrics(
            stepOut.landmarks,
            actualTimeSec,
            settings.cameraView ?? 'front',
          );
          if (stepOut.activeBox) {
            frameMetric.bbox = {
              x: Math.round((stepOut.activeBox.x1 / usedWidth) * 10000) / 10000,
              y: Math.round((stepOut.activeBox.y1 / usedHeight) * 10000) / 10000,
              width:
                Math.round(((stepOut.activeBox.x2 - stepOut.activeBox.x1) / usedWidth) * 10000) / 10000,
              height:
                Math.round(((stepOut.activeBox.y2 - stepOut.activeBox.y1) / usedHeight) * 10000) / 10000,
            };
          }
          frames.push(frameMetric);

          const done = i + 1;
          const pct = 10 + Math.round((done / timestamps.length) * 85);
          let etaLabel = '';
          if (done >= 3 && done < timestamps.length) {
            const avgMs = (performance.now() - loopStartMs) / done;
            const remSec = Math.max(1, Math.round(((timestamps.length - done) * avgMs) / 1000));
            etaLabel = `・残り約${remSec}秒`;
          }
          onProgress({
            phase: 'analyzing',
            percent: pct,
            message: `${spec.label} 解析中 (${done} / ${timestamps.length}${etaLabel})`,
          });

          if (!useWorker) {
            // フォールバック時のみ UI スレッドへ明示的に制御を返す
            await new Promise<void>((r) => window.setTimeout(r, 16));
          }
        }
      } finally {
        // 中止・失敗で使われなかった先読みコマの ImageBitmap を解放する
        const leftover: Promise<{ actualTimeSec: number; bitmap: ImageBitmap }> | null = prefetched;
        if (leftover) {
          leftover.then((f) => f.bitmap.close()).catch(() => undefined);
        }
      }
      const frameCount = Math.max(1, timestamps.length);

      // 稀にシーク着地時刻が前後した場合でも補間・ターン検出が壊れないよう昇順に整える
      frames.sort((a, b) => a.timeSec - b.timeSec);

      onProgress({
        phase: 'finalizing',
        percent: 98,
        message: 'ターン自動検出を集計中…',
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
        perf: {
          totalSec: (performance.now() - analysisStartMs) / 1000,
          modelLoadSec,
          frameCount: timestamps.length,
          avgFrameReadMs: frameReadMs / frameCount,
          avgInferMs: inferMs / frameCount,
          avgModelRunMs: useWorker ? modelRunMs / frameCount : undefined,
          hiddenSec: (hiddenMs + (hiddenSinceMs !== null ? performance.now() - hiddenSinceMs : 0)) / 1000,
        },
      };
    } finally {
      disposeVideo();
    }
  } finally {
    document.removeEventListener('visibilitychange', onVisibilityChange);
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
