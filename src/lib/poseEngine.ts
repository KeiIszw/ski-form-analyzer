/**
 * MediaPipe Pose Landmarker を用いたブラウザ内動画解析エンジン。
 *
 * 動画をサーバーへ送信せず、クライアントのオフスクリーン Canvas と
 * MediaPipe Tasks Vision（WebGL/WASM）だけで骨格推定・サムネイル生成を行う。
 *
 * モバイルブラウザ（特に iOS Safari）のメモリ上限対策として:
 *   - 解析時の長辺を maxDimension（既定 640px）へ縮小する
 *   - 作業用 Canvas を1枚使い回す
 *   - サンプルフレーム抽出を逐次実行し、不要なビットマップを溜め込まない
 */

import { FilesetResolver, PoseLandmarker } from '@mediapipe/tasks-vision';
import type { AnalysisSettings, AnalyzedRun, FrameMetrics, LandmarkPoint } from '../types';
import {
  computeFrameMetrics,
  detectTurns,
  generateCoachingFeedback,
  summarizeRun,
} from './skiMetrics';

/** MediaPipe WASM ランタイムの既定配信元（@mediapipe/tasks-vision のバージョンと一致させる）。 */
const MEDIAPIPE_WASM_CDN =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm';

/** Google 公式ストレージの Pose Landmarker モデル URL。 */
const POSE_MODEL_URLS: Record<'lite' | 'full', string> = {
  lite: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
  full: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task',
};

/** ロード済みモデルのキャッシュ（再解析時のダウンロード・初期化コストを省く）。 */
const landmarkerCache = new Map<string, Promise<PoseLandmarker>>();

/** 解析進捗の通知ペイロード。 */
export interface AnalysisProgress {
  /** 現在のフェーズ。 */
  phase: 'loading-model' | 'analyzing' | 'finalizing';
  /** 0〜100 の進捗率。 */
  percent: number;
  /** ユーザー向け状況テキスト。 */
  message: string;
}

/**
 * 指定条件の PoseLandmarker インスタンスを取得（初回のみロード＆キャッシュ）する。
 *
 * @param variant モデル精度（lite: 高速・省メモリ / full: 高精度）
 * @param withSegmentation Motion Photo 用の人物セグメンテーションマスクを出力するか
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
      // まず GPU デリゲートを試し、非対応環境（一部モバイル・ヘッドレス等）では CPU へフォールバックする
      return await PoseLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: POSE_MODEL_URLS[variant],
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
          modelAssetPath: POSE_MODEL_URLS[variant],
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
    // ロード失敗時はキャッシュから消して次回リトライ可能にする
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
 * ローカル動画ファイルに対して区間指定の骨格解析を実行し、AnalyzedRun を返す。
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
  onProgress({
    phase: 'loading-model',
    percent: 5,
    message: `AI骨格モデル（${settings.modelVariant === 'lite' ? '軽量版' : '高精度版'}）を準備中…`,
  });

  const landmarker = await getPoseLandmarker(settings.modelVariant, false);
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
    video.onerror = () => reject(new Error('動画の読み込みに失敗しました。対応形式（MP4/MOV）か確認してください。'));
  });

  const origWidth = video.videoWidth || 640;
  const origHeight = video.videoHeight || 360;
  const scale = Math.min(1, settings.maxDimension / Math.max(origWidth, origHeight));
  const workWidth = Math.max(64, Math.round(origWidth * scale));
  const workHeight = Math.max(64, Math.round(origHeight * scale));

  const workCanvas = document.createElement('canvas');
  workCanvas.width = workWidth;
  workCanvas.height = workHeight;
  const ctx = workCanvas.getContext('2d', { willReadFrequently: false });
  if (!ctx) {
    throw new Error('Canvas 2D コンテキストを初期化できませんでした。');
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

  for (let i = 0; i < timestamps.length; i += 1) {
    if (signal?.aborted) {
      throw new DOMException('解析がキャンセルされました。', 'AbortError');
    }

    const t = timestamps[i];
    await seekVideoTo(video, t);
    ctx.drawImage(video, 0, 0, workWidth, workHeight);

    if (i === thumbIndex || (i === 0 && !thumbnailDataUrl)) {
      thumbnailDataUrl = createThumbnailDataUrl(workCanvas, 320);
    }

    const result = landmarker.detect(workCanvas);
    const firstPose: LandmarkPoint[] | null =
      result.landmarks && result.landmarks.length > 0 ? result.landmarks[0] : null;
    frames.push(computeFrameMetrics(firstPose, t));

    const pct = 10 + Math.round(((i + 1) / timestamps.length) * 85);
    onProgress({
      phase: 'analyzing',
      percent: pct,
      message: `フレーム解析中 (${i + 1} / ${timestamps.length})`,
    });

    // UI スレッドが固まらないよう数フレームごとに描画機会を譲る
    if (i % 3 === 0) {
      await new Promise<void>((r) => window.setTimeout(r, 0));
    }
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

/** サムネイル保存用に軽量な JPEG Data URL を作成する。 */
function createThumbnailDataUrl(sourceCanvas: HTMLCanvasElement, maxWidth: number): string {
  const ratio = Math.min(1, maxWidth / sourceCanvas.width);
  const thumbCanvas = document.createElement('canvas');
  thumbCanvas.width = Math.max(1, Math.round(sourceCanvas.width * ratio));
  thumbCanvas.height = Math.max(1, Math.round(sourceCanvas.height * ratio));
  const tctx = thumbCanvas.getContext('2d');
  if (!tctx) return '';
  tctx.drawImage(sourceCanvas, 0, 0, thumbCanvas.width, thumbCanvas.height);
  return thumbCanvas.toDataURL('image/jpeg', 0.72);
}

/** ブラウザ互換のランダム ID を生成する。 */
function generateId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `run_${Date.now()}_${Math.random().toString(36).slice(2, 9)}`;
}
