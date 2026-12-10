/**
 * Motion Photo（1ターン多重露光合成画像）生成モジュール。
 *
 * 動画の指定区間から等間隔にフレームを抽出し、DEIMv2-N + RTMPose でスキーヤーの枠と骨格を推定したうえで、
 * 人物を切り抜いて1枚の背景へ合成する。
 *
 * 切り抜き方式の優先順位:
 *   1. MediaPipe Pose Landmarker のセグメンテーションマスク（利用可能かつ人物領域と一致する場合）
 *   2. DEIMv2 検出枠ベースのソフトフェザー楕円切り抜き（MediaPipe の読み込みタイムアウト時や、
 *      遠景・全身黒ウェアで MediaPipe が人物を検出できなかった際の確実なフォールバック）
 *
 * レイアウトモード:
 *   - fixed: 固定カメラ撮影向け。最初のフレームを背景にして元座標のまま重ねる。
 *   - panSpread: 追尾（パン）撮影向け。各コマのスキーヤー切り抜きを横方向へ等間隔配置し、
 *     カメラ移動で人物が1か所に重なりすぎるのを防ぐ。
 */

import type { PoseLandmarker } from '@mediapipe/tasks-vision';
import type { LandmarkPoint, MotionPhotoOptions } from '../types';
import {
  detectSkierPoseOnCanvas,
  getPoseLandmarker,
  loadAnalysisVideoElement,
  seekVideoTo,
} from './poseEngine';
import { POSE_INDEX } from './skiMetrics';
import type { DetectedBox } from './topDownPose';

/** Motion Photo の最大長辺ピクセル数（スマホの Canvas メモリ上限を考慮）。 */
const MOTION_PHOTO_MAX_DIM = 1280;

/** MediaPipe 切り抜きモデルの読み込み上限時間（ms）。超過時は DEIMv2 枠切り抜きで続行する。 */
const MEDIAPIPE_LOAD_TIMEOUT_MS = 10000;

/** 骨格オーバーレイ描画で結ぶ関節ペア（体幹・四肢に加えて RTMPose Body7-Halpe26 の足先も含む）。 */
export const SKELETON_EDGES: ReadonlyArray<readonly [number, number]> = [
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
  [11, 23],
  [12, 24],
  [23, 24],
  [23, 25],
  [25, 27],
  [24, 26],
  [26, 28],
  [27, 29],
  [27, 31],
  [29, 31],
  [28, 30],
  [28, 32],
  [30, 32],
];

/** Motion Photo 生成結果。 */
export interface MotionPhotoResult {
  /** PNG 形式の Data URL（プレビュー・ダウンロード用）。 */
  dataUrl: string;
  /** 生成画像の幅（px）。 */
  width: number;
  /** 生成画像の高さ（px）。 */
  height: number;
  /** 合成したコマ数。 */
  compositedCount: number;
}

/**
 * 補助用の MediaPipe PoseLandmarker をタイムアウト付きで取得する。
 * ネットワーク遮断や WebGL 非対応端末で永久待機しないよう、失敗時は null を返す。
 */
async function tryGetSegmentationLandmarker(): Promise<PoseLandmarker | null> {
  let timerId: number | undefined;
  try {
    const timeout = new Promise<null>((resolve) => {
      timerId = window.setTimeout(() => resolve(null), MEDIAPIPE_LOAD_TIMEOUT_MS);
    });
    return await Promise.race([getPoseLandmarker('lite', true), timeout]);
  } catch {
    return null;
  } finally {
    if (timerId !== undefined) {
      window.clearTimeout(timerId);
    }
  }
}

/**
 * 動画とオプションから多重露光風の Motion Photo を生成する。
 *
 * @param videoUrl ローカル動画の Blob URL
 * @param options 抽出区間・コマ数・レイアウト・軌跡表示オプション
 * @param onProgress 進捗通知コールバック（0〜100）
 * @param signal ユーザーによる中断用 AbortSignal
 */
export async function generateMotionPhoto(
  videoUrl: string,
  options: MotionPhotoOptions,
  onProgress?: (percent: number, message: string) => void,
  signal?: AbortSignal,
): Promise<MotionPhotoResult> {
  onProgress?.(5, '動画フレームを読み込み中…');
  const { video, dispose: disposeVideo } = await loadAnalysisVideoElement(videoUrl, signal);

  try {
    onProgress?.(10, '人物切り抜きモデルを準備中…');
    const landmarker = await tryGetSegmentationLandmarker();
    if (signal?.aborted) {
      throw new DOMException('分解写真の生成がキャンセルされました。', 'AbortError');
    }

    const origW = video.videoWidth || 640;
    const origH = video.videoHeight || 360;
    const scale = Math.min(1, MOTION_PHOTO_MAX_DIM / Math.max(origW, origH));
    const width = Math.max(128, Math.round(origW * scale));
    const height = Math.max(128, Math.round(origH * scale));

    // 最終出力用 Canvas
    const outCanvas = document.createElement('canvas');
    outCanvas.width = width;
    outCanvas.height = height;
    const outCtx = outCanvas.getContext('2d');

    // 1フレーム読み込み＆切り抜き作業用 Canvas（毎フレーム使い回してメモリ節約）
    const frameCanvas = document.createElement('canvas');
    frameCanvas.width = width;
    frameCanvas.height = height;
    const frameCtx = frameCanvas.getContext('2d', { willReadFrequently: true });

    const cutoutCanvas = document.createElement('canvas');
    cutoutCanvas.width = width;
    cutoutCanvas.height = height;
    const cutoutCtx = cutoutCanvas.getContext('2d', { willReadFrequently: true });

    if (!outCtx || !frameCtx || !cutoutCtx) {
      throw new Error('Motion Photo 用 Canvas を初期化できませんでした。');
    }

    const count = Math.max(3, Math.min(12, Math.round(options.frameCount)));
    const startSec = Math.max(0, options.startSec);
    const endSec = Math.min(video.duration, Math.max(startSec + 0.3, options.endSec));
    const timestamps: number[] = [];
    for (let i = 0; i < count; i += 1) {
      const ratio = count === 1 ? 0 : i / (count - 1);
      timestamps.push(startSec + (endSec - startSec) * ratio);
    }

    const hipTrail: Array<{ x: number; y: number }> = [];
    const skeletonSnapshots: Array<{ landmarks: LandmarkPoint[]; offsetX: number }> = [];
    let prevBox: DetectedBox | null = null;

    for (let i = 0; i < timestamps.length; i += 1) {
      if (signal?.aborted) {
        throw new DOMException('分解写真の生成がキャンセルされました。', 'AbortError');
      }

      onProgress?.(
        14 + Math.round((i / timestamps.length) * 80),
        `コマ抽出・切り抜き中 (${i + 1} / ${timestamps.length})`,
      );

      const t = timestamps[i];
      await seekVideoTo(video, t, signal);
      frameCtx.drawImage(video, 0, 0, width, height);

      // 1コマ目を背景プレートとして描画する
      if (i === 0) {
        outCtx.drawImage(frameCanvas, 0, 0);
        if (options.layoutMode === 'panSpread') {
          // 追尾撮影の横展開モードでは背景を少し暗くして各コマの人物を見やすくする
          outCtx.fillStyle = 'rgba(11, 18, 32, 0.25)';
          outCtx.fillRect(0, 0, width, height);
        }
      }

      // 高速かつ高精度な DEIMv2-N + RTMPose-M Body7 で枠と骨格を推定する
      const topDown = await detectSkierPoseOnCanvas(frameCanvas, 'lite', prevBox);
      if (topDown.box) {
        prevBox = topDown.box;
      }

      // 人物切り抜きマスクのみ MediaPipe を補助利用（失敗時は枠切り抜きへフォールバック）
      let mpLandmarks: LandmarkPoint[] | null = null;
      let maskFloat: Float32Array | null = null;
      let maskW = 0;
      let maskH = 0;
      if (landmarker) {
        try {
          const result = landmarker.detect(frameCanvas);
          if (result.landmarks && result.landmarks.length > 0) {
            mpLandmarks = result.landmarks[0];
          }
          if (result.segmentationMasks && result.segmentationMasks.length > 0) {
            const mask = result.segmentationMasks[0];
            maskFloat = new Float32Array(mask.getAsFloat32Array());
            maskW = mask.width;
            maskH = mask.height;
            mask.close();
          }
        } catch {
          maskFloat = null;
        }
      }

      const landmarks: LandmarkPoint[] | null = topDown.landmarks ?? mpLandmarks;

      // 追尾撮影モードでは腰（未検出時は検出枠中心）の X 座標を画面左→右へ均等配置する
      let offsetX = 0;
      let anchorX: number | null = null;
      let anchorY: number | null = null;

      if (landmarks && landmarks.length > POSE_INDEX.RIGHT_HIP) {
        const lh = landmarks[POSE_INDEX.LEFT_HIP];
        const rh = landmarks[POSE_INDEX.RIGHT_HIP];
        if ((lh.visibility ?? 0) >= 0.25 && (rh.visibility ?? 0) >= 0.25) {
          anchorX = ((lh.x + rh.x) * 0.5) * width;
          anchorY = ((lh.y + rh.y) * 0.5) * height;
        }
      }
      if ((anchorX === null || anchorY === null) && topDown.box) {
        anchorX = (topDown.box.x1 + topDown.box.x2) * 0.5;
        anchorY = (topDown.box.y1 + topDown.box.y2) * 0.5;
      }

      if (anchorX !== null && anchorY !== null) {
        if (options.layoutMode === 'panSpread') {
          const margin = width * 0.12;
          const targetX = margin + ((width - margin * 2) * i) / Math.max(1, count - 1);
          offsetX = targetX - anchorX;
        }
        hipTrail.push({ x: anchorX + offsetX, y: anchorY });
        if (landmarks) {
          skeletonSnapshots.push({ landmarks, offsetX });
        }
      }

      // 古いコマほどやや透過させ、最新コマをくっきり見せることで動きの方向が直感的にわかる
      const alpha = 0.62 + (0.38 * i) / Math.max(1, count - 1);

      if (maskFloat && maskW > 0 && maskH > 0) {
        applySegmentationCutout(frameCtx, cutoutCtx, width, height, maskFloat, maskW, maskH);
        outCtx.save();
        outCtx.globalAlpha = alpha;
        outCtx.drawImage(cutoutCanvas, offsetX, 0);
        outCtx.restore();
      } else if (topDown.box) {
        // MediaPipe がスキーヤーを切り抜けなかった場合は DEIMv2 検出枠のソフトフェザー楕円で切り抜く
        applyFeatheredBoxCutout(frameCanvas, cutoutCtx, width, height, topDown.box);
        outCtx.save();
        outCtx.globalAlpha = alpha;
        outCtx.drawImage(cutoutCanvas, offsetX, 0);
        outCtx.restore();
      } else if (i > 0) {
        outCtx.save();
        outCtx.globalAlpha = 0.28;
        outCtx.drawImage(frameCanvas, offsetX, 0);
        outCtx.restore();
      }

      onProgress?.(
        15 + Math.round(((i + 1) / timestamps.length) * 80),
        `コマ合成完了 (${i + 1} / ${timestamps.length})`,
      );
      await new Promise<void>((r) => window.setTimeout(r, 0));
    }

    // 重心軌跡ラインの重ね描き
    if (options.showTrajectory && hipTrail.length >= 2) {
      outCtx.save();
      outCtx.strokeStyle = '#38bdf8';
      outCtx.lineWidth = Math.max(2.5, width / 260);
      outCtx.lineCap = 'round';
      outCtx.lineJoin = 'round';
      outCtx.beginPath();
      outCtx.moveTo(hipTrail[0].x, hipTrail[0].y);
      for (let i = 1; i < hipTrail.length; i += 1) {
        outCtx.lineTo(hipTrail[i].x, hipTrail[i].y);
      }
      outCtx.stroke();

      for (let i = 0; i < hipTrail.length; i += 1) {
        outCtx.fillStyle = i === hipTrail.length - 1 ? '#34d399' : '#f8fafc';
        outCtx.beginPath();
        outCtx.arc(hipTrail[i].x, hipTrail[i].y, Math.max(4, width / 180), 0, Math.PI * 2);
        outCtx.fill();
      }
      outCtx.restore();
    }

    // 各コマの骨格ライン重ね描き（オプション）
    if (options.showSkeleton) {
      for (let s = 0; s < skeletonSnapshots.length; s += 1) {
        const { landmarks, offsetX } = skeletonSnapshots[s];
        drawSkeletonOnCanvas(outCtx, landmarks, width, height, offsetX, 0.72);
      }
    }

    onProgress?.(100, 'Motion Photo 完成');
    return {
      dataUrl: outCanvas.toDataURL('image/png'),
      width,
      height,
      compositedCount: timestamps.length,
    };
  } finally {
    disposeVideo();
  }
}

/**
 * DEIMv2 検出枠の周囲をソフトフェザー付き楕円で切り抜くフォールバック処理。
 * MediaPipe セグメンテーションが使えない端末や遠景スキーヤーでも人物コマを合成できる。
 */
function applyFeatheredBoxCutout(
  frameCanvas: HTMLCanvasElement,
  dstCtx: CanvasRenderingContext2D,
  width: number,
  height: number,
  box: DetectedBox,
): void {
  dstCtx.clearRect(0, 0, width, height);
  const cx = (box.x1 + box.x2) * 0.5;
  const cy = (box.y1 + box.y2) * 0.5;
  const rx = Math.max(16, (box.x2 - box.x1) * 0.68);
  const ry = Math.max(16, (box.y2 - box.y1) * 0.65);

  dstCtx.save();
  dstCtx.drawImage(frameCanvas, 0, 0);
  dstCtx.globalCompositeOperation = 'destination-in';
  dstCtx.translate(cx, cy);
  dstCtx.scale(rx, ry);
  const grad = dstCtx.createRadialGradient(0, 0, 0.62, 0, 0, 1.0);
  grad.addColorStop(0, 'rgba(0, 0, 0, 1)');
  grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
  dstCtx.fillStyle = grad;
  dstCtx.beginPath();
  dstCtx.arc(0, 0, 1.0, 0, Math.PI * 2);
  dstCtx.fill();
  dstCtx.restore();
}

/**
 * セグメンテーション確率マスク（0〜1）をアルファチャンネルへ適用し、人物だけの画像を生成する。
 */
function applySegmentationCutout(
  srcCtx: CanvasRenderingContext2D,
  dstCtx: CanvasRenderingContext2D,
  width: number,
  height: number,
  maskData: Float32Array,
  maskW: number,
  maskH: number,
): void {
  const srcImg = srcCtx.getImageData(0, 0, width, height);
  const dstImg = dstCtx.createImageData(width, height);
  const src = srcImg.data;
  const dst = dstImg.data;

  for (let y = 0; y < height; y += 1) {
    const my = Math.min(maskH - 1, Math.floor((y * maskH) / height));
    for (let x = 0; x < width; x += 1) {
      const mx = Math.min(maskW - 1, Math.floor((x * maskW) / width));
      const prob = maskData[my * maskW + mx];
      const idx = (y * width + x) * 4;

      // 境界を滑らかにするため 0.35〜0.75 の範囲でソフトフェザーを掛ける
      if (prob <= 0.35) {
        dst[idx + 3] = 0;
      } else {
        const alpha = prob >= 0.75 ? 255 : Math.round(((prob - 0.35) / 0.4) * 255);
        dst[idx] = src[idx];
        dst[idx + 1] = src[idx + 1];
        dst[idx + 2] = src[idx + 2];
        dst[idx + 3] = alpha;
      }
    }
  }

  dstCtx.putImageData(dstImg, 0, 0);
}

/**
 * 任意の Canvas に33関節の骨格ラインを描画する共通ヘルパー。
 *
 * @param lineScale 追尾ズーム時に線が太くなりすぎないよう補正する係数（例: `1 / zoomScale`）
 */
export function drawSkeletonOnCanvas(
  ctx: CanvasRenderingContext2D,
  landmarks: LandmarkPoint[],
  width: number,
  height: number,
  offsetX = 0,
  alpha = 0.9,
  lineScale = 1,
): void {
  const safeScale = Math.max(0.22, Math.min(1, lineScale));
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = Math.max(1.4, (width / 260) * safeScale);
  ctx.lineCap = 'round';

  for (const [startIdx, endIdx] of SKELETON_EDGES) {
    const a = landmarks[startIdx];
    const b = landmarks[endIdx];
    if (!a || !b) continue;
    if ((a.visibility ?? 1) < 0.25 || (b.visibility ?? 1) < 0.25) continue;
    ctx.beginPath();
    ctx.moveTo(a.x * width + offsetX, a.y * height);
    ctx.lineTo(b.x * width + offsetX, b.y * height);
    ctx.stroke();
  }

  ctx.fillStyle = '#34d399';
  const r = Math.max(2, (width / 200) * safeScale);
  for (const idx of Object.values(POSE_INDEX)) {
    const p = landmarks[idx];
    if (!p || (p.visibility ?? 1) < 0.25) continue;
    ctx.beginPath();
    ctx.arc(p.x * width + offsetX, p.y * height, r, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}
