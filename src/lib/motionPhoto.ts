/**
 * Motion Photo（1ターン多重露光合成画像）生成モジュール。
 *
 * 動画の指定区間から等間隔にフレームを抽出し、MediaPipe Pose Landmarker の
 * セグメンテーションマスクを用いてスキーヤーのみを切り抜いて1枚の背景へ合成する。
 *
 * レイアウトモード:
 *   - fixed: 固定カメラ撮影向け。最初のフレームを背景にして元座標のまま重ねる。
 *   - panSpread: 追尾（パン）撮影向け。各コマのスキーヤー切り抜きを横方向へ等間隔配置し、
 *     カメラ移動で人物が1か所に重なりすぎるのを防ぐ。
 */

import type { LandmarkPoint, MotionPhotoOptions } from '../types';
import { detectSkierPoseOnCanvas, getPoseLandmarker, seekVideoTo } from './poseEngine';
import { POSE_INDEX } from './skiMetrics';
import type { DetectedBox } from './topDownPose';

/** Motion Photo の最大長辺ピクセル数（スマホの Canvas メモリ上限を考慮）。 */
const MOTION_PHOTO_MAX_DIM = 1280;

/** 骨格オーバーレイ描画で結ぶ関節ペア（体幹・四肢に加えて RTMPose WholeBody の足先も含む）。 */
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
 * 動画とオプションから多重露光風の Motion Photo を生成する。
 *
 * @param videoUrl ローカル動画の Blob URL
 * @param options 抽出区間・コマ数・レイアウト・軌跡表示オプション
 * @param onProgress 進捗通知コールバック（0〜100）
 */
export async function generateMotionPhoto(
  videoUrl: string,
  options: MotionPhotoOptions,
  onProgress?: (percent: number, message: string) => void,
): Promise<MotionPhotoResult> {
  onProgress?.(5, '人物切り抜きモデルを読み込み中…');
  const landmarker = await getPoseLandmarker('lite', true);

  const video = document.createElement('video');
  video.src = videoUrl;
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';

  await new Promise<void>((resolve, reject) => {
    video.onloadeddata = () => resolve();
    video.onerror = () => reject(new Error('Motion Photo 用の動画読み込みに失敗しました。'));
  });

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
    const t = timestamps[i];
    await seekVideoTo(video, t);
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

    // 骨格座標は高精度な DEIMv2 + RTMPose で推定し、切り抜きマスクのみ MediaPipe を補助利用する
    const topDown = await detectSkierPoseOnCanvas(frameCanvas, 'full', prevBox);
    if (topDown.box) {
      prevBox = topDown.box;
    }

    const result = landmarker.detect(frameCanvas);
    const landmarks: LandmarkPoint[] | null =
      topDown.landmarks ??
      (result.landmarks && result.landmarks.length > 0 ? result.landmarks[0] : null);
    const mask =
      result.segmentationMasks && result.segmentationMasks.length > 0
        ? result.segmentationMasks[0]
        : null;

    // 追尾撮影モードでは腰の X 座標を画面左→右へ均等配置するよう水平オフセットを計算する
    let offsetX = 0;
    let hipPos: { x: number; y: number } | null = null;
    if (landmarks && landmarks.length > POSE_INDEX.RIGHT_HIP) {
      const lh = landmarks[POSE_INDEX.LEFT_HIP];
      const rh = landmarks[POSE_INDEX.RIGHT_HIP];
      hipPos = {
        x: ((lh.x + rh.x) * 0.5) * width,
        y: ((lh.y + rh.y) * 0.5) * height,
      };
      if (options.layoutMode === 'panSpread') {
        const margin = width * 0.12;
        const targetX = margin + ((width - margin * 2) * i) / Math.max(1, count - 1);
        offsetX = targetX - hipPos.x;
      }
      hipTrail.push({ x: hipPos.x + offsetX, y: hipPos.y });
      skeletonSnapshots.push({ landmarks, offsetX });
    }

    // 人物マスクを使って切り抜きを作成し、時系列順に手前へ重ねる
    if (mask) {
      const floatMask = mask.getAsFloat32Array();
      applySegmentationCutout(frameCtx, cutoutCtx, width, height, floatMask, mask.width, mask.height);
      mask.close();

      // 古いコマほどやや透過させ、最新コマをくっきり見せることで動きの方向が直感的にわかる
      const alpha = 0.58 + (0.42 * i) / Math.max(1, count - 1);
      outCtx.save();
      outCtx.globalAlpha = alpha;
      outCtx.drawImage(cutoutCanvas, offsetX, 0);
      outCtx.restore();
    } else if (i > 0) {
      // マスクが得られない端末向けフォールバック: 軽い半透明合成
      outCtx.save();
      outCtx.globalAlpha = 0.28;
      outCtx.drawImage(frameCanvas, offsetX, 0);
      outCtx.restore();
    }

    onProgress?.(
      15 + Math.round(((i + 1) / timestamps.length) * 80),
      `コマ合成中 (${i + 1} / ${timestamps.length})`,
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

  video.removeAttribute('src');
  video.load();

  onProgress?.(100, 'Motion Photo 完成');
  return {
    dataUrl: outCanvas.toDataURL('image/png'),
    width,
    height,
    compositedCount: timestamps.length,
  };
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
    if ((a.visibility ?? 1) < 0.3 || (b.visibility ?? 1) < 0.3) continue;
    ctx.beginPath();
    ctx.moveTo(a.x * width + offsetX, a.y * height);
    ctx.lineTo(b.x * width + offsetX, b.y * height);
    ctx.stroke();
  }

  ctx.fillStyle = '#34d399';
  const r = Math.max(2, (width / 200) * safeScale);
  for (const idx of Object.values(POSE_INDEX)) {
    const p = landmarks[idx];
    if (!p || (p.visibility ?? 1) < 0.3) continue;
    ctx.beginPath();
    ctx.arc(p.x * width + offsetX, p.y * height, r, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}
