/**
 * Motion Photo（1ターン多重露光合成画像）生成モジュール。
 *
 * 動画の指定区間から等間隔にフレームを抽出し、DEIMv2-N + RTMPose-M Body7 で
 * スキーヤーの枠と骨格を推定したうえで1枚の背景へ合成する。
 *
 * ハング防止設計:
 *   - 画面上で既にデコード済みの `<video>` 要素を再利用し、同一 Blob URL への多重デコーダ生成を避ける。
 *   - MediaPipe WebGL セグメンテーションには依存せず、DEIMv2 検出枠ベースのソフトフェザー楕円切り抜き
 *     （固定カメラ時は背景差分マスクも併用）を純粋 Canvas で実行することで停止・タイムアウトを根本解消する。
 */

import type { FrameMetrics, LandmarkPoint, MotionPhotoOptions } from '../types';
import {
  detectSkierPoseOnCanvas,
  loadAnalysisVideoElement,
  seekVideoTo,
} from './poseEngine';
import { POSE_INDEX } from './skiMetrics';
import type { DetectedBox } from './topDownPose';
import { interpolateLandmarksAtTime } from './trackingView';

/** Motion Photo の最大長辺ピクセル数（スマホの Canvas メモリ上限を考慮）。 */
const MOTION_PHOTO_MAX_DIM = 1280;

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
 * 解析済みフレーム群から指定時刻に最も近い検出枠・補間済み骨格を取り出す。
 * 解析直後に分解写真を生成する際、再推論を省いて高速かつ確実に合成するために使う。
 */
function lookupAnalyzedPoseAtTime(
  frames: FrameMetrics[] | undefined,
  timeSec: number,
  width: number,
  height: number,
): { box: DetectedBox | null; landmarks: LandmarkPoint[] | null } | null {
  if (!frames || frames.length === 0) return null;

  let bestFrame: FrameMetrics | null = null;
  let bestDiff = Infinity;
  for (const f of frames) {
    if (!f.bbox && !f.detected) continue;
    const d = Math.abs(f.timeSec - timeSec);
    if (d < bestDiff) {
      bestDiff = d;
      bestFrame = f;
    }
  }
  if (!bestFrame || bestDiff > 0.2) return null;

  const interp = interpolateLandmarksAtTime(frames, timeSec);
  const landmarks = interp?.landmarks ?? (bestFrame.detected ? bestFrame.landmarks : null);

  let box: DetectedBox | null = null;
  if (bestFrame.bbox && bestFrame.bbox.width > 0.005 && bestFrame.bbox.height > 0.01) {
    box = {
      x1: bestFrame.bbox.x * width,
      y1: bestFrame.bbox.y * height,
      x2: (bestFrame.bbox.x + bestFrame.bbox.width) * width,
      y2: (bestFrame.bbox.y + bestFrame.bbox.height) * height,
      score: bestFrame.confidence || 0.8,
    };
  } else if (landmarks) {
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    let count = 0;
    for (const pt of landmarks) {
      if ((pt.visibility ?? 0) < 0.25) continue;
      if (pt.x < minX) minX = pt.x;
      if (pt.x > maxX) maxX = pt.x;
      if (pt.y < minY) minY = pt.y;
      if (pt.y > maxY) maxY = pt.y;
      count += 1;
    }
    if (count >= 4 && maxX > minX && maxY > minY) {
      const padX = (maxX - minX) * 0.25;
      const padY = (maxY - minY) * 0.2;
      box = {
        x1: Math.max(0, (minX - padX) * width),
        y1: Math.max(0, (minY - padY) * height),
        x2: Math.min(width, (maxX + padX) * width),
        y2: Math.min(height, (maxY + padY) * height),
        score: bestFrame.confidence || 0.8,
      };
    }
  }

  return box || landmarks ? { box, landmarks } : null;
}

/**
 * 動画とオプションから多重露光風の Motion Photo を生成する。
 *
 * @param videoUrl ローカル動画の Blob URL
 * @param options 抽出区間・コマ数・レイアウト・軌跡表示オプション
 * @param onProgress 進捗通知コールバック（0〜100）
 * @param signal ユーザーによる中断用 AbortSignal
 * @param existingVideo 画面上で可視状態の `<video>` 要素（非表示 display:none の要素は使わない）
 * @param analyzedFrames すでに解析済みのフレーム群（指定時は再推論を省略して高速合成する）
 */
export async function generateMotionPhoto(
  videoUrl: string,
  options: MotionPhotoOptions,
  onProgress?: (percent: number, message: string) => void,
  signal?: AbortSignal,
  existingVideo?: HTMLVideoElement | null,
  analyzedFrames?: FrameMetrics[],
): Promise<MotionPhotoResult> {
  onProgress?.(5, '動画フレームを準備中…');

  // display:none 配下（offsetParent === null）の <video> は Safari/Chrome でデコードが止まるため再利用しない
  const canReuseExisting = Boolean(
    existingVideo &&
      existingVideo.offsetParent !== null &&
      existingVideo.readyState >= 2 &&
      existingVideo.videoWidth > 0,
  );
  let video: HTMLVideoElement;
  let disposeVideo: () => void;

  if (canReuseExisting && existingVideo) {
    const savedTime = existingVideo.currentTime;
    existingVideo.pause();
    video = existingVideo;
    disposeVideo = () => {
      try {
        video.pause();
        if (Number.isFinite(savedTime)) {
          video.currentTime = savedTime;
        }
      } catch {
        // 復帰失敗時は無視
      }
    };
  } else {
    const loaded = await loadAnalysisVideoElement(videoUrl, signal);
    video = loaded.video;
    disposeVideo = loaded.dispose;
  }

  try {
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
    let bgPixels: Uint8ClampedArray | null = null;

    for (let i = 0; i < timestamps.length; i += 1) {
      if (signal?.aborted) {
        throw new DOMException('分解写真の生成がキャンセルされました。', 'AbortError');
      }

      onProgress?.(
        10 + Math.round((i / timestamps.length) * 84),
        `コマ抽出・検出中 (${i + 1} / ${timestamps.length})`,
      );

      const t = timestamps[i];
      await seekVideoTo(video, t, signal);
      frameCtx.drawImage(video, 0, 0, width, height);

      // 1コマ目を背景プレートとして描画する
      if (i === 0) {
        outCtx.drawImage(frameCanvas, 0, 0);
        if (options.layoutMode === 'fixed') {
          bgPixels = frameCtx.getImageData(0, 0, width, height).data;
        } else {
          // 追尾撮影の横展開モードでは背景を少し暗くして各コマの人物を見やすくする
          outCtx.fillStyle = 'rgba(11, 18, 32, 0.25)';
          outCtx.fillRect(0, 0, width, height);
        }
      }

      // 解析済みフレームがあれば再利用し、未解析時のみ高速モデル（DEIMv2-N + RTMPose-M）で推論する
      const cachedPose = lookupAnalyzedPoseAtTime(analyzedFrames, t, width, height);
      const topDown: { box: DetectedBox | null; landmarks: LandmarkPoint[] | null } =
        cachedPose ?? (await detectSkierPoseOnCanvas(frameCanvas, 'lite', prevBox));
      if (topDown.box) {
        prevBox = topDown.box;
      }
      const landmarks = topDown.landmarks;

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
      const alpha = 0.65 + (0.35 * i) / Math.max(1, count - 1);

      if (topDown.box) {
        if (options.layoutMode === 'fixed' && i > 0 && bgPixels) {
          applyDiffFeatheredCutout(frameCtx, cutoutCtx, width, height, topDown.box, bgPixels);
        } else if (options.layoutMode === 'panSpread' || i > 0) {
          applyFeatheredBoxCutout(frameCanvas, cutoutCtx, width, height, topDown.box);
        }

        if (options.layoutMode === 'panSpread' || i > 0) {
          outCtx.save();
          outCtx.globalAlpha = alpha;
          outCtx.drawImage(cutoutCanvas, offsetX, 0);
          outCtx.restore();
        }
      } else if (i > 0) {
        outCtx.save();
        outCtx.globalAlpha = 0.25;
        outCtx.drawImage(frameCanvas, offsetX, 0);
        outCtx.restore();
      }

      onProgress?.(
        14 + Math.round(((i + 1) / timestamps.length) * 82),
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
 * 固定カメラ向け: DEIMv2 検出枠内を背景（1コマ目）との色差＋楕円フェザーで切り抜く。
 * 雪面背景と重なる部分を透過させ、スキーヤー本体だけをくっきり抽出する。
 */
function applyDiffFeatheredCutout(
  srcCtx: CanvasRenderingContext2D,
  dstCtx: CanvasRenderingContext2D,
  width: number,
  height: number,
  box: DetectedBox,
  bgPixels: Uint8ClampedArray,
): void {
  dstCtx.clearRect(0, 0, width, height);
  const cx = (box.x1 + box.x2) * 0.5;
  const cy = (box.y1 + box.y2) * 0.5;
  const rx = Math.max(16, (box.x2 - box.x1) * 0.68);
  const ry = Math.max(16, (box.y2 - box.y1) * 0.66);

  const xStart = Math.max(0, Math.floor(cx - rx));
  const yStart = Math.max(0, Math.floor(cy - ry));
  const xEnd = Math.min(width, Math.ceil(cx + rx));
  const yEnd = Math.min(height, Math.ceil(cy + ry));
  const rw = xEnd - xStart;
  const rh = yEnd - yStart;
  if (rw <= 0 || rh <= 0) return;

  const srcData = srcCtx.getImageData(xStart, yStart, rw, rh).data;
  const dstImg = dstCtx.createImageData(rw, rh);
  const dst = dstImg.data;

  for (let ly = 0; ly < rh; ly += 1) {
    const gy = yStart + ly;
    const ny = (gy - cy) / ry;
    const ny2 = ny * ny;
    for (let lx = 0; lx < rw; lx += 1) {
      const gx = xStart + lx;
      const nx = (gx - cx) / rx;
      const dist = Math.sqrt(nx * nx + ny2);
      if (dist >= 1.0) continue;

      const localIdx = (ly * rw + lx) * 4;
      const bgIdx = (gy * width + gx) * 4;

      // 楕円境界のソフトフェザー（中心 0.68 以内は 1.0、外周に向けて滑らかに減衰）
      const radialAlpha = dist <= 0.68 ? 1 : (1 - dist) / 0.32;

      // 背景との RGB 差分で雪面を透過（枠中心部は人物が重なっても消えないよう下限 0.7 を保つ）
      const diff =
        (Math.abs(srcData[localIdx] - bgPixels[bgIdx]) +
          Math.abs(srcData[localIdx + 1] - bgPixels[bgIdx + 1]) +
          Math.abs(srcData[localIdx + 2] - bgPixels[bgIdx + 2])) /
        3;
      const diffAlpha = diff <= 14 ? 0 : diff >= 34 ? 1 : (diff - 14) / 20;
      const coreKeep = dist <= 0.42 ? 0.72 : 0;
      const alpha = Math.round(radialAlpha * Math.max(diffAlpha, coreKeep) * 255);

      if (alpha > 0) {
        dst[localIdx] = srcData[localIdx];
        dst[localIdx + 1] = srcData[localIdx + 1];
        dst[localIdx + 2] = srcData[localIdx + 2];
        dst[localIdx + 3] = alpha;
      }
    }
  }

  dstCtx.putImageData(dstImg, xStart, yStart);
}

/**
 * 追尾カメラ展開向け: DEIMv2 検出枠の周囲をソフトフェザー付き楕円で切り抜く。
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
