/**
 * 33関節ランドマークの骨格オーバーレイ描画モジュール。
 *
 * AnalyzeTab のライブ再生オーバーレイおよび動画／静止画書き出しで共通利用する。
 */

import type { LandmarkPoint } from '../types';
import { POSE_INDEX } from './skiMetrics';

/** 骨格オーバーレイ描画で結ぶ関節ペア（体幹・四肢に加えて足先も含む）。 */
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
