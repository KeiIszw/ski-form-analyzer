/**
 * 動画オーバーレイ用のマークアップ（自由線・直線・3点角度計測）共通モジュール。
 *
 * 解析タブ（AnalyzeTab）および比較タブ（CompareTab）の描画・スナップショット保存・
 * 動画書き出しで共通の図形データ型と Canvas 描画ロジックを提供する。
 */

import { computeJointAngleDeg } from './skiMetrics';

/** マークアップツール種別。 */
export type DrawTool = 'none' | 'pen' | 'line' | 'angle';

/** 1図形分のマークアップデータ（0〜1 正規化ビューポート座標）。 */
export interface StrokeShape {
  tool: 'pen' | 'line' | 'angle';
  color: string;
  points: Array<{ x: number; y: number }>;
}

/** マークアップ用の既定カラーパレット。 */
export const MARKUP_COLORS = ['#38bdf8', '#34d399', '#fbbf24', '#fb7185'] as const;

/** ツール選択肢の定義。 */
export const MARKUP_TOOL_OPTIONS: ReadonlyArray<readonly [DrawTool, string]> = [
  ['none', '操作'],
  ['pen', '自由線'],
  ['line', '直線'],
  ['angle', '角度(3点)'],
];

/** 1つのマークアップ図形（自由線・直線・3点角度）を Canvas へ描画する。 */
export function drawMarkupShape(
  ctx: CanvasRenderingContext2D,
  shape: StrokeShape,
  w: number,
  h: number,
): void {
  if (shape.points.length < 2) return;
  ctx.save();
  ctx.strokeStyle = shape.color;
  ctx.fillStyle = shape.color;
  ctx.lineWidth = Math.max(2.5, w / 220);
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  if (shape.tool === 'pen') {
    ctx.beginPath();
    ctx.moveTo(shape.points[0].x * w, shape.points[0].y * h);
    for (let i = 1; i < shape.points.length; i += 1) {
      ctx.lineTo(shape.points[i].x * w, shape.points[i].y * h);
    }
    ctx.stroke();
  } else if (shape.tool === 'line') {
    const [a, b] = shape.points;
    ctx.beginPath();
    ctx.moveTo(a.x * w, a.y * h);
    ctx.lineTo(b.x * w, b.y * h);
    ctx.stroke();
  } else if (shape.tool === 'angle' && shape.points.length >= 3) {
    const [a, b, c] = shape.points;
    ctx.beginPath();
    ctx.moveTo(a.x * w, a.y * h);
    ctx.lineTo(b.x * w, b.y * h);
    ctx.lineTo(c.x * w, c.y * h);
    ctx.stroke();

    const deg = computeJointAngleDeg(
      { x: a.x * w, y: a.y * h },
      { x: b.x * w, y: b.y * h },
      { x: c.x * w, y: c.y * h },
    );
    ctx.font = `700 ${Math.max(13, Math.round(w / 32))}px sans-serif`;
    ctx.fillStyle = '#0b1220';
    const text = `${deg.toFixed(1)}°`;
    const tx = b.x * w + 8;
    const ty = b.y * h - 8;
    const tw = ctx.measureText(text).width + 10;
    ctx.fillRect(tx - 4, ty - 16, tw, 22);
    ctx.fillStyle = shape.color;
    ctx.fillText(text, tx, ty);
  }
  ctx.restore();
}

/** 3点角度計測の入力途中ガイド（1〜2点目）を Canvas へ描画する。 */
export function drawAngleDraft(
  ctx: CanvasRenderingContext2D,
  angleBuffer: Array<{ x: number; y: number }>,
  color: string,
  w: number,
  h: number,
): void {
  if (angleBuffer.length === 0) return;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 2.5;
  if (angleBuffer.length === 2) {
    ctx.beginPath();
    ctx.moveTo(angleBuffer[0].x * w, angleBuffer[0].y * h);
    ctx.lineTo(angleBuffer[1].x * w, angleBuffer[1].y * h);
    ctx.stroke();
  }
  for (const p of angleBuffer) {
    ctx.beginPath();
    ctx.arc(p.x * w, p.y * h, 5, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}
