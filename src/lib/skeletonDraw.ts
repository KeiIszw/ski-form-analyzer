/**
 * 33関節ランドマークの骨格オーバーレイおよび指標別3点角度ハイライト描画モジュール。
 *
 * AnalyzeTab のライブ再生オーバーレイおよび動画／静止画書き出しで共通利用する。
 */

import type { FrameMetrics, LandmarkPoint } from '../types';
import { POSE_INDEX } from './skiMetrics';

/** HUD から選択して骨格上でハイライト表示できるフォーム角度指標キー。 */
export type HighlightMetricKey =
  | 'inclination'
  | 'angulation'
  | 'shoulder'
  | 'leftKnee'
  | 'rightKnee';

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

interface HighlightGeometry {
  /** 角度を構成する第1点（ピクセル座標）。 */
  p1: { x: number; y: number };
  /** 角度の頂点（ピクセル座標）。 */
  vertex: { x: number; y: number };
  /** 角度を構成する第3点（ピクセル座標）。 */
  p3: { x: number; y: number };
  /** p1→vertex を基準破線として描くか。 */
  dashFirstRay?: boolean;
  /** vertex→p3 を基準破線として描くか。 */
  dashSecondRay?: boolean;
  /** 外向傾のように頂点延長線との補角を弧で示す際の参照方向ベクトル（未指定時は p1 と p3 の挟角）。 */
  arcRay1?: { dx: number; dy: number };
  arcRay2?: { dx: number; dy: number };
  /** 強調カラー。 */
  color: string;
  /** 頂点付近に表示するラベル。 */
  label: string;
}

/** 2点のピクセル中点を計算する。 */
function midPx(
  a: LandmarkPoint,
  b: LandmarkPoint,
  width: number,
  height: number,
  offsetX: number,
): { x: number; y: number } {
  return {
    x: ((a.x + b.x) * 0.5) * width + offsetX,
    y: ((a.y + b.y) * 0.5) * height,
  };
}

/** 選択された指標に対応する3点（始点・頂点・終点）と角度弧ジオメトリを算出する。 */
function buildHighlightGeometry(
  metric: HighlightMetricKey,
  landmarks: LandmarkPoint[],
  frame: FrameMetrics | null,
  width: number,
  height: number,
  offsetX: number,
): HighlightGeometry | null {
  if (landmarks.length <= POSE_INDEX.RIGHT_ANKLE) return null;
  const ls = landmarks[POSE_INDEX.LEFT_SHOULDER];
  const rs = landmarks[POSE_INDEX.RIGHT_SHOULDER];
  const lh = landmarks[POSE_INDEX.LEFT_HIP];
  const rh = landmarks[POSE_INDEX.RIGHT_HIP];
  const lk = landmarks[POSE_INDEX.LEFT_KNEE];
  const rk = landmarks[POSE_INDEX.RIGHT_KNEE];
  const la = landmarks[POSE_INDEX.LEFT_ANKLE];
  const ra = landmarks[POSE_INDEX.RIGHT_ANKLE];

  const isVisible = (pts: LandmarkPoint[]) => pts.every((p) => (p.visibility ?? 0) >= 0.25);

  if (metric === 'inclination') {
    if (!isVisible([ls, rs, la, ra])) return null;
    const shoulderMid = midPx(ls, rs, width, height, offsetX);
    const ankleMid = midPx(la, ra, width, height, offsetX);
    const bodyLen = Math.max(24, Math.hypot(shoulderMid.x - ankleMid.x, shoulderMid.y - ankleMid.y));
    // 鉛直基準点（足首中点の真上）を第1点とし、足首中点→肩中点との内傾角を示す
    const verticalRef = { x: ankleMid.x, y: ankleMid.y - bodyLen };
    return {
      p1: verticalRef,
      vertex: ankleMid,
      p3: shoulderMid,
      dashFirstRay: true,
      color: '#fbbf24',
      label: frame ? `内傾 ${frame.bodyInclinationDeg}°` : '内傾',
    };
  }

  if (metric === 'angulation') {
    if (!isVisible([ls, rs, lh, rh, la, ra])) return null;
    const shoulderMid = midPx(ls, rs, width, height, offsetX);
    const hipMid = midPx(lh, rh, width, height, offsetX);
    const ankleMid = midPx(la, ra, width, height, offsetX);
    // 外向傾は下半身軸（足首→腰）の延長線と上半身軸（腰→肩）の角度差
    return {
      p1: ankleMid,
      vertex: hipMid,
      p3: shoulderMid,
      arcRay1: { dx: hipMid.x - ankleMid.x, dy: hipMid.y - ankleMid.y },
      arcRay2: { dx: shoulderMid.x - hipMid.x, dy: shoulderMid.y - hipMid.y },
      color: '#f472b6',
      label: frame ? `外向傾 ${frame.angulationDeg}°` : '外向傾',
    };
  }

  if (metric === 'shoulder') {
    if (!isVisible([ls, rs])) return null;
    const leftSh = { x: ls.x * width + offsetX, y: ls.y * height };
    const rightSh = { x: rs.x * width + offsetX, y: rs.y * height };
    // 左肩を頂点として右肩ラインと水平基準点の傾き角を示す
    const horizontalRef = { x: rightSh.x, y: leftSh.y };
    return {
      p1: horizontalRef,
      vertex: leftSh,
      p3: rightSh,
      dashFirstRay: true,
      color: '#a78bfa',
      label: frame ? `肩角度 ${frame.shoulderTiltDeg}°` : '肩角度',
    };
  }

  if (metric === 'leftKnee') {
    if (!isVisible([lh, lk, la])) return null;
    return {
      p1: { x: lh.x * width + offsetX, y: lh.y * height },
      vertex: { x: lk.x * width + offsetX, y: lk.y * height },
      p3: { x: la.x * width + offsetX, y: la.y * height },
      color: '#38bdf8',
      label: frame ? `左膝 ${frame.leftKneeFlexionDeg}°` : '左膝',
    };
  }

  if (metric === 'rightKnee') {
    if (!isVisible([rh, rk, ra])) return null;
    return {
      p1: { x: rh.x * width + offsetX, y: rh.y * height },
      vertex: { x: rk.x * width + offsetX, y: rk.y * height },
      p3: { x: ra.x * width + offsetX, y: ra.y * height },
      color: '#34d399',
      label: frame ? `右膝 ${frame.rightKneeFlexionDeg}°` : '右膝',
    };
  }

  return null;
}

/**
 * HUD で選択された角度指標に対応する3点・2線分・角度弧・数値バッジを骨格上にハイライト描画する。
 */
export function drawMetricAngleHighlight(
  ctx: CanvasRenderingContext2D,
  metric: HighlightMetricKey,
  landmarks: LandmarkPoint[],
  frame: FrameMetrics | null,
  width: number,
  height: number,
  offsetX = 0,
  lineScale = 1,
): void {
  const geom = buildHighlightGeometry(metric, landmarks, frame, width, height, offsetX);
  if (!geom) return;

  const safeScale = Math.max(0.22, Math.min(1, lineScale));
  const strokeW = Math.max(2.4, (width / 170) * safeScale);
  const pointR = Math.max(4.2, (width / 115) * safeScale);
  const { p1, vertex, p3, color, label } = geom;

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // 1. 角度の扇形（弧）を頂点に描画する
  const ray1 = geom.arcRay1 ?? { dx: p1.x - vertex.x, dy: p1.y - vertex.y };
  const ray2 = geom.arcRay2 ?? { dx: p3.x - vertex.x, dy: p3.y - vertex.y };
  const len1 = Math.hypot(ray1.dx, ray1.dy);
  const len2 = Math.hypot(ray2.dx, ray2.dy);
  if (len1 > 4 && len2 > 4) {
    const a1 = Math.atan2(ray1.dy, ray1.dx);
    const a2 = Math.atan2(ray2.dy, ray2.dx);
    let diff = a2 - a1;
    while (diff > Math.PI) diff -= Math.PI * 2;
    while (diff < -Math.PI) diff += Math.PI * 2;
    const arcR = Math.max(pointR * 2.2, Math.min(len1, len2) * 0.36);

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(vertex.x, vertex.y);
    ctx.arc(vertex.x, vertex.y, arcR, a1, a1 + diff, diff < 0);
    ctx.closePath();
    ctx.globalAlpha = 0.28;
    ctx.fillStyle = color;
    ctx.fill();
    ctx.globalAlpha = 0.95;
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(1.5, strokeW * 0.65);
    ctx.beginPath();
    ctx.arc(vertex.x, vertex.y, arcR, a1, a1 + diff, diff < 0);
    ctx.stroke();
    ctx.restore();

    // 外向傾は下半身軸の延長ガイド線を頂点から少し伸ばして角度差を視覚化する
    if (geom.arcRay1) {
      const extLen = Math.min(len2, arcR * 1.45);
      const ex = vertex.x + (ray1.dx / len1) * extLen;
      const ey = vertex.y + (ray1.dy / len1) * extLen;
      ctx.save();
      ctx.setLineDash([strokeW * 2, strokeW * 1.5]);
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(1.6, strokeW * 0.75);
      ctx.beginPath();
      ctx.moveTo(vertex.x, vertex.y);
      ctx.lineTo(ex, ey);
      ctx.stroke();
      ctx.restore();
    }
  }

  // 2. 角度を構成する2本の線分を暗色縁取り付きで強調描画する
  const drawRay = (from: { x: number; y: number }, to: { x: number; y: number }, dashed?: boolean) => {
    ctx.save();
    if (dashed) {
      ctx.setLineDash([strokeW * 2.2, strokeW * 1.6]);
    }
    ctx.strokeStyle = 'rgba(11, 18, 32, 0.85)';
    ctx.lineWidth = strokeW + 2.5 * safeScale;
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();

    ctx.strokeStyle = color;
    ctx.lineWidth = strokeW;
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
    ctx.restore();
  };

  drawRay(vertex, p1, geom.dashFirstRay);
  drawRay(vertex, p3, geom.dashSecondRay);

  // 3. 角度を定義する3点（始点・頂点・終点）をはっきりした円で明示する
  const points: Array<{ pt: { x: number; y: number }; isVertex: boolean }> = [
    { pt: p1, isVertex: false },
    { pt: vertex, isVertex: true },
    { pt: p3, isVertex: false },
  ];
  for (const { pt, isVertex } of points) {
    const r = isVertex ? pointR * 1.25 : pointR;
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
    ctx.fillStyle = isVertex ? '#ffffff' : color;
    ctx.fill();
    ctx.lineWidth = Math.max(1.6, strokeW * 0.65);
    ctx.strokeStyle = isVertex ? color : '#0b1220';
    ctx.stroke();
  }

  // 4. 頂点付近に角度ラベルバッジを表示する
  const fontSize = Math.max(11, Math.round((width / 46) * safeScale));
  ctx.font = `700 ${fontSize}px -apple-system, BlinkMacSystemFont, sans-serif`;
  const padX = Math.max(5, fontSize * 0.45);
  const padY = Math.max(3, fontSize * 0.28);
  const textW = ctx.measureText(label).width;
  const boxW = textW + padX * 2;
  const boxH = fontSize + padY * 2;
  const lx = Math.max(6, Math.min(width - boxW - 6, vertex.x + pointR * 1.8));
  const ly = Math.max(6, Math.min(height - boxH - 6, vertex.y - boxH - pointR));

  ctx.fillStyle = 'rgba(11, 18, 32, 0.88)';
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(1.2, 1.8 * safeScale);
  ctx.beginPath();
  ctx.rect(lx, ly, boxW, boxH);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#f8fafc';
  ctx.textBaseline = 'top';
  ctx.fillText(label, lx + padX, ly + padY);
  ctx.restore();
}
