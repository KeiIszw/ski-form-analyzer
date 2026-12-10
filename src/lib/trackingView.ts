/**
 * スキーヤー中央固定・自動追尾ズーム再生のためのカメラ軌跡平滑化モジュール。
 *
 * 解析済みフレームのバウンディングボックス・骨格ランドマークからスキーヤーの中心と体高を抽出し、
 * 欠損フレームを線形補間したうえでゼロ位相ガウシアン平滑化（前後対称移動平均）を適用する。
 *
 * DOM に依存しない純粋関数群として構成しているため、Vitest で決定的にテストできる。
 */

import type { FrameMetrics } from '../types';

/** 再生時の任意時刻における正規化トリミング・ズーム視界（0〜1 座標系）。 */
export interface TrackingViewport {
  /** 平滑化後のスキーヤー中心 X（0〜1）。 */
  cx: number;
  /** 平滑化後のスキーヤー中心 Y（0〜1）。 */
  cy: number;
  /** 拡大倍率（1.0 = 等倍全体、最大 4.5 倍）。 */
  scale: number;
  /** 表示領域の左上 X（0〜1 - cropW）。 */
  cropX: number;
  /** 表示領域の左上 Y（0〜1 - cropH）。 */
  cropY: number;
  /** 表示領域の幅（= 1 / scale）。 */
  cropW: number;
  /** 表示領域の高さ（= 1 / scale）。 */
  cropH: number;
}

/** タイムスタンプ付きの追尾カメラキーフレーム。 */
export interface TrackingKeyframe extends TrackingViewport {
  timeSec: number;
}

/** スキーヤー体高が画面高さに占める既定目標割合（斜面・ライン・板の全体像が見える引き気味のバランス）。 */
const DEFAULT_TARGET_HEIGHT_RATIO = 0.27;

/** 標準ズーム時の自動拡大倍率上限（過度なアップで圧迫感や画質劣化が出るのを防ぐ）。 */
const BASE_MAX_AUTO_ZOOM_SCALE = 2.2;

/** 拡大ズーム時も含めた絶対最大拡大倍率。 */
const ABSOLUTE_MAX_ZOOM_SCALE = 3.0;

/** ガウシアン平滑化の片側フレーム半径（12fps 換算で約 ±0.33 秒の滑らかな追尾）。 */
const SMOOTH_WINDOW_RADIUS = 4;

/** ガウシアン平滑化の標準偏差（フレーム数）。 */
const SMOOTH_SIGMA = 2.0;

/** 全体表示（等倍）の基準ビューポート。 */
export const IDENTITY_VIEWPORT: TrackingViewport = {
  cx: 0.5,
  cy: 0.5,
  scale: 1,
  cropX: 0,
  cropY: 0,
  cropW: 1,
  cropH: 1,
};

/** 値を [min, max] に収める。 */
function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

/**
 * 1フレームの解析結果からスキーヤーの中心座標と正規化体高を取り出す。
 *
 * 検出枠 `bbox` と骨格ランドマークの両方がある場合は、骨格の重心をやや重視しつつ
 * 枠サイズから頭・スキーブーツ込みの安定した体高を算出する。
 */
function extractRawObservation(
  frame: FrameMetrics,
): { cx: number; cy: number; height: number } | null {
  let boxCx: number | null = null;
  let boxCy: number | null = null;
  let boxHeight: number | null = null;

  if (frame.bbox && frame.bbox.width > 0.005 && frame.bbox.height > 0.01) {
    boxCx = frame.bbox.x + frame.bbox.width * 0.5;
    boxCy = frame.bbox.y + frame.bbox.height * 0.5;
    boxHeight = frame.bbox.height;
  }

  let lmCx: number | null = null;
  let lmCy: number | null = null;
  let lmHeight: number | null = null;

  if (frame.detected && frame.landmarks && frame.landmarks.length > 28) {
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    let validCount = 0;

    for (const pt of frame.landmarks) {
      if ((pt.visibility ?? 0) < 0.3) continue;
      if (pt.x < minX) minX = pt.x;
      if (pt.x > maxX) maxX = pt.x;
      if (pt.y < minY) minY = pt.y;
      if (pt.y > maxY) maxY = pt.y;
      validCount += 1;
    }

    if (validCount >= 4 && maxY > minY) {
      lmCx = (minX + maxX) * 0.5;
      lmCy = (minY + maxY) * 0.5;
      // 関節外接枠にはヘルメット頭頂・ブーツ底が含まれないため 1.2 倍補正する
      lmHeight = (maxY - minY) * 1.2;
    }
  }

  if (boxCx !== null && boxCy !== null && boxHeight !== null) {
    if (lmCx !== null && lmCy !== null && lmHeight !== null) {
      return {
        cx: lmCx * 0.6 + boxCx * 0.4,
        cy: lmCy * 0.6 + boxCy * 0.4,
        height: Math.max(boxHeight, lmHeight),
      };
    }
    return { cx: boxCx, cy: boxCy, height: boxHeight };
  }

  if (lmCx !== null && lmCy !== null && lmHeight !== null) {
    return { cx: lmCx, cy: lmCy, height: lmHeight };
  }

  return null;
}

/** 中心と拡大率から画面外へはみ出さないビューポート矩形を計算する。 */
function viewportFromCenterAndScale(cx: number, cy: number, scale: number): TrackingViewport {
  const safeScale = clamp(scale, 1, ABSOLUTE_MAX_ZOOM_SCALE);
  const cropW = 1 / safeScale;
  const cropH = 1 / safeScale;
  const cropX = clamp(cx - cropW * 0.5, 0, Math.max(0, 1 - cropW));
  const cropY = clamp(cy - cropH * 0.5, 0, Math.max(0, 1 - cropH));
  return {
    cx: clamp(cx, 0, 1),
    cy: clamp(cy, 0, 1),
    scale: safeScale,
    cropX,
    cropY,
    cropW,
    cropH,
  };
}

/**
 * 解析済みフレーム列から、スキーヤーを常に画面中央へ収める平滑化カメラ軌跡を生成する。
 *
 * @param frames 解析済みフレーム配列（時系列昇順）
 * @param zoomMultiplier ユーザー選択のズーム係数（1.0 = 標準全身、1.35 = フォーム拡大）
 */
export function buildSmoothedTrackingCamera(
  frames: FrameMetrics[],
  zoomMultiplier = 1.0,
): TrackingKeyframe[] {
  if (frames.length === 0) return [];

  const raw = frames.map((f) => extractRawObservation(f));
  const validIndices: number[] = [];
  for (let i = 0; i < raw.length; i += 1) {
    if (raw[i] !== null) validIndices.push(i);
  }
  if (validIndices.length === 0) return [];

  // 1. 欠損フレームを前後の有効観測から線形補間する
  const filled: Array<{ cx: number; cy: number; height: number }> = new Array(frames.length);
  let validCursor = 0;

  for (let i = 0; i < frames.length; i += 1) {
    const direct = raw[i];
    if (direct) {
      filled[i] = direct;
      while (validCursor < validIndices.length && validIndices[validCursor] <= i) {
        validCursor += 1;
      }
      continue;
    }

    const nextIdx = validCursor < validIndices.length ? validIndices[validCursor] : -1;
    const prevIdx = validCursor > 0 ? validIndices[validCursor - 1] : -1;

    if (prevIdx >= 0 && nextIdx >= 0) {
      const a = raw[prevIdx]!;
      const b = raw[nextIdx]!;
      const span = Math.max(1e-6, frames[nextIdx].timeSec - frames[prevIdx].timeSec);
      const ratio = clamp((frames[i].timeSec - frames[prevIdx].timeSec) / span, 0, 1);
      filled[i] = {
        cx: a.cx + (b.cx - a.cx) * ratio,
        cy: a.cy + (b.cy - a.cy) * ratio,
        height: a.height + (b.height - a.height) * ratio,
      };
    } else if (prevIdx >= 0) {
      filled[i] = { ...raw[prevIdx]! };
    } else {
      filled[i] = { ...raw[nextIdx]! };
    }
  }

  // 2. 前後対称ガウシアン平滑化でパン・ズームの微振動を除去する（追尾遅れゼロ）
  const weights: number[] = [];
  for (let d = -SMOOTH_WINDOW_RADIUS; d <= SMOOTH_WINDOW_RADIUS; d += 1) {
    weights.push(Math.exp(-(d * d) / (2 * SMOOTH_SIGMA * SMOOTH_SIGMA)));
  }

  const safeZoom = clamp(zoomMultiplier, 0.7, 1.8);
  const targetHeightRatio = DEFAULT_TARGET_HEIGHT_RATIO * safeZoom;
  const maxScale = Math.min(ABSOLUTE_MAX_ZOOM_SCALE, BASE_MAX_AUTO_ZOOM_SCALE * safeZoom);
  const track: TrackingKeyframe[] = [];

  for (let i = 0; i < frames.length; i += 1) {
    let wSum = 0;
    let cxSum = 0;
    let cySum = 0;
    let hSum = 0;

    for (let d = -SMOOTH_WINDOW_RADIUS; d <= SMOOTH_WINDOW_RADIUS; d += 1) {
      const idx = clamp(i + d, 0, frames.length - 1);
      const w = weights[d + SMOOTH_WINDOW_RADIUS];
      wSum += w;
      cxSum += filled[idx].cx * w;
      cySum += filled[idx].cy * w;
      hSum += filled[idx].height * w;
    }

    const smoothCx = cxSum / wSum;
    const smoothCy = cySum / wSum;
    const smoothH = Math.max(0.08, hSum / wSum);
    const scale = clamp(targetHeightRatio / smoothH, 1, maxScale);

    track.push({
      timeSec: frames[i].timeSec,
      ...viewportFromCenterAndScale(smoothCx, smoothCy, scale),
    });
  }

  return track;
}

/**
 * 再生中の任意時刻 `timeSec` に対応する補間済みビューポートを返す。
 *
 * 12fps 解析の軌跡を 60fps の動画再生に同期して滑らかに補間するために使う。
 */
export function sampleTrackingViewport(
  track: TrackingKeyframe[],
  timeSec: number,
): TrackingViewport {
  if (track.length === 0) return IDENTITY_VIEWPORT;
  if (timeSec <= track[0].timeSec) return track[0];
  const last = track[track.length - 1];
  if (timeSec >= last.timeSec) return last;

  // 二分探索で timeSec を挟む前後キーフレームを見つける
  let lo = 0;
  let hi = track.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (track[mid].timeSec <= timeSec) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  const a = track[lo];
  const b = track[hi];
  const span = Math.max(1e-6, b.timeSec - a.timeSec);
  const ratio = clamp((timeSec - a.timeSec) / span, 0, 1);

  return viewportFromCenterAndScale(
    a.cx + (b.cx - a.cx) * ratio,
    a.cy + (b.cy - a.cy) * ratio,
    a.scale + (b.scale - a.scale) * ratio,
  );
}
