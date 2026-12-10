/**
 * trackingView モジュールの単体テスト。
 *
 * スキーヤー中央自動追尾ズームの軌跡補間・ガウシアン平滑化・画面端クランプ・
 * 任意時刻サンプリングの挙動を検証する。
 */

import { describe, expect, it } from 'vitest';
import type { FrameMetrics } from '../types';
import {
  IDENTITY_VIEWPORT,
  buildSmoothedTrackingCamera,
  sampleTrackingViewport,
} from './trackingView';

function makeFrame(timeSec: number, bbox: FrameMetrics['bbox']): FrameMetrics {
  return {
    timeSec,
    confidence: bbox ? 0.9 : 0,
    detected: Boolean(bbox),
    bodyInclinationDeg: 0,
    angulationDeg: 0,
    shoulderTiltDeg: 0,
    kneeFlexionDeg: 150,
    hipCenter: bbox ? { x: bbox.x + bbox.width * 0.5, y: bbox.y + bbox.height * 0.5 } : null,
    landmarks: null,
    bbox,
  };
}

describe('buildSmoothedTrackingCamera & sampleTrackingViewport', () => {
  it('遠景の小さなスキーヤーを画面中央へズーム配置し、欠損フレームも滑らかに補間する', () => {
    const frames: FrameMetrics[] = [
      makeFrame(0.0, { x: 0.25, y: 0.4, width: 0.08, height: 0.16 }),
      makeFrame(0.1, { x: 0.30, y: 0.4, width: 0.08, height: 0.16 }),
      makeFrame(0.2, null), // 一時的な雪煙欠損
      makeFrame(0.3, { x: 0.40, y: 0.4, width: 0.08, height: 0.16 }),
      makeFrame(0.4, { x: 0.45, y: 0.4, width: 0.08, height: 0.16 }),
    ];

    const track = buildSmoothedTrackingCamera(frames, 1.0);
    expect(track).toHaveLength(5);

    // 体高 0.16 → 引き気味の目標 0.27 のため約 1.69 倍（上限 2.2 倍以内）にズームされる
    const mid = sampleTrackingViewport(track, 0.2);
    expect(mid.scale).toBeGreaterThan(1.5);
    expect(mid.scale).toBeLessThan(2.0);
    // スキーヤー中心 (約 0.39, 0.48) が表示領域のほぼ中央に来る
    const centeredX = (mid.cx - mid.cropX) / mid.cropW;
    const centeredY = (mid.cy - mid.cropY) / mid.cropH;
    expect(centeredX).toBeCloseTo(0.5, 2);
    expect(centeredY).toBeCloseTo(0.5, 2);
  });

  it('画面端のスキーヤーでも表示枠が 0〜1 の範囲外へはみ出さない', () => {
    const frames: FrameMetrics[] = [
      makeFrame(0.0, { x: 0.01, y: 0.02, width: 0.08, height: 0.16 }),
      makeFrame(0.1, { x: 0.02, y: 0.02, width: 0.08, height: 0.16 }),
    ];
    const track = buildSmoothedTrackingCamera(frames, 1.0);
    const vp = sampleTrackingViewport(track, 0.05);
    expect(vp.cropX).toBeGreaterThanOrEqual(0);
    expect(vp.cropY).toBeGreaterThanOrEqual(0);
    expect(vp.cropX + vp.cropW).toBeLessThanOrEqual(1 + 1e-6);
    expect(vp.cropY + vp.cropH).toBeLessThanOrEqual(1 + 1e-6);
  });

  it('有効フレームがない場合は等倍ビューポートを返す', () => {
    const track = buildSmoothedTrackingCamera([makeFrame(0, null)], 1.0);
    expect(track).toHaveLength(0);
    expect(sampleTrackingViewport(track, 0.5)).toEqual(IDENTITY_VIEWPORT);
  });
});
