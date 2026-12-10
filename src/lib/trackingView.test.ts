/**
 * trackingView モジュールの単体テスト。
 *
 * スキーヤー中央自動追尾ズームの軌跡補間・ガウシアン平滑化・画面端クランプ・
 * 任意時刻サンプリングの挙動を検証する。
 */

import { describe, expect, it } from 'vitest';
import type { FrameMetrics, LandmarkPoint } from '../types';
import {
  IDENTITY_VIEWPORT,
  buildSmoothedTrackingCamera,
  interpolateLandmarksAtTime,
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
    leftKneeFlexionDeg: 150,
    rightKneeFlexionDeg: 150,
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

function makeLandmarkFrame(timeSec: number, x: number, y: number): FrameMetrics {
  const landmarks: LandmarkPoint[] = Array.from({ length: 33 }, () => ({
    x,
    y,
    z: 0,
    visibility: 0.9,
  }));
  return {
    timeSec,
    confidence: 0.9,
    detected: true,
    bodyInclinationDeg: 15,
    angulationDeg: 10,
    shoulderTiltDeg: 3,
    kneeFlexionDeg: 135,
    leftKneeFlexionDeg: 132,
    rightKneeFlexionDeg: 138,
    hipCenter: { x, y },
    landmarks,
  };
}

describe('interpolateLandmarksAtTime', () => {
  it('隣接する解析フレームの中間時刻で関節座標を線形補間する', () => {
    const frames = [makeLandmarkFrame(1.0, 0.2, 0.4), makeLandmarkFrame(1.1, 0.4, 0.6)];
    const res = interpolateLandmarksAtTime(frames, 1.05);
    expect(res).not.toBeNull();
    expect(res!.landmarks[11].x).toBeCloseTo(0.3, 4);
    expect(res!.landmarks[11].y).toBeCloseTo(0.5, 4);
  });

  it('長い未検出ギャップ（0.28秒超）の中間では古い骨格を無理に表示しない', () => {
    const frames = [makeLandmarkFrame(1.0, 0.2, 0.4), makeLandmarkFrame(2.0, 0.8, 0.6)];
    expect(interpolateLandmarksAtTime(frames, 1.5)).toBeNull();
    // ただしキーフレーム直近（0.05秒差）では表示する
    expect(interpolateLandmarksAtTime(frames, 1.05)).not.toBeNull();
  });
});
