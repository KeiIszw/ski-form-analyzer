/**
 * skiMetrics モジュールの単体テスト。
 *
 * 合成した33関節ランドマーク時系列を用いて、角度計算・左右ターン自動検出・
 * 対称性スコア・コーチング提案生成の正当性を検証する。
 */

import { describe, expect, it } from 'vitest';
import type { LandmarkPoint } from '../types';
import {
  POSE_INDEX,
  computeFrameMetrics,
  computeJointAngleDeg,
  detectTurns,
  generateCoachingFeedback,
  summarizeRun,
} from './skiMetrics';

/**
 * 指定した傾き・膝屈曲・肩傾きを持つ合成33関節ランドマークを生成するヘルパー。
 */
function buildSyntheticPose(params: {
  lowerTiltDeg: number;
  upperTiltDeg: number;
  shoulderTiltDeg?: number;
  kneeOffsetX?: number;
  visibility?: number;
}): LandmarkPoint[] {
  const { lowerTiltDeg, upperTiltDeg, shoulderTiltDeg = 0, kneeOffsetX = 0.02, visibility = 0.95 } =
    params;

  const points: LandmarkPoint[] = Array.from({ length: 33 }, () => ({
    x: 0.5,
    y: 0.5,
    z: 0,
    visibility,
  }));

  const ankleMid = { x: 0.5, y: 0.85 };
  const legLen = 0.3;
  const torsoLen = 0.25;

  const lowerRad = (lowerTiltDeg * Math.PI) / 180;
  const hipMid = {
    x: ankleMid.x + Math.sin(lowerRad) * legLen,
    y: ankleMid.y - Math.cos(lowerRad) * legLen,
  };

  const upperRad = (upperTiltDeg * Math.PI) / 180;
  const shoulderMid = {
    x: hipMid.x + Math.sin(upperRad) * torsoLen,
    y: hipMid.y - Math.cos(upperRad) * torsoLen,
  };

  const kneeMid = {
    x: (ankleMid.x + hipMid.x) * 0.5 + kneeOffsetX,
    y: (ankleMid.y + hipMid.y) * 0.5,
  };

  const halfShoulder = 0.08;
  const shRad = (shoulderTiltDeg * Math.PI) / 180;

  points[POSE_INDEX.LEFT_ANKLE] = { x: ankleMid.x - 0.03, y: ankleMid.y, z: 0, visibility };
  points[POSE_INDEX.RIGHT_ANKLE] = { x: ankleMid.x + 0.03, y: ankleMid.y, z: 0, visibility };
  points[POSE_INDEX.LEFT_KNEE] = { x: kneeMid.x - 0.03, y: kneeMid.y, z: 0, visibility };
  points[POSE_INDEX.RIGHT_KNEE] = { x: kneeMid.x + 0.03, y: kneeMid.y, z: 0, visibility };
  points[POSE_INDEX.LEFT_HIP] = { x: hipMid.x - 0.04, y: hipMid.y, z: 0, visibility };
  points[POSE_INDEX.RIGHT_HIP] = { x: hipMid.x + 0.04, y: hipMid.y, z: 0, visibility };
  points[POSE_INDEX.LEFT_SHOULDER] = {
    x: shoulderMid.x - Math.cos(shRad) * halfShoulder,
    y: shoulderMid.y - Math.sin(shRad) * halfShoulder,
    z: 0,
    visibility,
  };
  points[POSE_INDEX.RIGHT_SHOULDER] = {
    x: shoulderMid.x + Math.cos(shRad) * halfShoulder,
    y: shoulderMid.y + Math.sin(shRad) * halfShoulder,
    z: 0,
    visibility,
  };

  return points;
}

describe('computeJointAngleDeg', () => {
  it('直線を 180°、直角を 90° として算出する', () => {
    expect(computeJointAngleDeg({ x: 0, y: 0 }, { x: 0, y: 1 }, { x: 0, y: 2 })).toBeCloseTo(180, 3);
    expect(computeJointAngleDeg({ x: 0, y: 0 }, { x: 0, y: 1 }, { x: 1, y: 1 })).toBeCloseTo(90, 3);
  });
});

describe('computeFrameMetrics', () => {
  it('右傾き＋外向傾ありのポーズから内傾角・アンギュレーション・肩傾きを正しく算出する', () => {
    const pose = buildSyntheticPose({
      lowerTiltDeg: 30,
      upperTiltDeg: 14,
      shoulderTiltDeg: 5,
    });
    const frame = computeFrameMetrics(pose, 1.25, 'rear');

    expect(frame.detected).toBe(true);
    expect(frame.timeSec).toBe(1.25);
    // 足首→肩の全体内傾角は 14°〜30° の間
    expect(frame.bodyInclinationDeg).toBeGreaterThan(20);
    expect(frame.bodyInclinationDeg).toBeLessThan(26);
    // 下半身(30°) - 上半身(14°) = 16° の外向傾
    expect(frame.angulationDeg).toBeCloseTo(16, 0);
    expect(frame.shoulderTiltDeg).toBeCloseTo(5, 0);
    expect(frame.leftKneeFlexionDeg).toBeGreaterThan(100);
    expect(frame.rightKneeFlexionDeg).toBeGreaterThan(100);
    expect((frame.leftKneeFlexionDeg + frame.rightKneeFlexionDeg) * 0.5).toBeCloseTo(
      frame.kneeFlexionDeg,
      0,
    );
  });

  it('正面撮り（front）では内傾角の左右符号がスキーヤー本人基準へ反転する', () => {
    const pose = buildSyntheticPose({ lowerTiltDeg: 28, upperTiltDeg: 14 });
    const rearFrame = computeFrameMetrics(pose, 1.0, 'rear');
    const frontFrame = computeFrameMetrics(pose, 1.0, 'front');
    expect(rearFrame.bodyInclinationDeg).toBeGreaterThan(0);
    expect(frontFrame.bodyInclinationDeg).toBeCloseTo(-rearFrame.bodyInclinationDeg, 1);
  });

  it('信頼度が低いランドマークは未検出として扱う', () => {
    const pose = buildSyntheticPose({ lowerTiltDeg: 20, upperTiltDeg: 10, visibility: 0.1 });
    const frame = computeFrameMetrics(pose, 0.5);
    expect(frame.detected).toBe(false);
    expect(frame.landmarks).toBeNull();
  });
});

describe('detectTurns & summarizeRun', () => {
  it('正弦波状の左右ターン時系列から左右ターンを正確に検出し高対称性スコアを返す', () => {
    const fps = 12;
    const totalSec = 6;
    const frames = [];

    for (let i = 0; i <= fps * totalSec; i += 1) {
      const t = i / fps;
      // 周期3秒（1.5秒右ターン → 1.5秒左ターン × 2回 = 計4ターン）
      const wave = Math.sin((2 * Math.PI * t) / 3);
      const lowerTilt = wave * 32;
      const upperTilt = wave * 16;
      frames.push(
        computeFrameMetrics(
          buildSyntheticPose({
            lowerTiltDeg: lowerTilt,
            upperTiltDeg: upperTilt,
            shoulderTiltDeg: 4,
            kneeOffsetX: 0.04,
          }),
          t,
          'rear',
        ),
      );
    }

    const turns = detectTurns(frames);
    expect(turns.length).toBe(4);
    expect(turns.map((t) => t.direction)).toEqual(['right', 'left', 'right', 'left']);

    const summary = summarizeRun(frames, turns);
    expect(summary.leftTurnCount).toBe(2);
    expect(summary.rightTurnCount).toBe(2);
    expect(summary.symmetryScore).toBeGreaterThanOrEqual(90);
    expect(summary.overallScore).toBeGreaterThanOrEqual(75);
  });

  it('左右非対称・内倒傾向のランに対して具体的な改善コーチングを生成する', () => {
    const fps = 10;
    const frames = [];

    // 右ターンは深く(34°)、左ターンは浅い(14°)、外向傾ほぼなし
    for (let i = 0; i <= 40; i += 1) {
      const t = i / fps;
      const isRight = t < 2.0;
      const phase = isRight ? Math.sin((Math.PI * t) / 2) : -Math.sin((Math.PI * (t - 2)) / 2);
      const tilt = isRight ? phase * 34 : phase * 14;
      frames.push(
        computeFrameMetrics(
          buildSyntheticPose({
            lowerTiltDeg: tilt,
            upperTiltDeg: tilt, // 外向傾 0°（内倒）
            shoulderTiltDeg: 18,
            kneeOffsetX: 0, // 棒立ち
          }),
          t,
        ),
      );
    }

    const turns = detectTurns(frames);
    const summary = summarizeRun(frames, turns);
    const coaching = generateCoachingFeedback(summary);

    expect(turns.length).toBe(2);
    expect(coaching.some((c) => c.category === '左右バランス' && c.severity === 'focus')).toBe(true);
    expect(coaching.some((c) => c.category === '外向傾・角付け' && c.severity === 'focus')).toBe(true);
    expect(coaching.some((c) => c.category === '基本ポジション' && c.severity === 'focus')).toBe(true);
  });
});
