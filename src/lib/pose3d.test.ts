/**
 * pose3d モジュールの単体テスト。
 *
 * 2D→3D 変換モデルの前処理（関節の対応付け・等間隔補間・正規化・窓分割）と、
 * 表示用 3D 骨格の組み立て・関節ドラッグ・角度計算を、合成データで検証する。
 * モデル推論そのものは含まない（ONNX の精度検証は scripts/export-lifter-onnx.py 側で行う）。
 */

import { describe, expect, it } from 'vitest';
import type { FrameMetrics, LandmarkPoint } from '../types';
import {
  H36M,
  H36M_PARENTS,
  LIFT_WINDOW_FRAMES,
  buildLiftSequence,
  buildPoseTrack,
  correctShinDepth,
  computePose3DMetrics,
  extractWindow,
  frameIndexAtTime,
  getPoseAt,
  landmarksToH36m2D,
  mergeWindowOutputs,
  planLiftWindows,
  rotateSubtree,
  samplePoseAtTime,
  type Vec3,
} from './pose3d';

const VIDEO = { width: 1920, height: 1080 };

/** 立った人物の 33点ランドマーク（正規化座標）。dx で全体を横に動かす。 */
function standingLandmarks(dx = 0): LandmarkPoint[] {
  const lm: LandmarkPoint[] = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0, visibility: 0 }));
  const set = (i: number, x: number, y: number) => {
    lm[i] = { x: x + dx, y, z: 0, visibility: 0.9 };
  };
  set(0, 0.5, 0.2); // nose
  set(2, 0.49, 0.19);
  set(5, 0.51, 0.19);
  set(7, 0.48, 0.2);
  set(8, 0.52, 0.2);
  set(11, 0.47, 0.3);
  set(12, 0.53, 0.3);
  set(13, 0.46, 0.4);
  set(14, 0.54, 0.4);
  set(15, 0.46, 0.5);
  set(16, 0.54, 0.5);
  set(23, 0.48, 0.5);
  set(24, 0.52, 0.5);
  set(25, 0.48, 0.65);
  set(26, 0.52, 0.65);
  set(27, 0.48, 0.8);
  set(28, 0.52, 0.8);
  return lm;
}

function frame(timeSec: number, landmarks: LandmarkPoint[] | null): FrameMetrics {
  return {
    timeSec,
    confidence: 0.9,
    detected: Boolean(landmarks),
    bodyInclinationDeg: 0,
    angulationDeg: 0,
    shoulderTiltDeg: 0,
    kneeFlexionDeg: 180,
    leftKneeFlexionDeg: 180,
    rightKneeFlexionDeg: 180,
    hipCenter: null,
    landmarks,
  };
}

function dist(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

describe('landmarksToH36m2D', () => {
  it('右股関節は H36M の1番、骨盤は左右の股関節の中点になる', () => {
    const j = landmarksToH36m2D(standingLandmarks(), VIDEO.width, VIDEO.height)!;
    expect(j.xy[H36M.R_HIP * 2]).toBeCloseTo(0.52 * VIDEO.width, 3);
    expect(j.xy[H36M.L_HIP * 2]).toBeCloseTo(0.48 * VIDEO.width, 3);
    expect(j.xy[H36M.PELVIS * 2]).toBeCloseTo(0.5 * VIDEO.width, 3);
    expect(j.xy[H36M.PELVIS * 2 + 1]).toBeCloseTo(0.5 * VIDEO.height, 3);
    // 頭頂は鼻より上（画像の y は下向き）
    expect(j.xy[H36M.HEAD * 2 + 1]).toBeLessThan(0.2 * VIDEO.height);
  });

  it('ランドマークが無ければ null', () => {
    expect(landmarksToH36m2D(null, VIDEO.width, VIDEO.height)).toBeNull();
  });
});

describe('buildLiftSequence', () => {
  it('12fps の入力を 25fps へ補間し、骨盤中心・一定の身長に正規化する', () => {
    const frames = Array.from({ length: 25 }, (_, i) => frame(i / 12, standingLandmarks(i * 0.002)));
    const seq = buildLiftSequence(frames, VIDEO)!;
    expect(seq.fps).toBe(25);
    expect(seq.length).toBe(Math.floor(2 * 25) + 1);
    let minY = Infinity;
    let maxY = -Infinity;
    for (let j = 0; j < 17; j += 1) {
      const y = seq.input[j * 3 + 1];
      minY = Math.min(minY, y);
      maxY = Math.max(maxY, y);
    }
    expect(seq.input[H36M.PELVIS * 3]).toBeCloseTo(0, 6);
    expect(maxY - minY).toBeCloseTo(0.65, 2);
    expect(Array.from(seq.valid).every((v) => v === 1)).toBe(true);
  });

  it('0.5秒を超える欠損区間は valid=0 になる', () => {
    const frames = [
      ...Array.from({ length: 6 }, (_, i) => frame(i / 12, standingLandmarks())),
      ...Array.from({ length: 10 }, (_, i) => frame((6 + i) / 12, null)),
      ...Array.from({ length: 6 }, (_, i) => frame((16 + i) / 12, standingLandmarks())),
    ];
    const seq = buildLiftSequence(frames, VIDEO)!;
    const mid = Math.round((10 / 12 - seq.startSec) * seq.fps);
    expect(seq.valid[mid]).toBe(0);
    expect(seq.valid[0]).toBe(1);
    expect(seq.valid[seq.length - 1]).toBe(1);
  });

  it('有効フレームが2未満なら null', () => {
    expect(buildLiftSequence([frame(0, standingLandmarks()), frame(0.1, null)], VIDEO)).toBeNull();
  });
});

describe('窓分割と合成', () => {
  it('窓は末尾まで覆い、短い列は1窓になる', () => {
    expect(planLiftWindows(10)).toEqual([0]);
    const starts = planLiftWindows(100);
    expect(starts[0]).toBe(0);
    expect(starts[starts.length - 1] + LIFT_WINDOW_FRAMES).toBe(100);
  });

  it('短い列の窓は末尾フレームの複製で埋める', () => {
    const input = new Float32Array(2 * 51);
    input[51] = 7;
    const win = extractWindow({ input, length: 2 }, 0);
    expect(win[51]).toBe(7);
    expect(win[(LIFT_WINDOW_FRAMES - 1) * 51]).toBe(7);
  });

  it('全窓が同じ値なら合成結果も同じ値', () => {
    const length = 60;
    const starts = planLiftWindows(length);
    const outs = starts.map(() => new Float32Array(LIFT_WINDOW_FRAMES * 51).fill(0.25));
    const merged = mergeWindowOutputs(length, starts, outs);
    expect(Array.from(merged).every((v) => Math.abs(v - 0.25) < 1e-6)).toBe(true);
  });
});

/** モデル出力を模した T 字立ちのカメラ座標（y 下向き）。scale でフレームごとに骨の長さを揺らす。 */
function rawStanding(scale: number): Float32Array {
  const p: Vec3[] = Array.from({ length: 17 }, () => [0, 0, 0]);
  p[H36M.R_HIP] = [0.1, 0, 0];
  p[H36M.R_KNEE] = [0.1, 0.4, 0];
  p[H36M.R_ANKLE] = [0.1, 0.8, 0];
  p[H36M.L_HIP] = [-0.1, 0, 0];
  p[H36M.L_KNEE] = [-0.1, 0.4, 0];
  p[H36M.L_ANKLE] = [-0.1, 0.8, 0];
  p[H36M.SPINE] = [0, -0.2, 0];
  p[H36M.THORAX] = [0, -0.45, 0];
  p[H36M.NECK] = [0, -0.55, 0];
  p[H36M.HEAD] = [0, -0.65, 0];
  p[H36M.L_SHOULDER] = [-0.15, -0.45, 0];
  p[H36M.L_ELBOW] = [-0.4, -0.45, 0];
  p[H36M.L_WRIST] = [-0.6, -0.45, 0];
  p[H36M.R_SHOULDER] = [0.15, -0.45, 0];
  p[H36M.R_ELBOW] = [0.4, -0.45, 0];
  p[H36M.R_WRIST] = [0.6, -0.45, 0];
  return Float32Array.from(p.flat().map((v) => v * scale));
}

describe('buildPoseTrack', () => {
  const scales = [0.9, 1.0, 1.1, 1.0, 0.95];
  const raw = new Float32Array(scales.length * 51);
  scales.forEach((s, i) => raw.set(rawStanding(s), i * 51));
  const track = buildPoseTrack({ startSec: 1, fps: 25, length: scales.length, valid: new Uint8Array(scales.length).fill(1) }, raw);

  it('骨の長さを全フレームで固定し、脚の長さを 0.88m に揃える', () => {
    expect(track.boneLengths[H36M.R_KNEE] + track.boneLengths[H36M.R_ANKLE]).toBeCloseTo(0.88, 5);
    for (let i = 0; i < track.length; i += 1) {
      const pose = getPoseAt(track, i);
      expect(dist(pose[H36M.L_KNEE], pose[H36M.L_HIP])).toBeCloseTo(track.boneLengths[H36M.L_KNEE], 5);
    }
  });

  it('表示座標は y 上向き（頭が骨盤より上）', () => {
    const pose = getPoseAt(track, 0);
    expect(pose[H36M.HEAD][1]).toBeGreaterThan(0);
    expect(pose[H36M.R_ANKLE][1]).toBeLessThan(0);
  });

  it('時刻からコマ番号を引き、範囲外は null', () => {
    expect(frameIndexAtTime(track, 1)).toBe(0);
    expect(frameIndexAtTime(track, 1 + 2 / 25)).toBe(2);
    expect(frameIndexAtTime(track, 0.5)).toBeNull();
    expect(frameIndexAtTime(track, 5)).toBeNull();
  });

  it('伸びた脚の膝角度は 180°、ねじれは 0°', () => {
    const m = computePose3DMetrics(getPoseAt(track, 0));
    expect(m.leftKneeDeg).toBeCloseTo(180, 3);
    expect(m.rightKneeDeg).toBeCloseTo(180, 3);
    expect(m.trunkLeanDeg).toBeCloseTo(0, 3);
    expect(m.counterRotationDeg).toBeCloseTo(0, 3);
  });
});

describe('rotateSubtree', () => {
  const track = buildPoseTrack({ startSec: 0, fps: 25, length: 1, valid: Uint8Array.of(1) }, rawStanding(1));
  const pose = getPoseAt(track, 0);

  it('膝を前へ動かすと、骨の長さを保ったまま足首もついてくる', () => {
    const next = rotateSubtree(pose, H36M.L_KNEE, [0, -1, 1]);
    const hip = pose[H36M.L_HIP];
    const knee = next[H36M.L_KNEE];
    const len = track.boneLengths[H36M.L_KNEE];
    expect(dist(knee, hip)).toBeCloseTo(len, 5);
    expect((knee[2] - hip[2]) / len).toBeCloseTo(Math.SQRT1_2, 5);
    expect(dist(next[H36M.L_ANKLE], knee)).toBeCloseTo(track.boneLengths[H36M.L_ANKLE], 5);
    expect(next[H36M.L_ANKLE][2]).toBeGreaterThan(0);
    // 反対の脚や上半身は動かない
    expect(next[H36M.R_KNEE]).toEqual(pose[H36M.R_KNEE]);
    expect(next[H36M.HEAD]).toEqual(pose[H36M.HEAD]);
  });

  it('膝を曲げると膝角度が小さくなる', () => {
    const bent = rotateSubtree(pose, H36M.L_ANKLE, [0, -1, -1]);
    expect(computePose3DMetrics(bent).leftKneeDeg).toBeCloseTo(135, 3);
  });

  it('根（骨盤）は動かせない', () => {
    expect(rotateSubtree(pose, H36M.PELVIS, [1, 0, 0])).toBe(pose);
    expect(H36M_PARENTS[H36M.PELVIS]).toBe(-1);
  });
});

describe('samplePoseAtTime', () => {
  const raw = new Float32Array(2 * 51);
  raw.set(rawStanding(1), 0);
  raw.set(rawStanding(1), 51);
  const track = buildPoseTrack({ startSec: 2, fps: 25, length: 2, valid: Uint8Array.of(1, 1) }, raw);
  const base0 = getPoseAt(track, 0);
  const rotated1 = rotateSubtree(getPoseAt(track, 1), H36M.L_KNEE, [0, 0, 1]);
  const edits = new Map<number, Vec3[]>([[1, rotated1]]);

  it('コマの中間時刻でも全ての骨の長さを保ったまま滑らかに補間する', () => {
    const mid = samplePoseAtTime(track, 2 + 0.5 / 25, edits)!;
    expect(mid).not.toBeNull();
    for (let j = 1; j < 17; j += 1) {
      const parent = H36M_PARENTS[j];
      expect(dist(mid[j], mid[parent])).toBeCloseTo(track.boneLengths[j], 5);
    }
    // 左膝は下向き（base0）と前向き（rotated1）のちょうど45度中間になる
    const hip = mid[H36M.L_HIP];
    const knee = mid[H36M.L_KNEE];
    expect(knee[2] - hip[2]).toBeGreaterThan(0.1);
    expect(knee[1] - hip[1]).toBeLessThan(-0.1);
    // 編集していない先頭コマ時刻では base0 と一致する
    expect(samplePoseAtTime(track, 2, edits)).toEqual(base0);
  });

  it('範囲外や欠損フレームは null を返す', () => {
    expect(samplePoseAtTime(track, 1.5)).toBeNull();
    expect(samplePoseAtTime(track, 3.0)).toBeNull();
    const invalidTrack = { ...track, valid: Uint8Array.of(0, 0) };
    expect(samplePoseAtTime(invalidTrack, 2 + 0.3 / 25)).toBeNull();
  });
});

describe('correctShinDepth', () => {
  /**
   * 脚だけの簡単な姿勢を n コマ並べる。腿は鉛直、モデル出力の脛も鉛直（奥行き 0）だが、
   * 2D 入力の脛は shin2D の長さに縮んで映っている（＝本当は奥行き方向へ傾いている）状況を作る。
   * hipsAlongZ: true なら左右の腰がカメラの奥行き方向に並ぶ（真横撮り）。
   */
  function legScene(n: number, shin2D: number, hipsAlongZ: boolean) {
    const raw = new Float32Array(n * 51);
    const input = new Float32Array(n * 51);
    const set = (arr: Float32Array, i: number, j: number, v: [number, number, number]) => arr.set(v, (i * 17 + j) * 3);
    for (let i = 0; i < n; i += 1) {
      const rHip: [number, number, number] = hipsAlongZ ? [0, 0, -0.1] : [-0.1, 0, 0];
      const lHip: [number, number, number] = hipsAlongZ ? [0, 0, 0.1] : [0.1, 0, 0];
      for (const [hip, knee, ankle, base] of [
        [1, 2, 3, rHip],
        [4, 5, 6, lHip],
      ] as const) {
        set(raw, i, hip, base);
        set(raw, i, knee, [base[0], 0.45, base[2]]);
        set(raw, i, ankle, [base[0], 0.89, base[2]]);
        set(input, i, hip, [base[0], 0, 1]);
        set(input, i, knee, [base[0], 0.45, 1]);
        set(input, i, ankle, [base[0], 0.45 + shin2D, 1]);
      }
      set(input, i, 11, [0.16, -0.48, 1]);
      set(input, i, 14, [-0.16, -0.48, 1]);
    }
    return { raw, input, valid: new Uint8Array(n).fill(1) };
  }
  /** 右脚の脛の、鉛直からの傾き（度）と足首の奥行き方向の向き。 */
  function shinLean(out: Float32Array) {
    const k = [out[2 * 3], out[2 * 3 + 1], out[2 * 3 + 2]];
    const a = [out[3 * 3], out[3 * 3 + 1], out[3 * 3 + 2]];
    const v = [a[0] - k[0], a[1] - k[1], a[2] - k[2]];
    return { leanDeg: (Math.atan2(Math.abs(v[2]), v[1]) * 180) / Math.PI, depthSign: Math.sign(v[2]), len: Math.hypot(v[0], v[1], v[2]) };
  }

  it('正面撮りで 2D の脛が縮んでいれば、その分だけ前傾させる（膝が手前・足首が奥）', () => {
    // 2D の脛 / 腿 の比が「35° 前傾」に相当するよう作る（正面撮りの控えめ係数 1.2 と脛/腿の比 0.985 を織り込む）
    const shin2D = (0.45 * 0.985 * Math.cos((35 * Math.PI) / 180)) / 1.2;
    const { raw, input, valid } = legScene(30, shin2D, false);
    const res = shinLean(correctShinDepth(raw, input, valid, 30));
    expect(res.leanDeg).toBeCloseTo(35, 0);
    expect(res.depthSign).toBe(1);
    expect(res.len).toBeCloseTo(0.44, 5);
  });

  it('正面撮りで 2D の脛が縮んでいなければ（脛が立っていれば）立ったままにする', () => {
    const { raw, input, valid } = legScene(30, 0.45 * 0.985, false);
    expect(shinLean(correctShinDepth(raw, input, valid, 30)).leanDeg).toBeLessThan(1);
  });

  it('2D の脛の長さがコマごとにぶれても、補正後の脛の傾きは前後にぶらつかない', () => {
    const n = 60;
    const base = (0.45 * 0.985 * Math.cos((30 * Math.PI) / 180)) / 1.2;
    const { raw, input, valid } = legScene(n, base, false);
    // 足首の 2D 位置だけを、検出のぶれを模して ±4% ずつ交互にずらす
    for (let i = 0; i < n; i += 1) {
      for (const [knee, ankle] of [
        [2, 3],
        [5, 6],
      ]) {
        const ko = (i * 17 + knee) * 3 + 1;
        const ao = (i * 17 + ankle) * 3 + 1;
        input[ao] = input[ko] + base * (i % 2 === 0 ? 1.04 : 0.96);
      }
    }
    const out = correctShinDepth(raw, input, valid, n);
    const leans: number[] = [];
    for (let i = 0; i < n; i += 1) leans.push(shinLean(out.subarray(i * 51, i * 51 + 51)).leanDeg);
    // 端（平均の窓が片側だけになるコマ）を除き、隣のコマとの差が 1° 未満
    for (let i = 8; i < n - 8; i += 1) expect(Math.abs(leans[i] - leans[i - 1])).toBeLessThan(1);
    expect(leans[n / 2]).toBeGreaterThan(20);
  });

  it('片脚だけ 2D で縮んで映っても、左右の脛の前後の傾きは大きくずれない', () => {
    const n = 30;
    const { raw, input, valid } = legScene(n, 0.3, false);
    // 左脚（4,5,6）だけ脛を短く映す（内傾ターンで内脚が縮んで見える状況）
    for (let i = 0; i < n; i += 1) {
      input[(i * 17 + 6) * 3 + 1] = input[(i * 17 + 5) * 3 + 1] + 0.2;
    }
    const out = correctShinDepth(raw, input, valid, n);
    const leanOf = (knee: number, ankle: number) => {
      const k = (15 * 17 + knee) * 3;
      const a = (15 * 17 + ankle) * 3;
      return (Math.atan2(Math.abs(out[a + 2] - out[k + 2]), out[a + 1] - out[k + 1]) * 180) / Math.PI;
    };
    const right = leanOf(2, 3);
    const left = leanOf(5, 6);
    expect(left).toBeGreaterThan(right);
    // 脚ごとに計算すると 30° 以上ずれる条件だが、両脚の平均へ寄せるので 10° 未満に収まる
    expect(left - right).toBeLessThan(10);
  });

  it('真横撮りでは補正しない', () => {
    const { raw, input, valid } = legScene(30, 0.2, true);
    const out = correctShinDepth(raw, input, valid, 30);
    expect(Array.from(out)).toEqual(Array.from(raw));
  });
});
