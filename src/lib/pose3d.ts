/**
 * 2D 骨格の時系列から 3D 姿勢を推定するための前処理・後処理と、3D 姿勢の編集・計測ユーティリティ。
 *
 * 3D 化には MotionAGFormer-XS（Human3.6M 学習、17関節、27フレーム窓）を使う。推論そのものは
 * `poseLifter.ts`（Web Worker 経由）が担当し、このファイルは ONNX Runtime や three.js に依存しない
 * 純粋関数だけを置く（vitest で検証できるようにするため）。
 *
 * 処理の流れ:
 *   1. `buildLiftSequence`: 解析結果（33点ランドマーク、不定間隔）を H36M 17関節へ変換し、
 *      LIFT_TARGET_FPS の等間隔列へ補間し、人物中心・身長基準で正規化する。
 *   2. `planLiftWindows` / `mergeWindowOutputs`: 27フレーム窓へ分割して推論し、重なりを三角重みで合成する。
 *   3. `correctShinDepth`: 正面・追い撮りで立ちすぎて出る脛の前傾を、2D での脛の縮み方から補正する。
 *   4. `buildPoseTrack`: 骨の長さをラン全体の中央値で固定した表示用 3D 骨格列（メートル、y 上向き）へ変換する。
 *   5. `rotateSubtree` / `computePose3DMetrics`: 3D タブでの関節ドラッグと、3D 角度の計算（角度は現在画面に表示していない）。
 *
 * 座標系:
 *   - モデル入出力はカメラ座標（x 右、y 下、z 奥）。
 *   - 表示用 `PoseTrack` は (x, -y, -z) へ変換した y 上向きの右手系。three.js の既定カメラ（+z から原点を見る）で
 *     元動画と同じ向きに見える。
 */

import type { FrameMetrics } from '../types';

/** Human3.6M 17関節のインデックス（MotionAGFormer / MotionBERT と同じ並び）。 */
export const H36M = {
  PELVIS: 0,
  R_HIP: 1,
  R_KNEE: 2,
  R_ANKLE: 3,
  L_HIP: 4,
  L_KNEE: 5,
  L_ANKLE: 6,
  SPINE: 7,
  THORAX: 8,
  NECK: 9,
  HEAD: 10,
  L_SHOULDER: 11,
  L_ELBOW: 12,
  L_WRIST: 13,
  R_SHOULDER: 14,
  R_ELBOW: 15,
  R_WRIST: 16,
} as const;

export const H36M_JOINT_COUNT = 17;

/** 各関節の親関節（骨格木）。骨盤（0）が根。 */
export const H36M_PARENTS: readonly number[] = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 8, 11, 12, 8, 14, 15];

/** UI 表示用の関節名。 */
export const H36M_JOINT_LABELS: readonly string[] = [
  '骨盤',
  '右股関節',
  '右膝',
  '右足首',
  '左股関節',
  '左膝',
  '左足首',
  '背骨',
  '胸',
  '首',
  '頭',
  '左肩',
  '左肘',
  '左手首',
  '右肩',
  '右肘',
  '右手首',
];

/** 左右で対になる関節（同じ位置同士が対）。骨の長さを左右対称にする時に使う。 */
const PAIRED_LEFT = [4, 5, 6, 11, 12, 13];
const PAIRED_RIGHT = [1, 2, 3, 14, 15, 16];

/** モデルが一度に受け取るフレーム数（MotionAGFormer-XS の学習設定）。 */
export const LIFT_WINDOW_FRAMES = 27;

/**
 * 推論前に補間する等間隔フレームレート（fps）。
 * 学習データ（Human3.6M）は 50fps だが、計算量を半分に抑えるため 25fps とした。合成スキー動作での
 * 検証（2026-12-12）では 12fps 入力の P-MPJPE 48mm に対し 25fps で 32mm、50fps で 27mm だった。
 */
export const LIFT_TARGET_FPS = 25;

/**
 * 正規化後の人物の高さ（関節の上下範囲、正規化スクリーン座標の単位）。
 * Human3.6M の学習データは画面幅で正規化された座標を使い、スキー動画の小さく写る人物とは縮尺が大きく違う。
 * 合成データで 0.4〜0.7 を比較し、誤差が最小だった 0.6〜0.7 の中間値を採用した。
 */
const TARGET_BODY_HEIGHT = 0.65;

/** 正規化スケールの基準にする人物高さの移動中央値の窓（秒）。人物がカメラに近づく・遠ざかる変化に追従させる。 */
const BODY_HEIGHT_MEDIAN_WINDOW_SEC = 1.0;

/** これより長く骨格が途切れた区間は補間せず欠損扱いにする（秒）。 */
const MAX_INTERPOLATION_GAP_SEC = 0.5;

/** 重なり窓の送り幅（フレーム）。窓の 2/3 ずつ進め、境界の不連続を三角重みで合成して消す。 */
const WINDOW_STRIDE = 18;

/** 表示用骨格のスケール基準: 大腿＋下腿の長さ（メートル、成人の平均的な値）。 */
const DISPLAY_LEG_LENGTH_M = 0.88;

/** 33点ランドマーク（MediaPipe 番号）から COCO 17点への対応。`topDownPose.ts` の HALPE26_TO_MP33 の逆引き。 */
const COCO17_FROM_MP33 = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];

/** 1フレーム分の 2D 関節（ピクセル座標）と信頼度。 */
interface Joints2D {
  /** 長さ 17*2（x, y の交互）。 */
  xy: Float32Array;
  /** 長さ 17。 */
  score: Float32Array;
}

/** モデル入力用に整えた等間隔シーケンス。 */
export interface LiftSequence {
  /** 先頭フレームの時刻（秒、動画先頭基準）。 */
  startSec: number;
  /** フレームレート（fps）。 */
  fps: number;
  /** フレーム数。 */
  length: number;
  /** モデル入力 [length, 17, 3]（x, y は正規化座標、3番目は信頼度）。 */
  input: Float32Array;
  /** 各フレームの骨格が有効か（補間できない欠損区間は 0）。 */
  valid: Uint8Array;
}

/** 表示・編集用の 3D 骨格列。 */
export interface PoseTrack {
  startSec: number;
  fps: number;
  length: number;
  /** [length, 17, 3]（メートル、骨盤原点、y 上向き、z 手前向き）。 */
  positions: Float32Array;
  valid: Uint8Array;
  /** 各関節から親への骨の長さ（メートル、根は 0）。左右は平均して対称にしてある。 */
  boneLengths: Float32Array;
}

/** 3D 骨格から計算する角度（度）。 */
export interface Pose3DMetrics {
  leftKneeDeg: number;
  rightKneeDeg: number;
  leftHipDeg: number;
  rightHipDeg: number;
  /** 骨盤→胸ベクトルと鉛直（+y）の角度。 */
  trunkLeanDeg: number;
  /** 水平面に投影した肩ラインと腰ラインのなす角（外向・上下半身のねじれ）。 */
  counterRotationDeg: number;
}

export type Vec3 = [number, number, number];

/**
 * 33点ランドマーク（0〜1 正規化）を COCO 17点の手順で H36M 17関節（ピクセル座標）へ変換する。
 *
 * MotionAGFormer 公式デモ（MHFormer 由来の `coco_h36m`）と同じ式で頭頂・胸・背骨を推定する。
 * 学習時の 2D 入力（Stacked Hourglass）の関節定義に近づけるため、頭頂は目と鼻の位置から外挿する。
 *
 * @returns ランドマークが無い場合は null。
 */
export function landmarksToH36m2D(
  landmarks: FrameMetrics['landmarks'],
  videoWidth: number,
  videoHeight: number,
): Joints2D | null {
  if (!landmarks || landmarks.length < 29) return null;
  const cx = new Float32Array(17);
  const cy = new Float32Array(17);
  const cs = new Float32Array(17);
  for (let i = 0; i < 17; i += 1) {
    const p = landmarks[COCO17_FROM_MP33[i]];
    cx[i] = p.x * videoWidth;
    cy[i] = p.y * videoHeight;
    cs[i] = p.visibility ?? 0;
  }
  const mean = (arr: Float32Array, idx: number[]) => idx.reduce((s, i) => s + arr[i], 0) / idx.length;

  const xy = new Float32Array(34);
  const score = new Float32Array(17);
  const set = (j: number, x: number, y: number) => {
    xy[j * 2] = x;
    xy[j * 2 + 1] = y;
  };

  // 1. COCO の関節をそのまま対応付ける（H36M の 1=右股関節、4=左股関節）
  const direct: Array<[number, number]> = [
    [9, 0],
    [11, 5],
    [14, 6],
    [12, 7],
    [15, 8],
    [13, 9],
    [16, 10],
    [4, 11],
    [1, 12],
    [5, 13],
    [2, 14],
    [6, 15],
    [3, 16],
  ];
  for (const [h, c] of direct) {
    set(h, cx[c], cy[c]);
    score[h] = cs[c];
  }

  // 2. COCO に無い頭頂・胸・骨盤・背骨を推定する
  const shoulderX = mean(cx, [5, 6]);
  const shoulderY = mean(cy, [5, 6]);
  const eyeY = mean(cy, [1, 2]);
  set(H36M.HEAD, mean(cx, [1, 2, 3, 4]), cy[1] + cy[2] - cy[0]);
  set(H36M.THORAX, shoulderX + (cx[0] - shoulderX) / 3, shoulderY + (cy[0] - shoulderY) / 3);
  set(H36M.PELVIS, mean(cx, [11, 12]), mean(cy, [11, 12]));
  set(H36M.SPINE, mean(cx, [5, 6, 11, 12]), mean(cy, [5, 6, 11, 12]));

  // 3. 公式デモの微調整: 首は肩寄りへ、背骨は左右にやや誇張、胸は目と鼻の差だけ上へ
  xy[H36M.NECK * 2] -= (xy[H36M.NECK * 2] - shoulderX) / 4;
  xy[H36M.NECK * 2 + 1] -= (xy[H36M.NECK * 2 + 1] - shoulderY) / 4;
  const pelvisThoraxMidX = (xy[H36M.PELVIS * 2] + xy[H36M.THORAX * 2]) / 2;
  xy[H36M.SPINE * 2] += 2 * (xy[H36M.SPINE * 2] - pelvisThoraxMidX);
  xy[H36M.THORAX * 2 + 1] -= ((eyeY - cy[0]) * 2) / 3;

  score[H36M.PELVIS] = mean(cs, [11, 12]);
  score[H36M.THORAX] = mean(cs, [5, 6]);
  score[H36M.SPINE] = (score[H36M.PELVIS] + score[H36M.THORAX]) / 2;
  score[H36M.HEAD] = mean(cs, [1, 2, 3, 4]);
  return { xy, score };
}

/** ソート済み配列の中央値。 */
function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * 解析結果のフレーム列から、モデル入力用の等間隔・正規化シーケンスを作る。
 *
 * - 有効フレーム（detected かつ landmarks あり）だけを使い、LIFT_TARGET_FPS の時刻へ線形補間する。
 * - 前後の有効フレームが MAX_INTERPOLATION_GAP_SEC より離れた時刻は valid=0 とし、近い方の値で埋める
 *   （モデルの時間窓を途切れさせないため。表示側では欠損として扱う）。
 * - 各フレームを骨盤中心へ平行移動し、人物高さの移動中央値が TARGET_BODY_HEIGHT になるよう拡大縮小する。
 *
 * @returns 有効フレームが2未満の場合は null。
 */
export function buildLiftSequence(
  frames: FrameMetrics[],
  videoSize: { width: number; height: number },
  fps = LIFT_TARGET_FPS,
): LiftSequence | null {
  // 1. 有効フレームを H36M 2D へ変換する
  const samples: Array<{ t: number; joints: Joints2D }> = [];
  for (const f of frames) {
    if (!f.detected) continue;
    const joints = landmarksToH36m2D(f.landmarks, videoSize.width, videoSize.height);
    if (joints) samples.push({ t: f.timeSec, joints });
  }
  if (samples.length < 2) return null;
  samples.sort((a, b) => a.t - b.t);

  // 2. 等間隔時刻へ補間する
  const startSec = samples[0].t;
  const endSec = samples[samples.length - 1].t;
  const length = Math.max(1, Math.floor((endSec - startSec) * fps) + 1);
  const xy = new Float32Array(length * 34);
  const score = new Float32Array(length * 17);
  const valid = new Uint8Array(length);
  let k = 0;
  for (let i = 0; i < length; i += 1) {
    const t = startSec + i / fps;
    while (k < samples.length - 2 && samples[k + 1].t < t) k += 1;
    const a = samples[k];
    const b = samples[Math.min(k + 1, samples.length - 1)];
    const span = b.t - a.t;
    const w = span > 1e-6 ? Math.min(1, Math.max(0, (t - a.t) / span)) : 0;
    valid[i] = span <= MAX_INTERPOLATION_GAP_SEC ? 1 : 0;
    // 欠損区間は線形補間せず近い側の値で埋め、見かけ上もっともらしい架空の動きを作らない
    const wa = valid[i] ? 1 - w : w < 0.5 ? 1 : 0;
    const wb = 1 - wa;
    for (let j = 0; j < 34; j += 1) xy[i * 34 + j] = a.joints.xy[j] * wa + b.joints.xy[j] * wb;
    for (let j = 0; j < 17; j += 1) score[i * 17 + j] = a.joints.score[j] * wa + b.joints.score[j] * wb;
  }

  // 3. フレームごとの人物高さ（関節の上下範囲、ピクセル）
  const heights = new Float32Array(length);
  for (let i = 0; i < length; i += 1) {
    let minY = Infinity;
    let maxY = -Infinity;
    for (let j = 0; j < 17; j += 1) {
      const y = xy[i * 34 + j * 2 + 1];
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    heights[i] = Math.max(1, maxY - minY);
  }

  // 4. 骨盤中心・身長基準で正規化する（スケールは移動中央値で時間方向に安定させる）
  const halfWin = Math.max(1, Math.round((BODY_HEIGHT_MEDIAN_WINDOW_SEC * fps) / 2));
  const input = new Float32Array(length * 17 * 3);
  for (let i = 0; i < length; i += 1) {
    const local: number[] = [];
    for (let m = Math.max(0, i - halfWin); m <= Math.min(length - 1, i + halfWin); m += 1) {
      if (valid[m]) local.push(heights[m]);
    }
    const bodyHeight = local.length ? median(local) : heights[i];
    const s = TARGET_BODY_HEIGHT / bodyHeight;
    const rootX = xy[i * 34 + H36M.PELVIS * 2];
    const rootY = xy[i * 34 + H36M.PELVIS * 2 + 1];
    for (let j = 0; j < 17; j += 1) {
      const o = (i * 17 + j) * 3;
      input[o] = (xy[i * 34 + j * 2] - rootX) * s;
      input[o + 1] = (xy[i * 34 + j * 2 + 1] - rootY) * s;
      input[o + 2] = score[i * 17 + j];
    }
  }
  return { startSec, fps, length, input, valid };
}

/**
 * シーケンス長に対する推論窓の開始位置を返す。窓は WINDOW_STRIDE ずつ重ね、最後の窓は末尾に揃える。
 * length が窓より短い場合は [0] だけを返す（`extractWindow` が端の値で埋める）。
 */
export function planLiftWindows(length: number, windowFrames = LIFT_WINDOW_FRAMES): number[] {
  if (length <= windowFrames) return [0];
  const starts: number[] = [];
  for (let s = 0; s + windowFrames <= length; s += WINDOW_STRIDE) starts.push(s);
  const last = length - windowFrames;
  if (starts[starts.length - 1] !== last) starts.push(last);
  return starts;
}

/**
 * シーケンスから1窓分 [windowFrames, 17, 3] を切り出す。範囲外は端のフレームを複製して埋める。
 */
export function extractWindow(
  seq: Pick<LiftSequence, 'input' | 'length'>,
  start: number,
  windowFrames = LIFT_WINDOW_FRAMES,
): Float32Array {
  const frameSize = 17 * 3;
  const out = new Float32Array(windowFrames * frameSize);
  for (let i = 0; i < windowFrames; i += 1) {
    const src = Math.min(seq.length - 1, start + i);
    out.set(seq.input.subarray(src * frameSize, (src + 1) * frameSize), i * frameSize);
  }
  return out;
}

/**
 * 窓ごとの推論結果を三角重み（窓の中央ほど重い）で合成し、[length, 17, 3] の配列にする。
 * 窓の端は時間的な文脈が片側しかなく精度が落ちるため、中央の推定を優先する。
 */
export function mergeWindowOutputs(
  length: number,
  starts: number[],
  outputs: Float32Array[],
  windowFrames = LIFT_WINDOW_FRAMES,
): Float32Array {
  const frameSize = 17 * 3;
  const sum = new Float32Array(length * frameSize);
  const weight = new Float32Array(length);
  starts.forEach((start, w) => {
    const out = outputs[w];
    for (let i = 0; i < windowFrames; i += 1) {
      const dst = start + i;
      if (dst >= length) break;
      const wt = Math.min(i + 1, windowFrames - i);
      weight[dst] += wt;
      for (let c = 0; c < frameSize; c += 1) sum[dst * frameSize + c] += out[i * frameSize + c] * wt;
    }
  });
  for (let i = 0; i < length; i += 1) {
    const inv = weight[i] > 0 ? 1 / weight[i] : 0;
    for (let c = 0; c < frameSize; c += 1) sum[i * frameSize + c] *= inv;
  }
  return sum;
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}
function norm(v: Vec3): number {
  return Math.hypot(v[0], v[1], v[2]);
}
function readJoint(arr: Float32Array, frame: number, joint: number): Vec3 {
  const o = (frame * 17 + joint) * 3;
  return [arr[o], arr[o + 1], arr[o + 2]];
}

/** 脛の補正（正面撮り）で使う、標準的な「脛 ÷ 腿」の長さ比（H36M の関節間距離の比）。 */
const SHIN_TO_THIGH_RATIO = 0.985;
/**
 * 脛の補正: 2D の長さ比に掛ける控えめ係数（正面撮り / 追い撮り）。1 より大きいほど脛を立て気味（前傾を小さめ）に推定する。
 * 検出のぶれや体型差で前傾を過大に見積もると、腿（モデルの値）の前傾と合わせて膝が曲がりすぎて見え、
 * 後傾・棒立ちの滑りも上手そうに見えてしまうため。合成スキー動作（上手・中間・後傾・棒立ち・内傾で左右非対称、
 * 検出ノイズ 1.5%）で膝角の平均誤差が最小になり、かつ曲がりすぎが大きく残らない値を採用した
 * （1.06 だと中間の姿勢で膝が約 12° 曲がりすぎ、正面 1.14 / 追い撮り 1.10 でも後傾・棒立ちで 10〜17° 曲がりすぎていた）。
 * 腿にも同じ補正を入れる案は、膝角の誤差が減らないか増えたため採用していない。
 */
const SHIN_RATIO_MARGIN_FRONT = 1.2;
const SHIN_RATIO_MARGIN_REAR = 1.14;
/** 脛の補正（追い撮り）: 体幅との比の較正で、脛がもっとも立ったコマでも残る前傾（度）。スキーブーツの前傾角の目安。 */
const SHIN_MIN_LEAN_DEG = 15;
/** 脛の補正: 2D の長さを時間方向に中央値で均す片側コマ数（25fps で ±0.08 秒）。 */
const SHIN_SMOOTH_HALF = 2;
/** 脛の補正（追い撮り）: 体幅の移動最大値をとる片側コマ数（25fps で ±1 秒）。ターン中のヨーで体幅が縮むのを避ける。 */
const BODY_WIDTH_MAX_HALF = 25;
/**
 * 脛の補正: 補正量（脛の画像面成分の比）と体の向きを時間方向に平均する片側コマ数（25fps で ±0.24 秒）。
 * コマごとに独立に計算すると 2D 検出のぶれがそのまま脛の角度に出て、再生時に脛が前後にぶらつくため
 * （合成検証でコマ間の変化が 1.3°→2.7〜4.3°/コマ に増えていた。平均後は 1.1〜1.2°/コマ で正解の 1.25° と同程度）。
 */
const SHIN_TEMPORAL_HALF = 6;
/**
 * 脛の補正: 両脚の脛の前後の傾き（奥行き成分）を、両脚の平均へ寄せる割合（0: 脚ごと、1: 両脚で共通）。
 * 内傾したターンでは内脚が股関節で深く曲がって 2D で縮んで映るため、脚ごとに計算すると内脚の脛だけ大きく傾き、
 * 左右の脛が大きくずれて見えていた（スキーブーツを履いた両脚の脛の前後の傾きは揃いやすい）。
 * 横方向の開き（ハの字など）は 2D のまま残るので、揃っていない滑りが揃って見えることはない。
 * 合成検証（脛は平行で腿だけ左右非対称）で、左右の脛前傾差が 脚ごと 5.8° → 0.8 で 1.5°（正解 3.9°、モデルのみ 14.9°）。
 */
const SHIN_SHARE_BETWEEN_LEGS = 0.8;

/** 有効コマだけで ±half コマの平均をとる（無効コマは元の値のまま）。 */
function movingMean(values: Float64Array, valid: Uint8Array, half: number): Float64Array {
  const out = Float64Array.from(values);
  for (let i = 0; i < values.length; i += 1) {
    if (!valid[i]) continue;
    let sum = 0;
    let n = 0;
    for (let m = Math.max(0, i - half); m <= Math.min(values.length - 1, i + half); m += 1) {
      if (valid[m]) {
        sum += values[m];
        n += 1;
      }
    }
    out[i] = sum / n;
  }
  return out;
}

function dist2D(a: Float32Array, frame: number, j: number, k: number): number {
  const oa = (frame * 17 + j) * 3;
  const ob = (frame * 17 + k) * 3;
  return Math.hypot(a[oa] - a[ob], a[oa + 1] - a[ob + 1]);
}

/** 有効コマだけで ±half コマの中央値をとる（無効コマは元の値のまま）。 */
function movingMedian(values: Float32Array, valid: Uint8Array, half: number): Float32Array {
  const out = Float32Array.from(values);
  for (let i = 0; i < values.length; i += 1) {
    if (!valid[i]) continue;
    const w: number[] = [];
    for (let m = Math.max(0, i - half); m <= Math.min(values.length - 1, i + half); m += 1) if (valid[m]) w.push(values[m]);
    out[i] = median(w);
  }
  return out;
}

/**
 * 正面撮り・追い撮りで、3D 化モデルが脛を立てすぎる（上手な人の前傾した脛が棒立ちに近く出る）のを、
 * 2D 映像での脛の見かけの縮み方から補正する。脛（膝→足首）の向きだけを直し、長さと他の骨は変えない。
 *
 * 背景: 正面・背面から撮ると脛の前後の傾きはカメラの奥行き方向になり、モデルは平均的な姿勢へ寄せてしまう
 * （合成スキー動作で、上手な姿勢の脛が約 25° 立って出た）。一方、脛が奥行き方向へ傾くほど 2D では短く映るので、
 * 長さの基準があれば傾きの大きさを計算できる。
 *   - 正面寄り: 同じ脚の腿の 2D 長さを基準にする（腿の奥行き成分はモデルの値を使う）。縮尺が要らない。
 *     腿はモデルの値のままなので、脛を前傾させすぎると膝が曲がりすぎる。控えめ係数で脛は立て気味に見積もる。
 *   - 背面寄り: 腰幅＋肩幅（正対していれば縮まない）を基準にし、脛がもっとも立ったコマを SHIN_MIN_LEAN_DEG とみなして較正する。
 *   - 真横寄り: 前後の傾きは 2D にそのまま映り、モデルも正確なので補正しない（向きに応じて滑らかに効きを弱める）。
 * 前後の向き（符号）は「膝が足首より体の前方」とする。スキーブーツを履いていれば脛は必ず前傾するため。
 * 大きさは 2D の縮みだけから決めるので、脛が立った滑りは立ったまま表示される（上手な姿勢に寄せる補正ではない）。
 * 補正量と向きは時間方向に平均し、2D 検出のぶれで脛が前後にぶらつかないようにする。
 * 脛の前後の傾きは両脚の平均へ寄せ（SHIN_SHARE_BETWEEN_LEGS）、内脚の脛だけが大きく傾くのを防ぐ。
 *
 * @param raw モデル出力 [length, 17, 3]（カメラ座標、y 下・z 奥）。変更しない。
 * @param input モデルへの 2D 入力 [length, 17, 3]（正規化座標 x, y と信頼度）。
 * @returns 脛を補正したモデル出力の複製。
 */
export function correctShinDepth(raw: Float32Array, input: Float32Array, valid: Uint8Array, length: number): Float32Array {
  const out = Float32Array.from(raw);
  if (length === 0) return out;

  // 体幅（腰幅＋肩幅、2D）の移動最大値
  const width = new Float32Array(length);
  for (let i = 0; i < length; i += 1) {
    width[i] = dist2D(input, i, H36M.L_HIP, H36M.R_HIP) + dist2D(input, i, H36M.L_SHOULDER, H36M.R_SHOULDER);
  }
  const widthMax = new Float32Array(length);
  for (let i = 0; i < length; i += 1) {
    let mx = 0;
    for (let m = Math.max(0, i - BODY_WIDTH_MAX_HALF); m <= Math.min(length - 1, i + BODY_WIDTH_MAX_HALF); m += 1) {
      if (valid[m] && width[m] > mx) mx = width[m];
    }
    widthMax[i] = mx;
  }

  // 体の向き: -1 でカメラへ正対（正面撮り）、+1 で背中を向ける（追い撮り）。
  // 前方（水平）= 右腰→左腰 × 上向き (0,-1,0) = (lr.z, 0, -lr.x) の z 成分を、時間方向に平均して使う
  const facingRaw = new Float64Array(length);
  for (let i = 0; i < length; i += 1) {
    const lr = sub(readJoint(raw, i, H36M.L_HIP), readJoint(raw, i, H36M.R_HIP));
    const fn = Math.hypot(lr[2], lr[0]);
    facingRaw[i] = fn > 1e-9 ? -lr[0] / fn : 0;
  }
  const facing = movingMean(facingRaw, valid, SHIN_TEMPORAL_HALF);

  const legs = [
    [H36M.R_HIP, H36M.R_KNEE, H36M.R_ANKLE],
    [H36M.L_HIP, H36M.L_KNEE, H36M.L_ANKLE],
  ] as const;
  /** 脚ごとの「脛の画像面成分の比」（時間平均後）。 */
  const legRatios: Float64Array[] = [];
  for (const [hip, knee, ankle] of legs) {
    const shin2D = new Float32Array(length);
    const thigh2D = new Float32Array(length);
    for (let i = 0; i < length; i += 1) {
      shin2D[i] = dist2D(input, i, knee, ankle);
      thigh2D[i] = dist2D(input, i, hip, knee);
    }
    const shin = movingMedian(shin2D, valid, SHIN_SMOOTH_HALF);
    const thigh = movingMedian(thigh2D, valid, SHIN_SMOOTH_HALF);

    // 追い撮り用の較正: 脛 ÷ 体幅 の上位 5% を「脛がもっとも立ったコマ」とみなす
    const ratios: number[] = [];
    for (let i = 0; i < length; i += 1) if (valid[i] && widthMax[i] > 0) ratios.push(shin[i] / widthMax[i]);
    ratios.sort((x, y) => x - y);
    const p95 = ratios.length ? ratios[Math.floor(0.95 * (ratios.length - 1))] : 0;
    const shinPerWidth = p95 / Math.cos((SHIN_MIN_LEAN_DEG * Math.PI) / 180);

    // 1. コマごとの「脛の画像面成分の比」r（1 で脛が画像面内＝前後に傾いていない）
    const inPlane = new Float64Array(length).fill(1);
    for (let i = 0; i < length; i += 1) {
      if (!valid[i]) continue;
      let ratio = 1;
      if (facing[i] < 0) {
        const t = sub(readJoint(raw, i, knee), readJoint(raw, i, hip));
        const tLen = norm(t);
        if (tLen > 1e-9 && thigh[i] > 1e-9) {
          const thighInPlane = Math.sqrt(Math.max(0, 1 - (t[2] / tLen) ** 2));
          ratio = ((shin[i] / thigh[i]) * thighInPlane) / SHIN_TO_THIGH_RATIO;
        }
      } else if (shinPerWidth > 0 && widthMax[i] > 0) {
        ratio = shin[i] / (shinPerWidth * widthMax[i]);
      }
      inPlane[i] = Math.min(1, ratio * (facing[i] < 0 ? SHIN_RATIO_MARGIN_FRONT : SHIN_RATIO_MARGIN_REAR));
    }
    // 2. 時間方向に平均してぶれを抑える
    legRatios.push(movingMean(inPlane, valid, SHIN_TEMPORAL_HALF));
  }

  // 3. 脛の奥行き成分を両脚の平均へ寄せる
  const depths = legRatios.map((r) => r.map((x) => Math.sqrt(Math.max(0, 1 - x * x))));
  legs.forEach(([, knee, ankle], legIdx) => {
    for (let i = 0; i < length; i += 1) {
      if (!valid[i]) continue;
      const weight = Math.min(1, Math.max(0, (Math.abs(facing[i]) - 0.5) / 0.3));
      if (weight <= 0) continue;
      const kn = readJoint(raw, i, knee);
      const v = sub(readJoint(raw, i, ankle), kn);
      const len = norm(v);
      const xyLen = Math.hypot(v[0], v[1]);
      if (len < 1e-9 || xyLen < 1e-9) continue;
      const mean = (depths[0][i] + depths[1][i]) / 2;
      const depth = (1 - SHIN_SHARE_BETWEEN_LEGS) * depths[legIdx][i] + SHIN_SHARE_BETWEEN_LEGS * mean;
      const inPlaneLen = Math.sqrt(Math.max(0, 1 - depth * depth));
      // 膝が足首より前方 → 正面撮りでは足首が奥（+z）、追い撮りでは手前（-z）
      const sign = facing[i] < 0 ? 1 : -1;
      const corrected: Vec3 = [(v[0] / xyLen) * len * inPlaneLen, (v[1] / xyLen) * len * inPlaneLen, sign * len * depth];
      const o = (i * 17 + ankle) * 3;
      for (let c = 0; c < 3; c += 1) out[o + c] = kn[c] + (1 - weight) * v[c] + weight * corrected[c];
    }
  });
  return out;
}

/**
 * モデル出力（カメラ座標・正規化単位）から表示用の `PoseTrack` を作る。
 *
 * 推定された骨の長さはフレームごとに揺れ、人形が伸び縮みして見えるため、有効フレームの中央値で
 * 骨の長さを固定し（左右は平均）、各骨の向きだけをモデル出力から採用して骨盤から組み立て直す。
 */
export function buildPoseTrack(seq: Pick<LiftSequence, 'startSec' | 'fps' | 'length' | 'valid'>, raw: Float32Array): PoseTrack {
  const { length } = seq;

  // 1. 骨の長さの中央値（左右対称化）
  const rawLengths = new Float32Array(17);
  for (let j = 1; j < 17; j += 1) {
    const ls: number[] = [];
    for (let i = 0; i < length; i += 1) {
      if (!seq.valid[i]) continue;
      ls.push(norm(sub(readJoint(raw, i, j), readJoint(raw, i, H36M_PARENTS[j]))));
    }
    rawLengths[j] = median(ls);
  }
  for (let k = 0; k < PAIRED_LEFT.length; k += 1) {
    const avg = (rawLengths[PAIRED_LEFT[k]] + rawLengths[PAIRED_RIGHT[k]]) / 2;
    rawLengths[PAIRED_LEFT[k]] = avg;
    rawLengths[PAIRED_RIGHT[k]] = avg;
  }

  // 2. メートル換算（大腿＋下腿を DISPLAY_LEG_LENGTH_M に合わせる）
  const leg = rawLengths[H36M.R_KNEE] + rawLengths[H36M.R_ANKLE];
  const toMeters = leg > 1e-6 ? DISPLAY_LEG_LENGTH_M / leg : 1;
  const boneLengths = rawLengths.map((l) => l * toMeters);

  // 3. 骨の向きだけを使って骨盤から組み立て、表示座標（y 上、z 手前）へ変換する
  const positions = new Float32Array(length * 51);
  for (let i = 0; i < length; i += 1) {
    for (let j = 1; j < 17; j += 1) {
      const p = H36M_PARENTS[j];
      const d = sub(readJoint(raw, i, j), readJoint(raw, i, p));
      const n = norm(d) || 1;
      const o = (i * 17 + j) * 3;
      const po = (i * 17 + p) * 3;
      positions[o] = positions[po] + (d[0] / n) * boneLengths[j];
      positions[o + 1] = positions[po + 1] - (d[1] / n) * boneLengths[j];
      positions[o + 2] = positions[po + 2] - (d[2] / n) * boneLengths[j];
    }
  }
  return {
    startSec: seq.startSec,
    fps: seq.fps,
    length,
    positions,
    valid: seq.valid,
    boneLengths: Float32Array.from(boneLengths),
  };
}

/** トラック末尾フレームの時刻（秒）を返す。 */
export function getPoseTrackEndSec(track: Pick<PoseTrack, 'startSec' | 'fps' | 'length'>): number {
  return track.startSec + Math.max(0, track.length - 1) / track.fps;
}

/**
 * 指定時刻に最も近いフレーム番号を返す。トラック範囲外は null。
 * 端は半フレーム分だけ許容する（解析範囲の先頭・末尾のコマを選んだ時に表示が消えないように）。
 */
export function frameIndexAtTime(track: Pick<PoseTrack, 'startSec' | 'fps' | 'length'>, timeSec: number): number | null {
  const idx = Math.round((timeSec - track.startSec) * track.fps);
  if (idx < 0 || idx >= track.length) return null;
  return idx;
}

/** トラックから1フレーム分の関節位置 [17][3] を取り出す。 */
export function getPoseAt(track: PoseTrack, index: number): Vec3[] {
  return Array.from({ length: 17 }, (_, j) => readJoint(track.positions, index, j));
}

/**
 * 任意の時刻（秒）における 3D 姿勢を補間して返す。
 *
 * 25fps のトラックを 0.25x / 0.5x でスロー再生・動画書き出し・比較再生する際、
 * 最近傍コマの切り替えだけではカクついて見えるため、前後コマの骨の向きを線形補間して
 * `track.boneLengths` の長さで骨盤から組み立て直す（単純な座標補間だと回転中に骨が縮むため）。
 *
 * @param track 表示用 3D トラック。
 * @param timeSec 取得したい時刻（秒）。トラック範囲外（端の半フレーム許容外）や欠損区間では null。
 * @param edits コマ番号ごとの手動編集姿勢（指定時は元のコマ姿勢より優先する）。
 */
export function samplePoseAtTime(
  track: PoseTrack,
  timeSec: number,
  edits?: ReadonlyMap<number, Vec3[]>,
): Vec3[] | null {
  if (track.length === 0) return null;
  const exact = (timeSec - track.startSec) * track.fps;
  if (exact < -0.5 || exact > track.length - 0.5) return null;

  const clamped = Math.max(0, Math.min(track.length - 1, exact));
  const idx0 = Math.floor(clamped);
  const idx1 = Math.min(track.length - 1, idx0 + 1);
  const alpha = clamped - idx0;

  const resolveAt = (i: number): Vec3[] | null =>
    edits?.get(i) ?? (track.valid[i] ? getPoseAt(track, i) : null);

  const p0 = resolveAt(idx0);
  if (alpha <= 1e-6 || idx0 === idx1) return p0;
  const p1 = resolveAt(idx1);
  if (!p0 || !p1) {
    return alpha < 0.5 ? p0 : p1;
  }

  const out: Vec3[] = Array.from({ length: H36M_JOINT_COUNT }, () => [0, 0, 0]);
  out[0] = [
    p0[0][0] + (p1[0][0] - p0[0][0]) * alpha,
    p0[0][1] + (p1[0][1] - p0[0][1]) * alpha,
    p0[0][2] + (p1[0][2] - p0[0][2]) * alpha,
  ];
  for (let j = 1; j < H36M_JOINT_COUNT; j += 1) {
    const parent = H36M_PARENTS[j];
    const d0 = sub(p0[j], p0[parent]);
    const d1 = sub(p1[j], p1[parent]);
    const dx = d0[0] + (d1[0] - d0[0]) * alpha;
    const dy = d0[1] + (d1[1] - d0[1]) * alpha;
    const dz = d0[2] + (d1[2] - d0[2]) * alpha;
    const len = Math.hypot(dx, dy, dz);
    const boneLen = track.boneLengths[j];
    if (len > 1e-6) {
      const s = boneLen / len;
      out[j] = [out[parent][0] + dx * s, out[parent][1] + dy * s, out[parent][2] + dz * s];
    } else {
      // 万一 2 コマ間で骨がちょうど真逆を向いて打ち消し合った場合は近い側の向きを維持する
      const fallback = alpha < 0.5 ? d0 : d1;
      const fLen = Math.hypot(fallback[0], fallback[1], fallback[2]) || 1;
      const s = boneLen / fLen;
      out[j] = [
        out[parent][0] + fallback[0] * s,
        out[parent][1] + fallback[1] * s,
        out[parent][2] + fallback[2] * s,
      ];
    }
  }
  return out;
}

/** 関節 joint とその子孫（骨格木の下流）を返す。 */
export function getSubtree(joint: number): number[] {
  const result = [joint];
  for (let i = 0; i < result.length; i += 1) {
    H36M_PARENTS.forEach((p, child) => {
      if (p === result[i]) result.push(child);
    });
  }
  return result;
}

/**
 * 関節 joint を親関節まわりに回転させ、骨の向きを targetDir へ向ける。子孫関節も同じ回転で動かす。
 * 骨の長さは変わらない。ロドリゲスの回転公式で、現在の骨の向きから targetDir への最小回転を求める。
 *
 * @param pose 関節位置 [17][3]。変更せず新しい配列を返す。
 * @param joint 動かす関節（骨盤など親が無い関節は不可）。
 * @param targetDir 親から見た新しい向き（長さは問わない）。
 */
export function rotateSubtree(pose: Vec3[], joint: number, targetDir: Vec3): Vec3[] {
  const parent = H36M_PARENTS[joint];
  if (parent < 0) return pose;
  const pivot = pose[parent];
  const cur = sub(pose[joint], pivot);
  const a = normalize(cur);
  const b = normalize(targetDir);
  if (!a || !b) return pose;
  const axis: Vec3 = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const sin = norm(axis);
  const cos = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  if (sin < 1e-9) {
    // 平行（回転不要）または真逆（回転軸が一意に決まらない）の場合は動かさない
    return pose;
  }
  const k: Vec3 = [axis[0] / sin, axis[1] / sin, axis[2] / sin];
  const rotate = (v: Vec3): Vec3 => {
    const kv = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
    const cx: Vec3 = [k[1] * v[2] - k[2] * v[1], k[2] * v[0] - k[0] * v[2], k[0] * v[1] - k[1] * v[0]];
    return [
      v[0] * cos + cx[0] * sin + k[0] * kv * (1 - cos),
      v[1] * cos + cx[1] * sin + k[1] * kv * (1 - cos),
      v[2] * cos + cx[2] * sin + k[2] * kv * (1 - cos),
    ];
  };
  const next = pose.map((p) => [...p] as Vec3);
  for (const j of getSubtree(joint)) {
    const r = rotate(sub(pose[j], pivot));
    next[j] = [pivot[0] + r[0], pivot[1] + r[1], pivot[2] + r[2]];
  }
  return next;
}

function normalize(v: Vec3): Vec3 | null {
  const n = norm(v);
  return n > 1e-9 ? [v[0] / n, v[1] / n, v[2] / n] : null;
}

function angleDeg(a: Vec3, b: Vec3): number {
  const na = norm(a);
  const nb = norm(b);
  if (na < 1e-9 || nb < 1e-9) return 0;
  const c = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (na * nb);
  return (Math.acos(Math.min(1, Math.max(-1, c))) * 180) / Math.PI;
}

/** 3 点 a-b-c の ∠abc（度、180 が一直線）。 */
function jointAngleDeg(a: Vec3, b: Vec3, c: Vec3): number {
  return angleDeg(sub(a, b), sub(c, b));
}

/**
 * 表示座標の 3D 骨格から角度指標を計算する。鉛直は表示座標の +y（元動画の画面上方向）とみなすため、
 * カメラが傾いている・斜面を撮っている場合の前傾角は参考値になる。
 */
export function computePose3DMetrics(pose: Vec3[]): Pose3DMetrics {
  const hipLine = sub(pose[H36M.L_HIP], pose[H36M.R_HIP]);
  const shoulderLine = sub(pose[H36M.L_SHOULDER], pose[H36M.R_SHOULDER]);
  const yaw = (v: Vec3) => Math.atan2(v[2], v[0]);
  let twist = ((yaw(shoulderLine) - yaw(hipLine)) * 180) / Math.PI;
  twist = ((twist + 540) % 360) - 180;
  return {
    leftKneeDeg: jointAngleDeg(pose[H36M.L_HIP], pose[H36M.L_KNEE], pose[H36M.L_ANKLE]),
    rightKneeDeg: jointAngleDeg(pose[H36M.R_HIP], pose[H36M.R_KNEE], pose[H36M.R_ANKLE]),
    leftHipDeg: jointAngleDeg(pose[H36M.L_SHOULDER], pose[H36M.L_HIP], pose[H36M.L_KNEE]),
    rightHipDeg: jointAngleDeg(pose[H36M.R_SHOULDER], pose[H36M.R_HIP], pose[H36M.R_KNEE]),
    trunkLeanDeg: angleDeg(sub(pose[H36M.THORAX], pose[H36M.PELVIS]), [0, 1, 0]),
    counterRotationDeg: Math.abs(twist),
  };
}
