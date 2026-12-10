/**
 * スキー滑走フォームの幾何指標算出・ターン自動検出・コーチング生成ロジック。
 *
 * ブラウザ DOM や MediaPipe ランタイムに依存しない純粋関数として構成し、
 * Vitest による決定的な単体テストを可能にしている。
 *
 * 座標系の前提:
 *   MediaPipe 正規化画像座標（左上原点、x は右向き正、y は下向き正）。
 */

import type {
  CameraViewAngle,
  CoachingItem,
  FrameMetrics,
  LandmarkPoint,
  RunSummary,
  TurnDirection,
  TurnSegment,
} from '../types';

/** MediaPipe Pose 33関節のインデックス定数（必要な主要関節のみ定義）。 */
export const POSE_INDEX = {
  LEFT_SHOULDER: 11,
  RIGHT_SHOULDER: 12,
  LEFT_HIP: 23,
  RIGHT_HIP: 24,
  LEFT_KNEE: 25,
  RIGHT_KNEE: 26,
  LEFT_ANKLE: 27,
  RIGHT_ANKLE: 28,
} as const;

/** 単一関節を有効とみなす最低 visibility。雪煙で片足首が一時的に薄れる場面でも欠損させないため 0.25 とする。 */
const MIN_LANDMARK_VISIBILITY = 0.25;

/** 主要8関節の平均信頼度の下限。誤検出枠の低信頼フレーム全体を除外する。 */
const MIN_AVG_CORE_CONFIDENCE = 0.35;

/** ターンとして認定する最小内傾角（度）。直滑降の微小な揺れを除外するため 8° を下限とする。 */
const MIN_TURN_PEAK_INCLINATION_DEG = 8;

/** ターンとして認定する最小継続時間（秒）。ノイズによる瞬間的な符号反転を除外する。 */
const MIN_TURN_DURATION_SEC = 0.45;

/** 符号反転（切り返し）判定時のヒステリシス閾値（度）。 */
const TURN_HYSTERESIS_DEG = 4;

/** 2点の平均（中点）を求める。 */
function midpoint(a: LandmarkPoint, b: LandmarkPoint): { x: number; y: number } {
  return { x: (a.x + b.x) * 0.5, y: (a.y + b.y) * 0.5 };
}

/** 3点 A-B-C がなす角 ∠ABC を度数法（0〜180°）で計算する。 */
export function computeJointAngleDeg(
  a: { x: number; y: number },
  b: { x: number; y: number },
  c: { x: number; y: number },
): number {
  const bax = a.x - b.x;
  const bay = a.y - b.y;
  const bcx = c.x - b.x;
  const bcy = c.y - b.y;
  const normBA = Math.hypot(bax, bay);
  const normBC = Math.hypot(bcx, bcy);
  if (normBA < 1e-6 || normBC < 1e-6) {
    return 180;
  }
  const cosTheta = Math.max(-1, Math.min(1, (bax * bcx + bay * bcy) / (normBA * normBC)));
  return (Math.acos(cosTheta) * 180) / Math.PI;
}

/**
 * 2次元ベクトル (dx, dy) が鉛直上向き (0, -1) からどれだけ傾いているかを符号付き角度（度）で返す。
 * 右傾きを正、左傾きを負とする。
 */
function angleFromVerticalDeg(dx: number, dy: number): number {
  // 画像座標では上向きが -y なので、-dy を基準軸にとる
  return (Math.atan2(dx, -dy) * 180) / Math.PI;
}

/**
 * 1フレーム分の33関節ランドマークからスキーフォーム指標を算出する。
 *
 * @param landmarks MediaPipe / RTMPose / ViTPose の33点配列（未検出時は null または空配列）
 * @param timeSec 動画内のタイムスタンプ（秒）
 * @param cameraView 撮影視点（`front`: 正面撮り、`rear`: 追い撮り）
 * @returns 算出済み FrameMetrics。主要関節が欠損している場合は detected=false を返す。
 */
export function computeFrameMetrics(
  landmarks: LandmarkPoint[] | null | undefined,
  timeSec: number,
  cameraView: CameraViewAngle = 'front',
): FrameMetrics {
  if (!landmarks || landmarks.length <= POSE_INDEX.RIGHT_ANKLE) {
    return createEmptyFrame(timeSec);
  }

  const ls = landmarks[POSE_INDEX.LEFT_SHOULDER];
  const rs = landmarks[POSE_INDEX.RIGHT_SHOULDER];
  const lh = landmarks[POSE_INDEX.LEFT_HIP];
  const rh = landmarks[POSE_INDEX.RIGHT_HIP];
  const lk = landmarks[POSE_INDEX.LEFT_KNEE];
  const rk = landmarks[POSE_INDEX.RIGHT_KNEE];
  const la = landmarks[POSE_INDEX.LEFT_ANKLE];
  const ra = landmarks[POSE_INDEX.RIGHT_ANKLE];

  const keyPoints = [ls, rs, lh, rh, lk, rk, la, ra];
  const visibilities = keyPoints.map((p) => p.visibility ?? 1);
  const avgConfidence = visibilities.reduce((sum, v) => sum + v, 0) / visibilities.length;

  // 肩・腰・足首のいずれかが極端に低信頼、または全体平均が低ければ未検出扱いとする
  const coreVisible =
    avgConfidence >= MIN_AVG_CORE_CONFIDENCE &&
    [ls, rs, lh, rh, la, ra].every((p) => (p.visibility ?? 1) >= MIN_LANDMARK_VISIBILITY);
  if (!coreVisible) {
    return createEmptyFrame(timeSec, avgConfidence);
  }

  const shoulderMid = midpoint(ls, rs);
  const hipMid = midpoint(lh, rh);
  const ankleMid = midpoint(la, ra);

  // 1. 体全体の内傾角（足首中点 → 肩中点と鉛直軸の角度。正面撮りではスキーヤー本人の左右ターンに合わせて符号反転する）
  const viewSign = cameraView === 'front' ? -1 : 1;
  const bodyInclinationDeg =
    viewSign * angleFromVerticalDeg(shoulderMid.x - ankleMid.x, shoulderMid.y - ankleMid.y);

  // 2. 外向傾・アンギュレーション（下半身軸と上半身軸の傾き差の絶対値）
  const lowerBodyAngle = angleFromVerticalDeg(hipMid.x - ankleMid.x, hipMid.y - ankleMid.y);
  const upperBodyAngle = angleFromVerticalDeg(shoulderMid.x - hipMid.x, shoulderMid.y - hipMid.y);
  const angulationDeg = Math.abs(lowerBodyAngle - upperBodyAngle);

  // 3. 肩ラインの水平からの傾き（絶対値、0°〜90° に正規化）
  const shoulderDx = rs.x - ls.x;
  const shoulderDy = rs.y - ls.y;
  let shoulderTiltDeg = Math.abs((Math.atan2(shoulderDy, shoulderDx) * 180) / Math.PI);
  if (shoulderTiltDeg > 90) {
    shoulderTiltDeg = 180 - shoulderTiltDeg;
  }

  // 4. 左右膝の屈曲角度（左右個別＋平均）
  const leftKneeDeg = computeJointAngleDeg(lh, lk, la);
  const rightKneeDeg = computeJointAngleDeg(rh, rk, ra);
  const kneeFlexionDeg = (leftKneeDeg + rightKneeDeg) * 0.5;

  return {
    timeSec: round3(timeSec),
    confidence: round2(avgConfidence),
    detected: true,
    bodyInclinationDeg: round1(bodyInclinationDeg),
    angulationDeg: round1(angulationDeg),
    shoulderTiltDeg: round1(shoulderTiltDeg),
    kneeFlexionDeg: round1(kneeFlexionDeg),
    leftKneeFlexionDeg: round1(leftKneeDeg),
    rightKneeFlexionDeg: round1(rightKneeDeg),
    hipCenter: { x: round4(hipMid.x), y: round4(hipMid.y) },
    landmarks: landmarks.map((p) => ({
      x: round4(p.x),
      y: round4(p.y),
      z: round4(p.z),
      visibility: p.visibility !== undefined ? round2(p.visibility) : undefined,
    })),
  };
}

/** 未検出フレーム用の既定オブジェクトを生成する。 */
function createEmptyFrame(timeSec: number, confidence = 0): FrameMetrics {
  return {
    timeSec: round3(timeSec),
    confidence: round2(confidence),
    detected: false,
    bodyInclinationDeg: 0,
    angulationDeg: 0,
    shoulderTiltDeg: 0,
    kneeFlexionDeg: 180,
    leftKneeFlexionDeg: 180,
    rightKneeFlexionDeg: 180,
    hipCenter: null,
    landmarks: null,
  };
}

/**
 * 数値配列に対して中心移動平均を適用する（ノイズ除去用）。
 *
 * @param values 元データ配列
 * @param radius 片側の窓幅（例: radius=2 なら最大5点平均）
 */
export function smoothSeries(values: number[], radius = 2): number[] {
  if (values.length === 0 || radius <= 0) {
    return [...values];
  }
  return values.map((_, idx) => {
    const start = Math.max(0, idx - radius);
    const end = Math.min(values.length - 1, idx + radius);
    let sum = 0;
    for (let i = start; i <= end; i += 1) {
      sum += values[i];
    }
    return sum / (end - start + 1);
  });
}

/**
 * フレーム時系列から左右のターン区間を自動検出する。
 *
 * アルゴリズム:
 *   1. 有効フレームの符号付き内傾角を移動平均で平滑化する。
 *   2. ヒステリシス付き状態機械で「左傾き区間」「右傾き区間」へ分割する。
 *   3. 継続時間とピーク内傾角の最小条件を満たす区間だけをターンとして確定する。
 *
 * @param frames 時系列昇順のフレーム解析データ
 * @returns 検出されたターン配列
 */
export function detectTurns(frames: FrameMetrics[]): TurnSegment[] {
  const validFrames = frames.filter((f) => f.detected);
  if (validFrames.length < 4) {
    return [];
  }

  const smoothed = smoothSeries(
    validFrames.map((f) => f.bodyInclinationDeg),
    2,
  );

  // ヒステリシス付きで左右の状態区間を抽出する
  const rawSegments: Array<{ direction: TurnDirection; startIdx: number; endIdx: number }> = [];
  let currentDir: TurnDirection | null = null;
  let segmentStart = 0;

  for (let i = 0; i < smoothed.length; i += 1) {
    const val = smoothed[i];
    let nextDir: TurnDirection | null = currentDir;

    if (val >= TURN_HYSTERESIS_DEG) {
      nextDir = 'right';
    } else if (val <= -TURN_HYSTERESIS_DEG) {
      nextDir = 'left';
    }

    if (nextDir !== currentDir) {
      if (currentDir !== null && i - 1 > segmentStart) {
        rawSegments.push({ direction: currentDir, startIdx: segmentStart, endIdx: i - 1 });
      }
      currentDir = nextDir;
      segmentStart = i;
    }
  }
  if (currentDir !== null && smoothed.length - 1 > segmentStart) {
    rawSegments.push({
      direction: currentDir,
      startIdx: segmentStart,
      endIdx: smoothed.length - 1,
    });
  }

  // 各区間を集計し、最小条件を満たすものだけ採用する
  const turns: TurnSegment[] = [];
  for (const seg of rawSegments) {
    const slice = validFrames.slice(seg.startIdx, seg.endIdx + 1);
    const startSec = slice[0].timeSec;
    const endSec = slice[slice.length - 1].timeSec;
    const durationSec = endSec - startSec;
    if (durationSec < MIN_TURN_DURATION_SEC) {
      continue;
    }

    let maxInclinationDeg = 0;
    let peakSec = startSec;
    let sumAngulation = 0;
    let sumShoulder = 0;
    let minKneeAngleDeg = 180;
    let minLeftKneeAngleDeg = 180;
    let minRightKneeAngleDeg = 180;

    for (const frame of slice) {
      const absInc = Math.abs(frame.bodyInclinationDeg);
      if (absInc > maxInclinationDeg) {
        maxInclinationDeg = absInc;
        peakSec = frame.timeSec;
      }
      sumAngulation += frame.angulationDeg;
      sumShoulder += frame.shoulderTiltDeg;
      if (frame.kneeFlexionDeg < minKneeAngleDeg) {
        minKneeAngleDeg = frame.kneeFlexionDeg;
      }
      if (frame.leftKneeFlexionDeg < minLeftKneeAngleDeg) {
        minLeftKneeAngleDeg = frame.leftKneeFlexionDeg;
      }
      if (frame.rightKneeFlexionDeg < minRightKneeAngleDeg) {
        minRightKneeAngleDeg = frame.rightKneeFlexionDeg;
      }
    }

    if (maxInclinationDeg < MIN_TURN_PEAK_INCLINATION_DEG) {
      continue;
    }

    turns.push({
      id: turns.length + 1,
      direction: seg.direction,
      startSec: round2(startSec),
      peakSec: round2(peakSec),
      endSec: round2(endSec),
      durationSec: round2(durationSec),
      maxInclinationDeg: round1(maxInclinationDeg),
      avgAngulationDeg: round1(sumAngulation / slice.length),
      avgShoulderTiltDeg: round1(sumShoulder / slice.length),
      minKneeAngleDeg: round1(minKneeAngleDeg),
      minLeftKneeAngleDeg: round1(minLeftKneeAngleDeg),
      minRightKneeAngleDeg: round1(minRightKneeAngleDeg),
    });
  }

  return turns;
}

/**
 * 1ラン分のフレーム群とターン群から全体サマリー指標を計算する。
 */
export function summarizeRun(frames: FrameMetrics[], turns: TurnSegment[]): RunSummary {
  const validFrames = frames.filter((f) => f.detected);
  const detectionRatePct =
    frames.length > 0 ? round1((validFrames.length / frames.length) * 100) : 0;

  if (validFrames.length === 0) {
    return {
      overallScore: 0,
      symmetryScore: 0,
      turnCount: 0,
      leftTurnCount: 0,
      rightTurnCount: 0,
      avgLeftMaxInclinationDeg: 0,
      avgRightMaxInclinationDeg: 0,
      avgAngulationDeg: 0,
      avgShoulderTiltDeg: 0,
      avgKneeFlexionDeg: 180,
      avgLeftKneeFlexionDeg: 180,
      avgRightKneeFlexionDeg: 180,
      avgTurnDurationSec: 0,
      detectionRatePct,
    };
  }

  const leftTurns = turns.filter((t) => t.direction === 'left');
  const rightTurns = turns.filter((t) => t.direction === 'right');

  const avgLeftMaxInclinationDeg = mean(leftTurns.map((t) => t.maxInclinationDeg));
  const avgRightMaxInclinationDeg = mean(rightTurns.map((t) => t.maxInclinationDeg));
  const avgAngulationDeg = mean(validFrames.map((f) => f.angulationDeg));
  const avgShoulderTiltDeg = mean(validFrames.map((f) => f.shoulderTiltDeg));
  const avgKneeFlexionDeg = mean(validFrames.map((f) => f.kneeFlexionDeg));
  const avgLeftKneeFlexionDeg = mean(validFrames.map((f) => f.leftKneeFlexionDeg));
  const avgRightKneeFlexionDeg = mean(validFrames.map((f) => f.rightKneeFlexionDeg));
  const avgTurnDurationSec = mean(turns.map((t) => t.durationSec));

  // 左右対称性スコア: 左右の最大内傾角差とターン時間差から算出（片側のみ検出時は 70 点基準）
  let symmetryScore = 70;
  if (leftTurns.length > 0 && rightTurns.length > 0) {
    const incDiff = Math.abs(avgLeftMaxInclinationDeg - avgRightMaxInclinationDeg);
    const incPeak = Math.max(avgLeftMaxInclinationDeg, avgRightMaxInclinationDeg, 1);
    const incSymmetry = Math.max(0, 1 - incDiff / incPeak);

    const leftDur = mean(leftTurns.map((t) => t.durationSec));
    const rightDur = mean(rightTurns.map((t) => t.durationSec));
    const durDiff = Math.abs(leftDur - rightDur);
    const durSymmetry = Math.max(0, 1 - durDiff / Math.max(leftDur, rightDur, 0.5));

    symmetryScore = Math.round((incSymmetry * 0.65 + durSymmetry * 0.35) * 100);
  } else if (turns.length === 0) {
    symmetryScore = 0;
  }

  // 総合スコア（0〜100）: 4要素の加重平均
  // 1) 外向傾スコア（10〜25°を理想域とみなす）
  const angulationScore = clamp(100 - Math.abs(avgAngulationDeg - 16) * 3.5, 20, 100);
  // 2) 肩水平スコア（0〜10°が理想、傾きが大きいほど減点）
  const shoulderScore = clamp(100 - Math.max(0, avgShoulderTiltDeg - 6) * 4, 20, 100);
  // 3) ポジション（膝屈曲）スコア（125〜150°が理想域）
  const kneeScore = clamp(100 - Math.abs(avgKneeFlexionDeg - 138) * 2.2, 20, 100);
  // 4) 対称性スコア
  const overallScore = Math.round(
    angulationScore * 0.3 + shoulderScore * 0.25 + kneeScore * 0.2 + symmetryScore * 0.25,
  );

  return {
    overallScore: clamp(overallScore, 0, 100),
    symmetryScore: clamp(symmetryScore, 0, 100),
    turnCount: turns.length,
    leftTurnCount: leftTurns.length,
    rightTurnCount: rightTurns.length,
    avgLeftMaxInclinationDeg: round1(avgLeftMaxInclinationDeg),
    avgRightMaxInclinationDeg: round1(avgRightMaxInclinationDeg),
    avgAngulationDeg: round1(avgAngulationDeg),
    avgShoulderTiltDeg: round1(avgShoulderTiltDeg),
    avgKneeFlexionDeg: round1(avgKneeFlexionDeg),
    avgLeftKneeFlexionDeg: round1(avgLeftKneeFlexionDeg),
    avgRightKneeFlexionDeg: round1(avgRightKneeFlexionDeg),
    avgTurnDurationSec: round2(avgTurnDurationSec),
    detectionRatePct,
  };
}

/**
 * 集計サマリーから優先度付きのコーチング提案と雪上ドリルを生成する。
 */
export function generateCoachingFeedback(summary: RunSummary): CoachingItem[] {
  const items: CoachingItem[] = [];

  if (summary.detectionRatePct < 40) {
    items.push({
      priority: 1,
      category: '撮影・検出',
      title: '骨格の検出率が低めです',
      observation: `有効検出率が ${summary.detectionRatePct}% でした。逆光・遠距離・フレームアウトが影響している可能性があります。`,
      drill: '全身が画面の高さの 1/3 以上に収まる距離で、なるべく正面〜斜め前から撮影すると解析精度が上がります。',
      severity: 'focus',
    });
    return items;
  }

  // 1. 左右差チェック
  if (summary.leftTurnCount > 0 && summary.rightTurnCount > 0) {
    const diff = Math.abs(summary.avgLeftMaxInclinationDeg - summary.avgRightMaxInclinationDeg);
    if (diff >= 6) {
      const weakerSide =
        summary.avgLeftMaxInclinationDeg < summary.avgRightMaxInclinationDeg ? '左ターン' : '右ターン';
      items.push({
        priority: 1,
        category: '左右バランス',
        title: `${weakerSide}の角付け・内傾が浅め`,
        observation: `左ターン平均 ${summary.avgLeftMaxInclinationDeg}° に対し右ターン平均 ${summary.avgRightMaxInclinationDeg}°（差 ${round1(diff)}°）。対称性スコアは ${summary.symmetryScore} 点です。`,
        drill: `${weakerSide}で外スキーの親指付け根にしっかり荷重する意識を持ち、緩斜面での片足（外脚）バランス滑走を2〜3本行いましょう。`,
        severity: 'focus',
      });
    } else {
      items.push({
        priority: 4,
        category: '左右バランス',
        title: '左右のターンバランスが良好です',
        observation: `左右の最大内傾差は ${round1(diff)}° に収まっており、対称性スコア ${summary.symmetryScore} 点と安定しています。`,
        drill: '今の左右差を保ったまま、急斜面やスピード域を上げた時にも崩れないか比較してみましょう。',
        severity: 'good',
      });
    }
  }

  // 2. 外向傾（アンギュレーション）チェック
  if (summary.avgAngulationDeg < 8) {
    items.push({
      priority: 2,
      category: '外向傾・角付け',
      title: '上体と下半身が一緒に倒れがち（内倒傾向）',
      observation: `平均アンギュレーション角が ${summary.avgAngulationDeg}° と小さく、体軸ごとターン内側へ倒れ込む傾向があります。`,
      drill: '「ジャベリンターン」や、ストックを胸の前で水平に構えて斜面と平行に保つドリルで、腰から下だけを角付けする感覚を掴みましょう。',
      severity: 'focus',
    });
  } else if (summary.avgAngulationDeg > 28) {
    items.push({
      priority: 2,
      category: '外向傾・角付け',
      title: '腰の折れが強すぎる可能性',
      observation: `平均アンギュレーション角が ${summary.avgAngulationDeg}° と大きめです。上体が谷側へ逃げすぎている場合があります。`,
      drill: 'ターン前半に重心を谷方向へ落とす意識を持ち、足首・膝・股関節の3関節をバランスよく使いましょう。',
      severity: 'info',
    });
  } else {
    items.push({
      priority: 5,
      category: '外向傾・角付け',
      title: '適切な外向傾（くの字姿勢）が作れています',
      observation: `平均アンギュレーション角は ${summary.avgAngulationDeg}° で、外脚に荷重しやすい範囲に収まっています。`,
      drill: 'ターン後半の抜けで板のたわみを活かせるよう、切り返し直後のポジション移動をさらにスムーズにしましょう。',
      severity: 'good',
    });
  }

  // 3. ポジション（膝の屈曲）チェック
  if (summary.avgKneeFlexionDeg > 158) {
    items.push({
      priority: 2,
      category: '基本ポジション',
      title: '膝が伸び気味（棒立ち傾向）',
      observation: `平均膝角度が ${summary.avgKneeFlexionDeg}° と高めです。雪面の凹凸吸収や板への加圧が弱くなりやすい状態です。`,
      drill: 'ブーツのタング（すね当て）を軽く押し続ける感覚を保ち、中腰のアスレチックポジションで緩斜面を連続ターンしましょう。',
      severity: 'focus',
    });
  } else if (summary.avgKneeFlexionDeg < 115) {
    items.push({
      priority: 3,
      category: '基本ポジション',
      title: '腰が落ちすぎ・後傾の可能性',
      observation: `平均膝角度が ${summary.avgKneeFlexionDeg}° とかなり深めです。大腿部への負担が増え、切り返しが遅れやすくなります。`,
      drill: 'ターン切り返し時にすねの前傾を保ったまま重心を前上方へ運ぶ「アップ抜重」を緩斜面で反復しましょう。',
      severity: 'info',
    });
  }

  // 4. 肩の水平度チェック
  if (summary.avgShoulderTiltDeg > 14) {
    items.push({
      priority: 3,
      category: '上体の安定',
      title: '肩ラインの傾きが大きめ',
      observation: `平均肩傾きが ${summary.avgShoulderTiltDeg}° あり、ターン内側の肩が下がりやすい傾向が見られます。`,
      drill: '両ストックを水平に前に持って滑る「トレイドリル」で、ターン中も肩のラインを斜面と平行に保つ感覚を確認しましょう。',
      severity: 'focus',
    });
  }

  return items.sort((a, b) => a.priority - b.priority);
}

function mean(nums: number[]): number {
  if (nums.length === 0) return 0;
  return nums.reduce((acc, v) => acc + v, 0) / nums.length;
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function round1(v: number): number {
  return Math.round(v * 10) / 10;
}

function round2(v: number): number {
  return Math.round(v * 100) / 100;
}

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

function round4(v: number): number {
  return Math.round(v * 10000) / 10000;
}
