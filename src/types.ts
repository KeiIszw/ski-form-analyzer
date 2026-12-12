/**
 * EdgeTrace アプリ全体で共有する型定義。
 *
 * 解析パイプライン（poseEngine / skiMetrics / trackingView）および
 * 各 UI コンポーネント間のデータ契約を一箇所に集約する。
 */

/** MediaPipe / RTMPose 互換の正規化ランドマーク座標（0.0〜1.0）。 */
export interface LandmarkPoint {
  x: number;
  y: number;
  z: number;
  visibility?: number;
}

/** 元動画に対する正規化バウンディングボックス（0.0〜1.0）。 */
export interface NormalizedBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** ターンの回転方向。画像座標上での内傾方向を基準とする。 */
export type TurnDirection = 'left' | 'right';

/** 1フレーム分の姿勢解析結果。 */
export interface FrameMetrics {
  /** 動画先頭からの経過秒数（秒）。 */
  timeSec: number;
  /** 検出信頼度（主要関節の平均 visibility、0〜1）。 */
  confidence: number;
  /** 骨格が有効に検出できたか。 */
  detected: boolean;
  /**
   * 体の内傾角（度）。
   * 鉛直上向きを 0° とし、左方向への傾きを負、右方向への傾きを正とする。
   */
  bodyInclinationDeg: number;
  /**
   * 外向傾・アンギュレーション角（度、常に 0 以上）。
   * 下半身軸（足首→腰）と上半身軸（腰→肩）の角度差。
   */
  angulationDeg: number;
  /**
   * 肩ラインの水平からの傾き（度、絶対値）。
   * 0° に近いほど斜面・水平に対して上体が安定している目安。
   */
  shoulderTiltDeg: number;
  /**
   * 左右膝の平均屈曲角（度）。180° が完全伸展、110〜145° 程度が滑走時の目安。
   */
  kneeFlexionDeg: number;
  /** 左膝の屈曲角（度、180° が完全伸展）。 */
  leftKneeFlexionDeg: number;
  /** 右膝の屈曲角（度、180° が完全伸展）。 */
  rightKneeFlexionDeg: number;
  /** 腰中点の正規化座標（軌跡描画・ターン判定用）。 */
  hipCenter: { x: number; y: number } | null;
  /** オーバーレイ描画用の全33関節座標（未検出時は null）。 */
  landmarks: LandmarkPoint[] | null;
  /** 検出された主スキーヤーの正規化バウンディングボックス（自動追尾ズーム用、旧データ互換のため任意）。 */
  bbox?: NormalizedBox | null;
}

/** 自動検出された1ターン分の区間と集計値。 */
export interface TurnSegment {
  /** 1始まりの連番 ID。 */
  id: number;
  /** ターン方向。 */
  direction: TurnDirection;
  /** ターン開始時刻（秒）。 */
  startSec: number;
  /** ピーク（最大内傾）時刻（秒）。 */
  peakSec: number;
  /** ターン終了時刻（秒）。 */
  endSec: number;
  /** ターン所要時間（秒）。 */
  durationSec: number;
  /** 区間内の最大内傾角（絶対値・度）。 */
  maxInclinationDeg: number;
  /** 区間内の平均アンギュレーション角（度）。 */
  avgAngulationDeg: number;
  /** 区間内の平均肩傾き（度）。 */
  avgShoulderTiltDeg: number;
  /** 区間内の最小膝角度（左右平均・最も深く曲げた角度・度）。 */
  minKneeAngleDeg: number;
  /** 区間内の最小左膝角度（度）。 */
  minLeftKneeAngleDeg: number;
  /** 区間内の最小右膝角度（度）。 */
  minRightKneeAngleDeg: number;
}

/** コーチング提案1件。 */
export interface CoachingItem {
  /** 優先度（1が最優先）。 */
  priority: number;
  /** 対象カテゴリ（例: 内傾・角付け、外向傾、左右バランス）。 */
  category: string;
  /** 短い見出し。 */
  title: string;
  /** 指標に基づく現状の所見。 */
  observation: string;
  /** 雪上で試せる具体的なドリル・意識ポイント。 */
  drill: string;
  /** ステータス表示用レベル。 */
  severity: 'good' | 'info' | 'focus';
}

/** 1ラン（解析セッション）全体の集計結果。 */
export interface RunSummary {
  /** 総合フォームスコア（0〜100）。 */
  overallScore: number;
  /** 左右対称性スコア（0〜100）。 */
  symmetryScore: number;
  /** 検出された総ターン数。 */
  turnCount: number;
  /** 左ターン数。 */
  leftTurnCount: number;
  /** 右ターン数。 */
  rightTurnCount: number;
  /** 左ターン最大内傾角の平均（度）。 */
  avgLeftMaxInclinationDeg: number;
  /** 右ターン最大内傾角の平均（度）。 */
  avgRightMaxInclinationDeg: number;
  /** 全有効フレームの平均アンギュレーション角（度）。 */
  avgAngulationDeg: number;
  /** 全有効フレームの平均肩傾き（度）。 */
  avgShoulderTiltDeg: number;
  /** 全有効フレームの平均膝角度（左右平均・度）。 */
  avgKneeFlexionDeg: number;
  /** 全有効フレームの平均左膝角度（度）。 */
  avgLeftKneeFlexionDeg: number;
  /** 全有効フレームの平均右膝角度（度）。 */
  avgRightKneeFlexionDeg: number;
  /** 平均ターン所要時間（秒）。 */
  avgTurnDurationSec: number;
  /** 有効フレーム検出率（0〜100%）。 */
  detectionRatePct: number;
}

/** 動画の撮影アングル（左右ターン判定の符号補正に使用）。 */
export type CameraViewAngle = 'rear' | 'front';

/** 動画解析の実行パラメータ。 */
export interface AnalysisSettings {
  /** 解析開始時刻（秒）。 */
  startSec: number;
  /** 解析終了時刻（秒）。 */
  endSec: number;
  /** 1秒あたりの抽出フレーム数。スマホ負荷軽減のため既定 12fps。 */
  sampleFps: number;
  /** 使用する 2段階骨格推定モデルの精度バリアント（lite: RTMPose-M Body7 / full: ViTPose-Base）。 */
  modelVariant: 'lite' | 'full';
  /** 撮影視点（front: 正面撮り / rear: 追い撮り）。 */
  cameraView?: CameraViewAngle;
  /** 解析開始前にユーザーが動画上でタップ指定したスキーヤー初期位置（0〜1 正規化座標、任意）。 */
  initialTargetPoint?: { x: number; y: number } | null;
}

/** 1ラン分の完全な解析結果（メモリ・IndexedDB 保存兼用）。 */
export interface AnalyzedRun {
  /** 一意 ID（crypto.randomUUID 等）。 */
  id: string;
  /** 保存日時（ISO8601）。 */
  createdAt: string;
  /** 元の動画ファイル名。 */
  fileName: string;
  /** 解析した区間（秒）。 */
  rangeSec: { start: number; end: number };
  /** 動画の元の解像度。 */
  videoSize: { width: number; height: number };
  /** サムネイル画像（JPEG Data URL）。 */
  thumbnailDataUrl: string;
  /** フレーム単位の解析データ。 */
  frames: FrameMetrics[];
  /** 自動検出されたターン一覧。 */
  turns: TurnSegment[];
  /** ラン全体のサマリー指標。 */
  summary: RunSummary;
  /** 指標から生成したコーチング提案一覧。 */
  coaching: CoachingItem[];
  /** 解析にかかった時間の内訳。端末ごとの遅さの原因（動画の読み出しか AI 推論か）を見分けるために表示する。 */
  perf?: AnalysisPerf;
}

/** 1回の解析の所要時間の内訳。 */
export interface AnalysisPerf {
  /** モデル読み込みからターン集計までの合計（秒）。 */
  totalSec: number;
  /** AI モデルの読み込み・初期化にかかった時間（秒）。2回目以降はほぼ 0。 */
  modelLoadSec: number;
  /** 解析したコマ数。 */
  frameCount: number;
  /** 1コマあたりの、コマの読み出し（シーク・デコード）を待った平均時間（ミリ秒）。推論と重なった分は含まない。 */
  avgFrameReadMs: number;
  /** 1コマあたりの AI 推論の平均時間（ミリ秒）。 */
  avgInferMs: number;
  /**
   * avgInferMs のうち ONNX モデルの計算だけの平均時間（ミリ秒、Worker 経路のみ）。
   * 残りは画像の切り出し・画素の読み出し・転送で、ブラウザのプライバシー保護（Canvas 読み出しへのノイズ付加等）で遅くなり得る。
   */
  avgModelRunMs?: number;
  /** 解析中に画面ロック・アプリ切り替えでページが隠れていた時間（秒）。iPhone ではこの間の処理が大きく遅くなる。 */
  hiddenSec?: number;
}
