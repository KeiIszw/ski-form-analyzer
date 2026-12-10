/**
 * DEIMv2-Wholebody34 + RTMPose-WholeBody の 2段階（Top-Down）骨格推定向け純粋計算モジュール。
 *
 * ブラウザ DOM や ONNX Runtime に依存しない前処理・後処理・トラッキング・座標変換を集約し、
 * Vitest で決定的に単体テストできるようにしている。
 *
 * パイプライン仕様（PINTO_model_zoo 由来）:
 *   1. 検出（472_DEIMv2-Wholebody34）:
 *      - 入力: `input_bgr` float32[1, 3, H, W]（BGR 0〜255、モデル内でリサイズ＆正規化を実施）
 *      - 出力: `label_xyxy_score` float32[1, 340, 6] = [classId, x1, y1, x2, y2, score]
 *        座標は 0〜1 正規化。classId=0 が全身 `body`。
 *   2. 骨格推定（393_RTMPose_WholeBody / PINTO_special `with_post`）:
 *      - 入力:
 *          `input`: float32[1, 3, 256, 192]（RGB、ImageNet mean/std 正規化）
 *          `bboxes_width_height`: int64[1, 2] = [bboxW, bboxH]（整数ピクセル）
 *      - モデル内部後処理（make_get_simcc_maximum.py）が bbox を 1.25 倍＋アスペクト 3:4 補正した
 *        座標系から bbox 左上原点基準のピクセル座標へ逆写像する。
 *      - 出力: `keypoints_xy_score` float32[1, 133, 3] = [xRelToBox, yRelToBox, score]
 */

import type { LandmarkPoint } from '../types';

/** RTMPose 入力の幅（ピクセル）。 */
export const RTMPOSE_INPUT_WIDTH = 192;

/** RTMPose 入力の高さ（ピクセル）。 */
export const RTMPOSE_INPUT_HEIGHT = 256;

/** RTMPose 内部後処理と一致させるためのバウンディングボックス拡大率。 */
const RTMPOSE_BBOX_SCALE_FACTOR = 1.25;

/** RTMPose 入力のアスペクト比（幅 / 高さ = 192 / 256 = 0.75）。 */
const RTMPOSE_ASPECT_RATIO = RTMPOSE_INPUT_WIDTH / RTMPOSE_INPUT_HEIGHT;

/** ImageNet RGB 正規化の平均値（0〜255 スケール）。 */
const IMAGENET_RGB_MEAN = [123.675, 116.28, 103.53] as const;

/** ImageNet RGB 正規化の標準偏差（0〜255 スケール）。 */
const IMAGENET_RGB_STD = [58.395, 57.12, 57.375] as const;

/** DEIMv2-N (COCO) の固定入力解像度（正方形 640×640）。 */
export const DEIMV2_COCO_INPUT_SIZE = 640;

/** DEIMv2-Wholebody34 における全身 `body` クラスおよび COCO の `person` クラスの ID（いずれも 0）。 */
export const DEIMV2_BODY_CLASS_ID = 0;

/** ViTPose 出力ヒートマップの幅（192 / 4 = 48）。 */
export const VITPOSE_HEATMAP_WIDTH = 48;

/** ViTPose 出力ヒートマップの高さ（256 / 4 = 64）。 */
export const VITPOSE_HEATMAP_HEIGHT = 64;

/** 人物検出結果（元動画のピクセル座標系）。 */
export interface DetectedBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
}

/** Canvas 切り出し用の矩形領域。 */
export interface PixelRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * RTMPose 推論に必要なクロップ情報と座標逆写像パラメータ。
 *
 * `srcRect` を元動画/Canvas から切り出し、`192×256` 作業用 Canvas の `dstRect` へ描画することで、
 * 画面端にはみ出す場合でもブラウザ間の `drawImage` 挙動差を避けて正確な 0 パディングを実現する。
 */
export interface RtmposeCropSpec {
  /** モデルへ渡す整数幅 `bboxes_width_height[0]`。 */
  bboxWidthInt: number;
  /** モデルへ渡す整数高さ `bboxes_width_height[1]`。 */
  bboxHeightInt: number;
  /** 出力座標に加算する元画像上の左上 X（ピクセル）。 */
  boxOriginX: number;
  /** 出力座標に加算する元画像上の左上 Y（ピクセル）。 */
  boxOriginY: number;
  /** 1.25 倍＋アスペクト補正後の仮想クロップ左上 X（元画像外になり得る）。 */
  cropX1: number;
  /** 1.25 倍＋アスペクト補正後の仮想クロップ左上 Y（元画像外になり得る）。 */
  cropY1: number;
  /** 1.25 倍＋アスペクト補正後のクロップ幅（ピクセル）。 */
  scaleW: number;
  /** 1.25 倍＋アスペクト補正後のクロップ高さ（ピクセル）。 */
  scaleH: number;
  /** 元画像内にクリップした転送元矩形（画面外のみなら width/height が 0）。 */
  srcRect: PixelRect;
  /** `192×256` キャンバス上の転送先矩形。 */
  dstRect: PixelRect;
}

/**
 * Halpe-26（RTMPose Body7-Halpe26）および COCO-17（ViTPose）共通の 0〜16 体幹＋足先対応表。
 */
const HALPE26_TO_MP33: ReadonlyArray<readonly [number, number]> = [
  [0, 0], // nose
  [1, 2], // left_eye
  [2, 5], // right_eye
  [3, 7], // left_ear
  [4, 8], // right_ear
  [5, 11], // left_shoulder
  [6, 12], // right_shoulder
  [7, 13], // left_elbow
  [8, 14], // right_elbow
  [9, 15], // left_wrist
  [10, 16], // right_wrist
  [11, 23], // left_hip
  [12, 24], // right_hip
  [13, 25], // left_knee
  [14, 26], // right_knee
  [15, 27], // left_ankle
  [16, 28], // right_ankle
  [24, 29], // left_heel
  [25, 30], // right_heel
  [20, 31], // left_big_toe -> left_foot_index
  [21, 32], // right_big_toe -> right_foot_index
];

/**
 * DEIMv2-N (COCO) の出力（labels, boxes, scores）から人物（classId=0）枠を元動画ピクセル座標へ復元する。
 *
 * `orig_target_sizes` に `[roi.width, roi.height]` を渡しているため、`boxes` は ROI 左上原点基準の
 * ピクセル座標（[x1, y1, x2, y2]）として返る。
 */
export function parseDeimv2CocoPersonBoxesInRoi(
  labels: ArrayLike<number | bigint>,
  boxesData: ArrayLike<number>,
  scores: ArrayLike<number>,
  roi: PixelRect,
  scoreThreshold = 0.3,
): DetectedBox[] {
  const boxes: DetectedBox[] = [];
  const count = Math.min(labels.length, scores.length, Math.floor(boxesData.length / 4));

  for (let i = 0; i < count; i += 1) {
    const classId = Number(labels[i]);
    const score = Number(scores[i]);
    if (classId !== DEIMV2_BODY_CLASS_ID || score < scoreThreshold) {
      continue;
    }

    const base = i * 4;
    let bx1 = Number(boxesData[base]);
    let by1 = Number(boxesData[base + 1]);
    let bx2 = Number(boxesData[base + 2]);
    let by2 = Number(boxesData[base + 3]);

    // 念のため 0〜1 正規化形式で返るモデルにも対応する
    if (bx2 <= 1.5 && by2 <= 1.5) {
      bx1 *= roi.width;
      by1 *= roi.height;
      bx2 *= roi.width;
      by2 *= roi.height;
    }

    const x1 = roi.x + Math.max(0, Math.min(roi.width, bx1));
    const y1 = roi.y + Math.max(0, Math.min(roi.height, by1));
    const x2 = roi.x + Math.max(0, Math.min(roi.width, bx2));
    const y2 = roi.y + Math.max(0, Math.min(roi.height, by2));

    if (x2 - x1 < 4 || y2 - y1 < 4) {
      continue;
    }

    boxes.push({ x1, y1, x2, y2, score });
  }

  return boxes;
}

/**
 * Canvas の RGBA ピクセル配列を DEIMv2-COCO 入力用の NCHW RGB Float32 配列（0.0〜1.0）へ変換する。
 */
export function rgbaToDeimv2CocoRgbTensor(
  rgba: Uint8ClampedArray,
  width = DEIMV2_COCO_INPUT_SIZE,
  height = DEIMV2_COCO_INPUT_SIZE,
  outBuffer?: Float32Array,
): Float32Array {
  const pixelCount = width * height;
  const target =
    outBuffer && outBuffer.length === pixelCount * 3
      ? outBuffer
      : new Float32Array(pixelCount * 3);

  const inv255 = 1 / 255;
  const planeG = pixelCount;
  const planeB = pixelCount * 2;
  for (let i = 0; i < pixelCount; i += 1) {
    const rgbaIdx = i * 4;
    target[i] = rgba[rgbaIdx] * inv255;
    target[planeG + i] = rgba[rgbaIdx + 1] * inv255;
    target[planeB + i] = rgba[rgbaIdx + 2] * inv255;
  }
  return target;
}

/**
 * ViTPose の 2D ヒートマップ出力 `[1, 17, 64, 48]` を元動画正規化の 33点ランドマークへ復号する。
 *
 * 標準の MMPose / ViTPose 実装と同じ ±0.25 ヒートマップピクセルのサブピクセル補正を適用する。
 */
export function decodeVitPoseHeatmapsToLandmarks33(
  heatmaps: ArrayLike<number>,
  cropSpec: Pick<RtmposeCropSpec, 'cropX1' | 'cropY1' | 'scaleW' | 'scaleH'>,
  origWidth: number,
  origHeight: number,
  numKeypoints = 17,
  hmWidth = VITPOSE_HEATMAP_WIDTH,
  hmHeight = VITPOSE_HEATMAP_HEIGHT,
): LandmarkPoint[] {
  const safeW = Math.max(1, origWidth);
  const safeH = Math.max(1, origHeight);
  const landmarks: LandmarkPoint[] = Array.from({ length: 33 }, () => ({
    x: 0,
    y: 0,
    z: 0,
    visibility: 0,
  }));

  const planeSize = hmWidth * hmHeight;
  for (const [cocoIdx, mpIdx] of HALPE26_TO_MP33) {
    if (cocoIdx >= numKeypoints) continue;
    const offset = cocoIdx * planeSize;
    if (offset + planeSize > heatmaps.length) continue;

    let bestIdx = 0;
    let bestVal = -Infinity;
    for (let j = 0; j < planeSize; j += 1) {
      const v = Number(heatmaps[offset + j]);
      if (v > bestVal) {
        bestVal = v;
        bestIdx = j;
      }
    }

    const py = Math.floor(bestIdx / hmWidth);
    const px = bestIdx - py * hmWidth;

    let dx = 0;
    let dy = 0;
    if (px > 0 && px < hmWidth - 1) {
      dx = Number(heatmaps[offset + bestIdx + 1]) > Number(heatmaps[offset + bestIdx - 1]) ? 0.25 : -0.25;
    }
    if (py > 0 && py < hmHeight - 1) {
      dy =
        Number(heatmaps[offset + bestIdx + hmWidth]) > Number(heatmaps[offset + bestIdx - hmWidth])
          ? 0.25
          : -0.25;
    }

    const absX = cropSpec.cropX1 + ((px + dx) / hmWidth) * cropSpec.scaleW;
    const absY = cropSpec.cropY1 + ((py + dy) / hmHeight) * cropSpec.scaleH;
    const visibility = Number.isFinite(bestVal) ? Math.max(0, Math.min(1, bestVal)) : 0;

    landmarks[mpIdx] = {
      x: absX / safeW,
      y: absY / safeH,
      z: 0,
      visibility,
    };
  }

  return landmarks;
}

/**
 * RTMPose Body7-Halpe26 の SimCC 出力（`simcc_x`, `simcc_y`）を元動画正規化の 33点ランドマークへ復号する。
 *
 * SimCC 分割比は 2.0（幅 192 → 384 bins、高さ 256 → 512 bins）。
 */
export function decodeRtmposeSimccToLandmarks33(
  simccX: ArrayLike<number>,
  simccY: ArrayLike<number>,
  numKeypoints: number,
  cropSpec: Pick<RtmposeCropSpec, 'cropX1' | 'cropY1' | 'scaleW' | 'scaleH'>,
  origWidth: number,
  origHeight: number,
  inputWidth = RTMPOSE_INPUT_WIDTH,
  inputHeight = RTMPOSE_INPUT_HEIGHT,
): LandmarkPoint[] {
  const safeW = Math.max(1, origWidth);
  const safeH = Math.max(1, origHeight);
  const landmarks: LandmarkPoint[] = Array.from({ length: 33 }, () => ({
    x: 0,
    y: 0,
    z: 0,
    visibility: 0,
  }));

  const binsX = inputWidth * 2;
  const binsY = inputHeight * 2;

  for (const [kpIdx, mpIdx] of HALPE26_TO_MP33) {
    if (kpIdx >= numKeypoints) continue;
    const xOffset = kpIdx * binsX;
    const yOffset = kpIdx * binsY;
    if (xOffset + binsX > simccX.length || yOffset + binsY > simccY.length) continue;

    let bestX = 0;
    let maxValX = -Infinity;
    for (let i = 0; i < binsX; i += 1) {
      const v = Number(simccX[xOffset + i]);
      if (v > maxValX) {
        maxValX = v;
        bestX = i;
      }
    }

    let bestY = 0;
    let maxValY = -Infinity;
    for (let i = 0; i < binsY; i += 1) {
      const v = Number(simccY[yOffset + i]);
      if (v > maxValY) {
        maxValY = v;
        bestY = i;
      }
    }

    const absX = cropSpec.cropX1 + (bestX / 2 / inputWidth) * cropSpec.scaleW;
    const absY = cropSpec.cropY1 + (bestY / 2 / inputHeight) * cropSpec.scaleH;
    const rawScore = Math.min(maxValX, maxValY);
    const visibility = Number.isFinite(rawScore) ? Math.max(0, Math.min(1, rawScore)) : 0;

    landmarks[mpIdx] = {
      x: absX / safeW,
      y: absY / safeH,
      z: 0,
      visibility,
    };
  }

  return landmarks;
}

/**
 * COCO-WholeBody（133点）のインデックスから、アプリ標準の 33点（MediaPipe 互換配置）への対応表。
 *
 * 既存の指標計算・骨格描画・IndexedDB 保存形式との互換性を保ちつつ、
 * 足先（つま先・かかと）まで含めてマッピングする。
 */
const COCO_WHOLEBODY_TO_MP33: ReadonlyArray<readonly [number, number]> = [
  [0, 0], // nose
  [1, 2], // left_eye
  [2, 5], // right_eye
  [3, 7], // left_ear
  [4, 8], // right_ear
  [5, 11], // left_shoulder
  [6, 12], // right_shoulder
  [7, 13], // left_elbow
  [8, 14], // right_elbow
  [9, 15], // left_wrist
  [10, 16], // right_wrist
  [11, 23], // left_hip
  [12, 24], // right_hip
  [13, 25], // left_knee
  [14, 26], // right_knee
  [15, 27], // left_ankle
  [16, 28], // right_ankle
  [19, 29], // left_heel
  [22, 30], // right_heel
  [17, 31], // left_big_toe -> left_foot_index
  [20, 32], // right_big_toe -> right_foot_index
];

/** 追尾 ROI 窓を人物サイズの何倍に設定するか（高速ターンでもフレームアウトしにくい余裕係数）。 */
const TRACKING_ROI_SCALE_FACTOR = 3.2;

/** 追尾 ROI の最小辺長（px）。近すぎて手足・ストックが切れないよう下限を設ける。 */
const TRACKING_ROI_MIN_PX = 280;

/** ROI が画面のこの割合以上を覆う場合は、クロップの利得が薄いため全画面検出を使う。 */
const TRACKING_ROI_FULLFRAME_RATIO = 0.78;

/**
 * DEIMv2-Wholebody34 の出力配列から、指定 ROI 内の全身（classId=0）枠を元動画ピクセル座標へ復元して抽出する。
 *
 * @param outputData `label_xyxy_score` のフラット配列（長さ `numQueries * 6`）
 * @param numQueries クエリ数（Atto/Pico は 340）
 * @param roi 検出器へ入力した元画像上の切り出し領域（全画面時は `{ x: 0, y: 0, width: origW, height: origH }`）
 * @param scoreThreshold 採用する最低信頼度（雪煙や遠景での取りこぼしを抑えるため既定 0.30）
 */
export function parseDeimv2BodyBoxesInRoi(
  outputData: ArrayLike<number>,
  numQueries: number,
  roi: PixelRect,
  scoreThreshold = 0.3,
): DetectedBox[] {
  const boxes: DetectedBox[] = [];
  const limit = Math.min(numQueries, Math.floor(outputData.length / 6));

  for (let i = 0; i < limit; i += 1) {
    const base = i * 6;
    const classId = Math.round(outputData[base]);
    const score = outputData[base + 5];
    if (classId !== DEIMV2_BODY_CLASS_ID || score < scoreThreshold) {
      continue;
    }

    const x1 = roi.x + Math.max(0, Math.min(1, outputData[base + 1])) * roi.width;
    const y1 = roi.y + Math.max(0, Math.min(1, outputData[base + 2])) * roi.height;
    const x2 = roi.x + Math.max(0, Math.min(1, outputData[base + 3])) * roi.width;
    const y2 = roi.y + Math.max(0, Math.min(1, outputData[base + 4])) * roi.height;

    // 4px 未満の極小・潰れたノイズ枠を除外する
    if (x2 - x1 < 4 || y2 - y1 < 4) {
      continue;
    }

    boxes.push({ x1, y1, x2, y2, score });
  }

  return boxes;
}

/**
 * 全画面入力時の DEIMv2-Wholebody34 出力から全身（classId=0）バウンディングボックスを抽出する。
 */
export function parseDeimv2BodyBoxes(
  outputData: ArrayLike<number>,
  numQueries: number,
  origWidth: number,
  origHeight: number,
  scoreThreshold = 0.3,
): DetectedBox[] {
  return parseDeimv2BodyBoxesInRoi(
    outputData,
    numQueries,
    { x: 0, y: 0, width: origWidth, height: origHeight },
    scoreThreshold,
  );
}

/**
 * 前フレームで検出したスキーヤー枠を中心に、次フレームの DEIMv2 用追尾 ROI 領域を算出する。
 *
 * 遠景スキーヤーを元解像度から拡大して DEIMv2 に渡すことで、1段目の検出漏れと枠ブレを抑える。
 * ROI が画面全体の 78% 以上を占めるほど被写体が大きい場合は `null` を返し、全画面検出に委ねる。
 */
export function computeTrackingRoi(
  prevBox: DetectedBox,
  origWidth: number,
  origHeight: number,
): PixelRect | null {
  const bw = Math.max(1, prevBox.x2 - prevBox.x1);
  const bh = Math.max(1, prevBox.y2 - prevBox.y1);
  const cx = (prevBox.x1 + prevBox.x2) * 0.5;
  const cy = (prevBox.y1 + prevBox.y2) * 0.5;

  const minSide = Math.min(origWidth, origHeight);
  const desiredSide = Math.max(
    Math.max(bw, bh) * TRACKING_ROI_SCALE_FACTOR,
    minSide * 0.25,
    TRACKING_ROI_MIN_PX,
  );

  const roiW = Math.min(origWidth, desiredSide);
  const roiH = Math.min(origHeight, desiredSide);

  if (
    roiW >= origWidth * TRACKING_ROI_FULLFRAME_RATIO &&
    roiH >= origHeight * TRACKING_ROI_FULLFRAME_RATIO
  ) {
    return null;
  }

  const x = Math.max(0, Math.min(origWidth - roiW, cx - roiW * 0.5));
  const y = Math.max(0, Math.min(origHeight - roiH, cy - roiH * 0.5));
  return { x, y, width: roiW, height: roiH };
}

/**
 * ユーザーがタップ指定した初期スキーヤー位置（正規化 0〜1）を中心に、初回検出用 ROI を算出する。
 *
 * ゲレンデに複数人写っている引き画でも、対象スキーヤー周辺を中央トリミングして確実にロックオンする。
 */
export function computeInitialTapRoi(
  tapNorm: { x: number; y: number },
  origWidth: number,
  origHeight: number,
): PixelRect | null {
  const minSide = Math.min(origWidth, origHeight);
  const desiredSide = Math.max(minSide * 0.55, 320);
  const roiW = Math.min(origWidth, desiredSide);
  const roiH = Math.min(origHeight, desiredSide);

  if (
    roiW >= origWidth * TRACKING_ROI_FULLFRAME_RATIO &&
    roiH >= origHeight * TRACKING_ROI_FULLFRAME_RATIO
  ) {
    return null;
  }

  const cx = Math.max(0, Math.min(1, tapNorm.x)) * origWidth;
  const cy = Math.max(0, Math.min(1, tapNorm.y)) * origHeight;
  const x = Math.max(0, Math.min(origWidth - roiW, cx - roiW * 0.5));
  const y = Math.max(0, Math.min(origHeight - roiH, cy - roiH * 0.5));
  return { x, y, width: roiW, height: roiH };
}

/** 2つのバウンディングボックスの IoU（0〜1）を計算する。 */
export function computeBoxIoU(a: DetectedBox, b: DetectedBox): number {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;

  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

/**
 * 複数人写っているゲレンデ映像から、解析対象の主スキーヤー枠を1つ選択する。
 *
 * - タップ指定あり＆初回フレーム: タップ座標を含む枠・最も近い枠を最優先でロックオンする。
 * - タップ指定なし＆初回フレーム: 画面中央付近かつ一定面積を持つ高信頼人物を優先する。
 * - 追跡中フレーム: 前フレーム枠との IoU・中心距離・サイズ連続性を重視し、
 *   背景の他スキーヤーやリフト支柱への誤乗り換えを防ぐ。
 */
export function selectTargetSkierBox(
  boxes: DetectedBox[],
  prevBox: DetectedBox | null,
  origWidth: number,
  origHeight: number,
  targetHintNorm?: { x: number; y: number } | null,
): DetectedBox | null {
  if (boxes.length === 0) return null;
  if (boxes.length === 1 && !prevBox && !targetHintNorm) return boxes[0];

  const imgArea = Math.max(1, origWidth * origHeight);
  const imgDiag = Math.max(1, Math.hypot(origWidth, origHeight));

  if (!prevBox) {
    if (targetHintNorm) {
      const tx = Math.max(0, Math.min(1, targetHintNorm.x)) * origWidth;
      const ty = Math.max(0, Math.min(1, targetHintNorm.y)) * origHeight;
      let best = boxes[0];
      let bestScore = -Infinity;
      for (const box of boxes) {
        const containsTap = tx >= box.x1 && tx <= box.x2 && ty >= box.y1 && ty <= box.y2;
        const cx = (box.x1 + box.x2) * 0.5;
        const cy = (box.y1 + box.y2) * 0.5;
        const normDist = Math.hypot(cx - tx, cy - ty) / (imgDiag * 0.25);
        const proximity = Math.exp(-normDist * normDist);
        const rank = (containsTap ? 1.0 : 0) + proximity * 0.8 + box.score * 0.2;
        if (rank > bestScore) {
          bestScore = rank;
          best = box;
        }
      }
      return best;
    }

    let best = boxes[0];
    let bestScore = -Infinity;
    for (const box of boxes) {
      const cx = (box.x1 + box.x2) * 0.5;
      const cy = (box.y1 + box.y2) * 0.5;
      const distFromCenter = Math.hypot(cx - origWidth * 0.5, cy - origHeight * 0.5) / imgDiag;
      const centerWeight = 0.65 + 0.35 * Math.max(0, 1 - distFromCenter * 1.5);
      const areaRatio = Math.max(1e-5, ((box.x2 - box.x1) * (box.y2 - box.y1)) / imgArea);
      const rank = box.score * centerWeight * Math.pow(areaRatio, 0.25);
      if (rank > bestScore) {
        bestScore = rank;
        best = box;
      }
    }
    return best;
  }

  const prevCx = (prevBox.x1 + prevBox.x2) * 0.5;
  const prevCy = (prevBox.y1 + prevBox.y2) * 0.5;
  const prevDiag = Math.max(16, Math.hypot(prevBox.x2 - prevBox.x1, prevBox.y2 - prevBox.y1));
  const prevArea = Math.max(1, (prevBox.x2 - prevBox.x1) * (prevBox.y2 - prevBox.y1));

  let best: DetectedBox | null = null;
  let bestScore = -Infinity;

  for (const box of boxes) {
    const iou = computeBoxIoU(box, prevBox);
    const cx = (box.x1 + box.x2) * 0.5;
    const cy = (box.y1 + box.y2) * 0.5;
    // 人物サイズ基準と画面サイズ基準の大きい方で正規化し、遠景でも高速滑走に対応できるようにする
    const normDist = Math.hypot(cx - prevCx, cy - prevCy) / Math.max(prevDiag * 1.8, imgDiag * 0.22);
    const proximity = Math.exp(-normDist * normDist);

    const area = Math.max(1, (box.x2 - box.x1) * (box.y2 - box.y1));
    const sizeRatio = Math.min(area / prevArea, prevArea / area);

    const rank = iou * 0.5 + proximity * 0.3 + sizeRatio * 0.1 + box.score * 0.1;
    if (rank > bestScore) {
      bestScore = rank;
      best = box;
    }
  }

  return best;
}

/**
 * 検出された人物枠から、RTMPose `with_post` モデルの内部逆写像と完全一致するクロップ仕様を計算する。
 *
 * `make_get_simcc_maximum.py` では整数 `bboxes_width_height` から `scale = wh * 1.25` と
 * アスペクト 0.75 補正を算出するため、ここでも同じ丸め値を使って座標ズレをゼロにする。
 */
export function computeRtmposeCropSpec(
  box: DetectedBox,
  origWidth: number,
  origHeight: number,
): RtmposeCropSpec {
  const bboxWidthInt = Math.max(2, Math.round(box.x2 - box.x1));
  const bboxHeightInt = Math.max(2, Math.round(box.y2 - box.y1));

  const rawW = bboxWidthInt * RTMPOSE_BBOX_SCALE_FACTOR;
  const rawH = bboxHeightInt * RTMPOSE_BBOX_SCALE_FACTOR;
  const scaleW = Math.max(rawH * RTMPOSE_ASPECT_RATIO, rawW);
  const scaleH = Math.max(rawW / RTMPOSE_ASPECT_RATIO, rawH);

  // モデル内部の `center = bboxes_width_height / 2` と整合するよう、`box.x1 + bboxWidthInt / 2` を中心に取る
  const centerX = box.x1 + bboxWidthInt * 0.5;
  const centerY = box.y1 + bboxHeightInt * 0.5;
  const cropX1 = centerX - scaleW * 0.5;
  const cropY1 = centerY - scaleH * 0.5;
  const cropX2 = cropX1 + scaleW;
  const cropY2 = cropY1 + scaleH;

  // 元画像との交差領域だけを転送する（画面外は 0 パディングのまま残す）
  const sx1 = Math.max(0, Math.min(origWidth, cropX1));
  const sy1 = Math.max(0, Math.min(origHeight, cropY1));
  const sx2 = Math.max(0, Math.min(origWidth, cropX2));
  const sy2 = Math.max(0, Math.min(origHeight, cropY2));
  const sw = Math.max(0, sx2 - sx1);
  const sh = Math.max(0, sy2 - sy1);

  const dx = ((sx1 - cropX1) / scaleW) * RTMPOSE_INPUT_WIDTH;
  const dy = ((sy1 - cropY1) / scaleH) * RTMPOSE_INPUT_HEIGHT;
  const dw = (sw / scaleW) * RTMPOSE_INPUT_WIDTH;
  const dh = (sh / scaleH) * RTMPOSE_INPUT_HEIGHT;

  return {
    bboxWidthInt,
    bboxHeightInt,
    boxOriginX: box.x1,
    boxOriginY: box.y1,
    cropX1,
    cropY1,
    scaleW,
    scaleH,
    srcRect: { x: sx1, y: sy1, width: sw, height: sh },
    dstRect: { x: dx, y: dy, width: dw, height: dh },
  };
}

/**
 * Canvas の RGBA ピクセル配列を DEIMv2 入力用の NCHW BGR Float32 配列（0〜255）へ変換する。
 *
 * 呼び出し側で再利用バッファ `outBuffer` を渡すとフレームごとの GC 負荷を抑えられる。
 */
export function rgbaToDeimv2BgrTensor(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  outBuffer?: Float32Array,
): Float32Array {
  const pixelCount = width * height;
  const target =
    outBuffer && outBuffer.length === pixelCount * 3
      ? outBuffer
      : new Float32Array(pixelCount * 3);

  const planeG = pixelCount;
  const planeR = pixelCount * 2;
  for (let i = 0; i < pixelCount; i += 1) {
    const rgbaIdx = i * 4;
    // OpenCV 由来の input_bgr 契約に合わせ B, G, R の順で格納する
    target[i] = rgba[rgbaIdx + 2];
    target[planeG + i] = rgba[rgbaIdx + 1];
    target[planeR + i] = rgba[rgbaIdx];
  }
  return target;
}

/**
 * 192×256 クロップ画像の RGBA 配列を RTMPose 入力用の NCHW RGB 正規化 Float32 配列へ変換する。
 *
 * MMPose の学習設定（ImageNet RGB 平均・標準偏差）に従いチャネルごとに正規化する。
 */
export function rgbaToRtmposeRgbTensor(
  rgba: Uint8ClampedArray,
  width = RTMPOSE_INPUT_WIDTH,
  height = RTMPOSE_INPUT_HEIGHT,
  outBuffer?: Float32Array,
): Float32Array {
  const pixelCount = width * height;
  const target =
    outBuffer && outBuffer.length === pixelCount * 3
      ? outBuffer
      : new Float32Array(pixelCount * 3);

  const [meanR, meanG, meanB] = IMAGENET_RGB_MEAN;
  const [stdR, stdG, stdB] = IMAGENET_RGB_STD;
  const planeG = pixelCount;
  const planeB = pixelCount * 2;

  for (let i = 0; i < pixelCount; i += 1) {
    const rgbaIdx = i * 4;
    target[i] = (rgba[rgbaIdx] - meanR) / stdR;
    target[planeG + i] = (rgba[rgbaIdx + 1] - meanG) / stdG;
    target[planeB + i] = (rgba[rgbaIdx + 2] - meanB) / stdB;
  }
  return target;
}

/**
 * RTMPose WholeBody（133点）の出力を元動画基準の正規化 33点ランドマーク配列へ変換する。
 *
 * @param keypointsData `keypoints_xy_score` のフラット配列（長さ 133 * 3）
 * @param boxOriginX 人物枠の元画像左上 X（px）
 * @param boxOriginY 人物枠の元画像左上 Y（px）
 * @param origWidth 元動画の幅（px）
 * @param origHeight 元動画の高さ（px）
 */
export function mapCocoWholeBody133ToLandmarks33(
  keypointsData: ArrayLike<number>,
  boxOriginX: number,
  boxOriginY: number,
  origWidth: number,
  origHeight: number,
): LandmarkPoint[] {
  const safeW = Math.max(1, origWidth);
  const safeH = Math.max(1, origHeight);

  const landmarks: LandmarkPoint[] = Array.from({ length: 33 }, () => ({
    x: 0,
    y: 0,
    z: 0,
    visibility: 0,
  }));

  for (const [cocoIdx, mpIdx] of COCO_WHOLEBODY_TO_MP33) {
    const base = cocoIdx * 3;
    if (base + 2 >= keypointsData.length) continue;

    const absX = boxOriginX + keypointsData[base];
    const absY = boxOriginY + keypointsData[base + 1];
    const rawScore = keypointsData[base + 2];

    // SimCC のピーク値は 1.0 をわずかに超える場合があるため [0, 1] に丸める
    const visibility = Number.isFinite(rawScore) ? Math.max(0, Math.min(1, rawScore)) : 0;
    landmarks[mpIdx] = {
      x: absX / safeW,
      y: absY / safeH,
      z: 0,
      visibility,
    };
  }

  return landmarks;
}

/** 骨格追尾バウンディングボックス推定に使用する全身主要関節インデックス。 */
const TRACKING_LANDMARK_INDICES = [
  0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
] as const;

/** 体幹・脚部の必須 6 関節インデックス（左右肩・腰・足首）。 */
const CORE_CONFIDENCE_INDICES = [11, 12, 23, 24, 27, 28] as const;

/**
 * 推定済み 33 点ランドマークの体幹・脚部信頼度を評価し、
 * 次フレームで DEIMv2 検出器を省略して骨格追尾できるかを判定するためのスコアを返す。
 */
export function evaluatePoseTrackingConfidence(landmarks: LandmarkPoint[] | null): {
  avgCoreConfidence: number;
  coreAllVisible: boolean;
} {
  if (!landmarks || landmarks.length <= 28) {
    return { avgCoreConfidence: 0, coreAllVisible: false };
  }
  let sum = 0;
  let coreAllVisible = true;
  for (const idx of CORE_CONFIDENCE_INDICES) {
    const v = landmarks[idx]?.visibility ?? 0;
    sum += v;
    if (v < 0.28) {
      coreAllVisible = false;
    }
  }
  return {
    avgCoreConfidence: sum / CORE_CONFIDENCE_INDICES.length,
    coreAllVisible,
  };
}

/**
 * 前フレームの骨格ランドマークから次フレームの人物バウンディングボックスを推定する。
 *
 * DEIMv2-N (640×640) を毎フレーム回さず、高信頼な骨格座標＋速度予測から次フレームのクロップ枠を
 * 直接算出して第2段骨格モデルへ渡すことで、スマホを含む全端末で解析速度を大幅に高速化する。
 * 信頼度が不足する場合は null を返し、自動的に DEIMv2-N の再検出へフォールバックさせる。
 */
export function estimateTrackingBoxFromLandmarks(
  landmarks: LandmarkPoint[] | null,
  origWidth: number,
  origHeight: number,
  prevBox: DetectedBox | null = null,
  velocityPx: { vx: number; vy: number } = { vx: 0, vy: 0 },
): DetectedBox | null {
  if (!landmarks || landmarks.length <= 28) return null;
  const { avgCoreConfidence, coreAllVisible } = evaluatePoseTrackingConfidence(landmarks);
  if (!coreAllVisible || avgCoreConfidence < 0.45) return null;

  const safeW = Math.max(1, origWidth);
  const safeH = Math.max(1, origHeight);

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let count = 0;

  for (const idx of TRACKING_LANDMARK_INDICES) {
    const pt = landmarks[idx];
    if (!pt || (pt.visibility ?? 0) < 0.28) continue;
    const px = pt.x * safeW;
    const py = pt.y * safeH;
    if (px < minX) minX = px;
    if (px > maxX) maxX = px;
    if (py < minY) minY = py;
    if (py > maxY) maxY = py;
    count += 1;
  }

  if (count < 6 || maxY <= minY) return null;

  const rawW = Math.max(8, maxX - minX);
  const rawH = Math.max(12, maxY - minY);

  // ヘルメット頭頂・スキーブーツ・高速滑走時の移動余白を見込んで外接枠を拡張する
  const padX = Math.max(rawW * 0.26, rawH * 0.18, 12);
  const padTop = Math.max(rawH * 0.25, 14);
  const padBottom = Math.max(rawH * 0.16, 10);

  let cx = (minX + maxX) * 0.5 + velocityPx.vx * 0.55;
  let cy = (minY - padTop + (maxY + padBottom)) * 0.5 + velocityPx.vy * 0.55;
  let boxW = rawW + padX * 2;
  let boxH = rawH + padTop + padBottom;

  // 片腕・片足の一時的な遮蔽で枠サイズが急縮小しないよう直前枠と緩やかにブレンドする
  if (prevBox) {
    const prevW = Math.max(8, prevBox.x2 - prevBox.x1);
    const prevH = Math.max(12, prevBox.y2 - prevBox.y1);
    boxW = Math.max(boxW, prevW * 0.88);
    boxH = Math.max(boxH, prevH * 0.88);
    cx = Math.max(0, Math.min(safeW, cx));
    cy = Math.max(0, Math.min(safeH, cy));
  }

  const x1 = Math.max(0, cx - boxW * 0.5);
  const y1 = Math.max(0, cy - boxH * 0.5);
  const x2 = Math.min(safeW, cx + boxW * 0.5);
  const y2 = Math.min(safeH, cy + boxH * 0.5);
  if (x2 - x1 < 8 || y2 - y1 < 12) return null;

  return { x1, y1, x2, y2, score: avgCoreConfidence };
}
