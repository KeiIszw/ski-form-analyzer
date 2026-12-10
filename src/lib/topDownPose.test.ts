/**
 * topDownPose モジュールの単体テスト。
 *
 * DEIMv2-Wholebody34 の人物枠抽出・スキーヤー追跡選択・RTMPose クロップ座標計算・
 * テンソル前処理・COCO-WholeBody 133点→33点ランドマーク逆写像の正確性を検証する。
 */

import { describe, expect, it } from 'vitest';
import {
  RTMPOSE_INPUT_HEIGHT,
  RTMPOSE_INPUT_WIDTH,
  computeBoxIoU,
  computeInitialTapRoi,
  computeRtmposeCropSpec,
  computeTrackingRoi,
  decodeRtmposeSimccToLandmarks33,
  decodeVitPoseHeatmapsToLandmarks33,
  estimateTrackingBoxFromLandmarks,
  evaluatePoseTrackingConfidence,
  mapCocoWholeBody133ToLandmarks33,
  parseDeimv2BodyBoxes,
  parseDeimv2BodyBoxesInRoi,
  parseDeimv2CocoPersonBoxesInRoi,
  rgbaToDeimv2BgrTensor,
  rgbaToDeimv2CocoRgbTensor,
  rgbaToRtmposeRgbTensor,
  selectTargetSkierBox,
} from './topDownPose';
import { POSE_INDEX } from './skiMetrics';

describe('parseDeimv2BodyBoxes', () => {
  it('classId=0（body）かつ閾値以上の枠だけを元解像度ピクセル座標へ変換して抽出する', () => {
    // 3クエリ分: [body高信頼, head(class=7), body低信頼]
    const raw = new Float32Array([
      0, 0.2, 0.1, 0.6, 0.9, 0.88,
      7, 0.3, 0.1, 0.4, 0.25, 0.95,
      0, 0.1, 0.1, 0.2, 0.3, 0.12,
    ]);

    const boxes = parseDeimv2BodyBoxes(raw, 3, 1000, 500, 0.3);
    expect(boxes).toHaveLength(1);
    expect(boxes[0].x1).toBeCloseTo(200, 3);
    expect(boxes[0].y1).toBeCloseTo(50, 3);
    expect(boxes[0].x2).toBeCloseTo(600, 3);
    expect(boxes[0].y2).toBeCloseTo(450, 3);
    expect(boxes[0].score).toBeCloseTo(0.88, 3);
  });
});

describe('selectTargetSkierBox', () => {
  it('初回フレームでは画面端の小さな背景人物より中央付近の主スキーヤーを選ぶ', () => {
    const bgPerson = { x1: 20, y1: 30, x2: 50, y2: 90, score: 0.85 };
    const mainSkier = { x1: 420, y1: 150, x2: 560, y2: 420, score: 0.82 };

    const picked = selectTargetSkierBox([bgPerson, mainSkier], null, 1000, 600);
    expect(picked).toEqual(mainSkier);
  });

  it('追跡中フレームではスコアが僅かに高い別人物へ乗り換えず前フレーム近傍を継続追跡する', () => {
    const prev = { x1: 400, y1: 140, x2: 540, y2: 400, score: 0.85 };
    const tracked = { x1: 415, y1: 145, x2: 555, y2: 405, score: 0.72 };
    const passerby = { x1: 50, y1: 120, x2: 200, y2: 420, score: 0.95 };

    expect(computeBoxIoU(prev, tracked)).toBeGreaterThan(0.7);
    const picked = selectTargetSkierBox([passerby, tracked], prev, 1000, 600);
    expect(picked).toEqual(tracked);
  });
});

describe('computeRtmposeCropSpec', () => {
  it('縦長枠に対して 1.25 倍・アスペクト 3:4 補正と画面端クリッピングを正確に計算する', () => {
    // 画面左端に接する人物枠（100×200）
    const box = { x1: 10, y1: 50, x2: 110, y2: 250, score: 0.9 };
    const spec = computeRtmposeCropSpec(box, 640, 360);

    expect(spec.bboxWidthInt).toBe(100);
    expect(spec.bboxHeightInt).toBe(200);
    // bh*1.25 = 250、250*0.75 = 187.5 > 100*1.25(125) なので scaleW=187.5, scaleH=250
    expect(spec.scaleW).toBeCloseTo(187.5, 4);
    expect(spec.scaleH).toBeCloseTo(250, 4);
    // 左端が 0 未満になるため srcRect.x=0 にクリップされ、dstRect.x > 0 にオフセットされる
    expect(spec.srcRect.x).toBe(0);
    expect(spec.dstRect.x).toBeGreaterThan(0);
    expect(spec.dstRect.x + spec.dstRect.width).toBeCloseTo(RTMPOSE_INPUT_WIDTH, 3);
    expect(spec.dstRect.height).toBeCloseTo(RTMPOSE_INPUT_HEIGHT, 3);
  });
});

describe('tensor preprocessors & landmark mapping', () => {
  it('RGBA を DEIMv2 用 BGR NCHW および RTMPose 用正規化 RGB NCHW へ変換する', () => {
    const rgba = new Uint8ClampedArray([10, 20, 30, 255, 100, 150, 200, 255]);
    const bgr = rgbaToDeimv2BgrTensor(rgba, 2, 1);
    // [B0, B1, G0, G1, R0, R1]
    expect(Array.from(bgr)).toEqual([30, 200, 20, 150, 10, 100]);

    const rgbNorm = rgbaToRtmposeRgbTensor(rgba, 2, 1);
    expect(rgbNorm[0]).toBeCloseTo((10 - 123.675) / 58.395, 4);
    expect(rgbNorm[2]).toBeCloseTo((20 - 116.28) / 57.12, 4);
    expect(rgbNorm[4]).toBeCloseTo((30 - 103.53) / 57.375, 4);
  });

  it('COCO-WholeBody 133点出力を元画像正規化の 33点ランドマークへ正しく写像する', () => {
    const kp133 = new Float32Array(133 * 3);
    // left_shoulder (COCO 5 -> MP 11): bbox 相対 (40, 60), score=1.08 (クランプ確認)
    kp133[5 * 3] = 40;
    kp133[5 * 3 + 1] = 60;
    kp133[5 * 3 + 2] = 1.08;
    // right_ankle (COCO 16 -> MP 28): bbox 相対 (80, 220), score=0.75
    kp133[16 * 3] = 80;
    kp133[16 * 3 + 1] = 220;
    kp133[16 * 3 + 2] = 0.75;
    // left_big_toe (COCO 17 -> MP 31): bbox 相対 (30, 240), score=0.65
    kp133[17 * 3] = 30;
    kp133[17 * 3 + 1] = 240;
    kp133[17 * 3 + 2] = 0.65;

    const landmarks = mapCocoWholeBody133ToLandmarks33(kp133, 100, 50, 1000, 500);
    expect(landmarks).toHaveLength(33);
    expect(landmarks[POSE_INDEX.LEFT_SHOULDER].x).toBeCloseTo(140 / 1000, 5);
    expect(landmarks[POSE_INDEX.LEFT_SHOULDER].y).toBeCloseTo(110 / 500, 5);
    expect(landmarks[POSE_INDEX.LEFT_SHOULDER].visibility).toBe(1);
    expect(landmarks[POSE_INDEX.RIGHT_ANKLE].x).toBeCloseTo(180 / 1000, 5);
    expect(landmarks[POSE_INDEX.RIGHT_ANKLE].y).toBeCloseTo(270 / 500, 5);
    expect(landmarks[31].x).toBeCloseTo(130 / 1000, 5);
    expect(landmarks[31].y).toBeCloseTo(290 / 500, 5);
  });
});

describe('tracking ROI & initial tap lock-on', () => {
  it('遠景スキーヤーの周辺を中央トリミングした追尾 ROI を算出し、ROI 出力を元座標へ復元する', () => {
    const prev = { x1: 900, y1: 450, x2: 980, y2: 600, score: 0.85 };
    const roi = computeTrackingRoi(prev, 1920, 1080);
    expect(roi).not.toBeNull();
    // 150 * 3.2 = 480px 四方の ROI が (940, 525) を中心に生成される
    expect(roi!.width).toBeCloseTo(480, 1);
    expect(roi!.height).toBeCloseTo(480, 1);
    expect(roi!.x + roi!.width * 0.5).toBeCloseTo(940, 1);
    expect(roi!.y + roi!.height * 0.5).toBeCloseTo(525, 1);

    // ROI 内の正規化 (0.4, 0.3)-(0.6, 0.7) が元動画ピクセルへ正確に復元される
    const raw = new Float32Array([0, 0.4, 0.3, 0.6, 0.7, 0.91]);
    const restored = parseDeimv2BodyBoxesInRoi(raw, 1, roi!, 0.3);
    expect(restored).toHaveLength(1);
    expect(restored[0].x1).toBeCloseTo(roi!.x + 0.4 * roi!.width, 3);
    expect(restored[0].y1).toBeCloseTo(roi!.y + 0.3 * roi!.height, 3);
  });

  it('被写体が画面の大部分を占める近景では ROI を作らず全画面検出に委ねる', () => {
    const closeSkier = { x1: 200, y1: 100, x2: 800, y2: 950, score: 0.9 };
    expect(computeTrackingRoi(closeSkier, 1000, 1000)).toBeNull();
  });

  it('初期タップ位置の ROI 生成とタップ位置に最も近いスキーヤーのロックオンを行う', () => {
    const tap = { x: 0.2, y: 0.5 };
    const roi = computeInitialTapRoi(tap, 1920, 1080);
    expect(roi).not.toBeNull();
    expect(roi!.x).toBeGreaterThanOrEqual(0);
    expect(roi!.y).toBeGreaterThanOrEqual(0);

    const leftSkier = { x1: 350, y1: 450, x2: 430, y2: 610, score: 0.72 };
    const centerSkier = { x1: 900, y1: 400, x2: 1040, y2: 680, score: 0.96 };
    const picked = selectTargetSkierBox([centerSkier, leftSkier], null, 1920, 1080, tap);
    expect(picked).toEqual(leftSkier);
  });
});

describe('DEIMv2-COCO & ViTPose / RTMPose-SimCC decoders', () => {
  it('DEIMv2-N (COCO) の RGB 0..1 前処理と ROI 人物枠復元を行う', () => {
    const rgba = new Uint8ClampedArray([255, 128, 0, 255]);
    const rgb = rgbaToDeimv2CocoRgbTensor(rgba, 1, 1);
    expect(rgb[0]).toBeCloseTo(1, 4);
    expect(rgb[1]).toBeCloseTo(128 / 255, 4);
    expect(rgb[2]).toBeCloseTo(0, 4);

    const roi = { x: 200, y: 100, width: 400, height: 400 };
    const boxes = parseDeimv2CocoPersonBoxesInRoi(
      BigInt64Array.from([0n, 2n]),
      new Float32Array([50, 40, 150, 240, 10, 10, 80, 80]),
      new Float32Array([0.85, 0.95]),
      roi,
      0.3,
    );
    expect(boxes).toHaveLength(1);
    expect(boxes[0].x1).toBe(250);
    expect(boxes[0].y1).toBe(140);
    expect(boxes[0].x2).toBe(350);
    expect(boxes[0].y2).toBe(340);
  });

  it('ViTPose ヒートマップをサブピクセル補正付きで 33点正規化座標へ復号する', () => {
    const hm = new Float32Array(17 * 64 * 48);
    // left_shoulder (COCO 5 -> MP 11) のピークを (px=24, py=16) に設定し右隣をやや高くする
    const plane = 64 * 48;
    hm[5 * plane + 16 * 48 + 24] = 0.88;
    hm[5 * plane + 16 * 48 + 25] = 0.5;
    hm[5 * plane + 16 * 48 + 23] = 0.2;

    const cropSpec = { cropX1: 100, cropY1: 50, scaleW: 192, scaleH: 256 };
    const lm = decodeVitPoseHeatmapsToLandmarks33(hm, cropSpec, 1000, 500, 17, 48, 64);
    // (24 + 0.25) / 48 * 192 + 100 = 197.0 -> 0.197
    expect(lm[POSE_INDEX.LEFT_SHOULDER].x).toBeCloseTo(197 / 1000, 4);
    expect(lm[POSE_INDEX.LEFT_SHOULDER].visibility).toBeCloseTo(0.88, 4);
  });

  it('RTMPose Body7-Halpe26 の SimCC 出力から体幹・足先を 33点へ復号する', () => {
    const sx = new Float32Array(26 * 384);
    const sy = new Float32Array(26 * 512);
    // left_big_toe (Halpe26 idx 20 -> MP 31): binX=192 (->96px), binY=256 (->128px)
    sx[20 * 384 + 192] = 0.78;
    sy[20 * 512 + 256] = 0.72;

    const cropSpec = { cropX1: 100, cropY1: 100, scaleW: 192, scaleH: 256 };
    const lm = decodeRtmposeSimccToLandmarks33(sx, sy, 26, cropSpec, 1000, 1000);
    expect(lm[31].x).toBeCloseTo(196 / 1000, 4);
    expect(lm[31].y).toBeCloseTo(228 / 1000, 4);
    expect(lm[31].visibility).toBeCloseTo(0.72, 4);
  });

  it('高信頼な骨格ランドマークから次フレーム追尾用バウンディングボックスを速度予測付きで算出する', () => {
    const lm = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0, visibility: 0 }));
    lm[11] = { x: 0.45, y: 0.35, z: 0, visibility: 0.9 };
    lm[12] = { x: 0.55, y: 0.35, z: 0, visibility: 0.9 };
    lm[23] = { x: 0.46, y: 0.55, z: 0, visibility: 0.88 };
    lm[24] = { x: 0.54, y: 0.55, z: 0, visibility: 0.88 };
    lm[27] = { x: 0.44, y: 0.78, z: 0, visibility: 0.85 };
    lm[28] = { x: 0.56, y: 0.78, z: 0, visibility: 0.85 };

    const conf = evaluatePoseTrackingConfidence(lm);
    expect(conf.coreAllVisible).toBe(true);
    expect(conf.avgCoreConfidence).toBeGreaterThan(0.8);

    const box = estimateTrackingBoxFromLandmarks(lm, 1000, 1000, null, { vx: 20, vy: 0 });
    expect(box).not.toBeNull();
    // 速度予測 (vx=20 * 0.55 = +11px) により中心が 500px より右へシフトし、頭頂・足元余白も含む
    const cx = (box!.x1 + box!.x2) * 0.5;
    expect(cx).toBeGreaterThan(505);
    expect(box!.y1).toBeLessThan(350);
    expect(box!.y2).toBeGreaterThan(780);

    // 信頼度が低い場合は null を返して検出器フォールバックを促す
    lm[27].visibility = 0.1;
    expect(estimateTrackingBoxFromLandmarks(lm, 1000, 1000)).toBeNull();
  });
});
