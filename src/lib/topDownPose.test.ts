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
  computeRtmposeCropSpec,
  mapCocoWholeBody133ToLandmarks33,
  parseDeimv2BodyBoxes,
  rgbaToDeimv2BgrTensor,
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
