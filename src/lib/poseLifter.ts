/**
 * 解析結果（2D 骨格）から 3D 姿勢トラックを作るメインスレッド側の入口。
 *
 * `Pose3DTab` が `liftRunTo3D(run, ...)` を呼ぶ。前処理（`buildLiftSequence`）だけをここで行い、
 * ONNX 推論は `liftWorker.ts` に任せる。モデルは `public/models/` または VITE_MODEL_BASE_URL から
 * 取得し、Cache Storage に保存される（modelLoader.ts と同じ仕組み）。
 */

import type { AnalyzedRun } from '../types';
import { resolveModelUrl } from './modelLoader';
import { buildLiftSequence, buildPoseTrack, type PoseTrack } from './pose3d';
import type { LiftWorkerRequest, LiftWorkerResponse } from './liftWorker';

/** 2D→3D 変換モデルのファイル名（scripts/export-lifter-onnx.py で公式重みから生成する）。 */
export const LIFTER_MODEL_FILE = 'motionagformer-xs-h36m-27.onnx';

/**
 * ラン全体を 3D 化する。
 *
 * @param onProgress 推論済み窓数 / 全窓数 を受け取るコールバック。
 * @param signal 中止すると Worker を即時終了し、AbortError で reject する。
 * @throws 有効な骨格が2フレーム未満、モデル取得失敗、推論失敗の場合。
 */
export function liftRunTo3D(
  run: AnalyzedRun,
  onProgress?: (done: number, total: number) => void,
  signal?: AbortSignal,
): Promise<PoseTrack> {
  const seq = buildLiftSequence(run.frames, run.videoSize);
  if (!seq) return Promise.reject(new Error('3D 化に使える骨格が検出されたコマがありません。'));
  if (signal?.aborted) return Promise.reject(new DOMException('中止しました。', 'AbortError'));

  const worker = new Worker(new URL('./liftWorker.ts', import.meta.url), { type: 'module' });
  return new Promise<PoseTrack>((resolve, reject) => {
    const finish = () => {
      worker.terminate();
      signal?.removeEventListener('abort', onAbort);
    };
    const onAbort = () => {
      finish();
      reject(new DOMException('中止しました。', 'AbortError'));
    };
    signal?.addEventListener('abort', onAbort);
    worker.onmessage = (ev: MessageEvent<LiftWorkerResponse>) => {
      const msg = ev.data;
      if (msg.type === 'progress') {
        onProgress?.(msg.done, msg.total);
      } else if (msg.type === 'done') {
        finish();
        resolve(buildPoseTrack(seq, msg.output));
      } else {
        finish();
        reject(new Error(msg.message));
      }
    };
    worker.onerror = (ev) => {
      finish();
      reject(new Error(ev.message || '3D 推定 Worker でエラーが発生しました。'));
    };
    const req: LiftWorkerRequest = {
      type: 'run',
      modelUrl: resolveModelUrl(LIFTER_MODEL_FILE),
      // seq.input は buildPoseTrack で使わないので、コピーせず Worker へ移譲する
      input: seq.input,
      length: seq.length,
    };
    worker.postMessage(req, [seq.input.buffer]);
  });
}
