/**
 * 2D 骨格列 → 3D 姿勢（MotionAGFormer-XS）の推論を行う Web Worker。
 *
 * `poseLifter.ts` が 3D タブ表示時に1ジョブにつき1つ生成し、完了・中止時に terminate する。
 * 推論は1窓あたり数百ミリ秒かかり、ランによっては数十窓になるため、UI スレッドを止めないよう Worker で行う。
 *
 * 入力: { type: 'run', modelUrl, input: [length,17,3], length }（input は transfer される）
 * 出力: 'progress'（窓ごと）→ 'done'（[length,17,3] のカメラ座標 3D、正規化単位）または 'error'
 */

import * as ort from 'onnxruntime-web/wasm';
import { fetchModelBytesWithCache } from './modelLoader';
import { LIFT_WINDOW_FRAMES, extractWindow, mergeWindowOutputs, planLiftWindows } from './pose3d';

/** poseWorker.ts と同じ ONNX Runtime Web の WASM 配信元（package.json のバージョンと一致させる）。 */
const ORT_WASM_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';

export type LiftWorkerRequest = { type: 'run'; modelUrl: string; input: Float32Array; length: number };

export type LiftWorkerResponse =
  | { type: 'progress'; done: number; total: number }
  | { type: 'done'; output: Float32Array }
  | { type: 'error'; message: string };

const post = (msg: LiftWorkerResponse, transfer: Transferable[] = []) =>
  (self as unknown as Worker).postMessage(msg, transfer);

self.onmessage = async (ev: MessageEvent<LiftWorkerRequest>) => {
  const req = ev.data;
  if (req.type !== 'run') return;
  try {
    // poseWorker.ts と同じく、SharedArrayBuffer を要求しない単一スレッド WASM で動かす
    ort.env.wasm.wasmPaths = ORT_WASM_CDN;
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    const bytes = await fetchModelBytesWithCache(req.modelUrl);
    const session = await ort.InferenceSession.create(bytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });

    const seq = { input: req.input, length: req.length };
    const starts = planLiftWindows(req.length);
    const outputs: Float32Array[] = [];
    // 公式デモは左右反転を加えた2回推論の平均（flip TTA）を使うが、合成スキー動作での検証（2026-12-12）では
    // 誤差の改善が約 1mm（P-MPJPE 33.7→32.8mm）だけで推論時間が2倍になるため、1回推論にしている
    for (let w = 0; w < starts.length; w += 1) {
      const tensor = new ort.Tensor('float32', extractWindow(seq, starts[w]), [1, LIFT_WINDOW_FRAMES, 17, 3]);
      const result = await session.run({ [session.inputNames[0]]: tensor });
      outputs.push(Float32Array.from(result[session.outputNames[0]].data as Float32Array));
      post({ type: 'progress', done: w + 1, total: starts.length });
    }
    const merged = mergeWindowOutputs(req.length, starts, outputs);
    post({ type: 'done', output: merged }, [merged.buffer]);
  } catch (err) {
    post({ type: 'error', message: err instanceof Error ? err.message : String(err) });
  }
};
