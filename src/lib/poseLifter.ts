/**
 * 解析結果（2D 骨格）から 3D 姿勢トラックを作るメインスレッド側の入口。
 *
 * `Pose3DTab` と `ComparePose3DPane`（比較タブの 3D 表示）の双方から呼ばれる。
 * 同じ `run.id` に対する推論結果と実行中ジョブをこのモジュールで共有キャッシュすることで、
 * 3D タブで推定した直後に比較タブで 3D 姿勢を選んだ場合（またはその逆）に再推論を省く。
 *
 * 前処理（`buildLiftSequence`）だけをここで行い、ONNX 推論は `liftWorker.ts` に任せる。
 * モデルは `public/models/` または VITE_MODEL_BASE_URL から取得し、Cache Storage に保存される。
 */

import type { AnalyzedRun } from '../types';
import { resolveModelUrl } from './modelLoader';
import { buildLiftSequence, buildPoseTrack, correctShinDepth, type PoseTrack } from './pose3d';
import type { LiftWorkerRequest, LiftWorkerResponse } from './liftWorker';

/** 2D→3D 変換モデルのファイル名（scripts/export-lifter-onnx.py で公式重みから生成する）。 */
export const LIFTER_MODEL_FILE = 'motionagformer-xs-h36m-27.onnx';

/** メモリ上に保持する 3D トラックの最大ラン数（1ラン約 100KB 程度だが古いランは順次破棄する）。 */
const MAX_CACHED_TRACKS = 5;

const trackCache = new Map<string, PoseTrack>();

interface LiftSubscriber {
  onProgress?: (done: number, total: number) => void;
  resolve: (track: PoseTrack) => void;
  reject: (err: unknown) => void;
  cleanup: () => void;
}

interface InFlightLiftJob {
  controller: AbortController;
  lastProgress: { done: number; total: number } | null;
  subscribers: Set<LiftSubscriber>;
}

const inFlightJobs = new Map<string, InFlightLiftJob>();

/** 指定ラン ID の 3D トラックがキャッシュ済みであれば即座に返す。 */
export function getCachedPoseTrack(runId: string): PoseTrack | undefined {
  return trackCache.get(runId);
}

function rememberTrack(runId: string, track: PoseTrack): void {
  if (trackCache.has(runId)) {
    trackCache.delete(runId);
  }
  trackCache.set(runId, track);
  while (trackCache.size > MAX_CACHED_TRACKS) {
    const oldestKey = trackCache.keys().next().value;
    if (oldestKey === undefined) break;
    trackCache.delete(oldestKey);
  }
}

/** Worker を起動して 1 ラン分の 3D トラックを推論する内部関数。 */
function runWorkerLift(
  run: AnalyzedRun,
  onProgress: (done: number, total: number) => void,
  signal: AbortSignal,
): Promise<PoseTrack> {
  const seq = buildLiftSequence(run.frames, run.videoSize);
  if (!seq) return Promise.reject(new Error('3D 化に使える骨格が検出されたコマがありません。'));
  if (signal.aborted) return Promise.reject(new DOMException('中止しました。', 'AbortError'));

  const input2D = seq.input;
  const worker = new Worker(new URL('./liftWorker.ts', import.meta.url), { type: 'module' });
  return new Promise<PoseTrack>((resolve, reject) => {
    const finish = () => {
      worker.terminate();
      signal.removeEventListener('abort', onAbort);
    };
    const onAbort = () => {
      finish();
      reject(new DOMException('中止しました。', 'AbortError'));
    };
    signal.addEventListener('abort', onAbort);
    worker.onmessage = (ev: MessageEvent<LiftWorkerResponse>) => {
      const msg = ev.data;
      if (msg.type === 'progress') {
        onProgress(msg.done, msg.total);
      } else if (msg.type === 'done') {
        finish();
        resolve(buildPoseTrack(seq, correctShinDepth(msg.output, input2D, seq.valid, seq.length)));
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
      // 2D 入力は脛の補正（correctShinDepth）でも使うので、複製を Worker へ移譲する
      input: input2D.slice(),
      length: seq.length,
    };
    worker.postMessage(req, [req.input.buffer]);
  });
}

/**
 * ラン全体を 3D 化する（同一 `run.id` はキャッシュおよび実行中ジョブを共有する）。
 *
 * @param onProgress 推論済み窓数 / 全窓数 を受け取るコールバック。
 * @param signal 呼び出し側の中止シグナル。全ての購読者が中止した時だけ Worker を終了する。
 * @throws 有効な骨格が2フレーム未満、モデル取得失敗、推論失敗の場合。
 */
export function liftRunTo3D(
  run: AnalyzedRun,
  onProgress?: (done: number, total: number) => void,
  signal?: AbortSignal,
): Promise<PoseTrack> {
  if (signal?.aborted) {
    return Promise.reject(new DOMException('中止しました。', 'AbortError'));
  }
  const cached = trackCache.get(run.id);
  if (cached) {
    return Promise.resolve(cached);
  }

  let job = inFlightJobs.get(run.id);
  if (!job) {
    const controller = new AbortController();
    const newJob: InFlightLiftJob = {
      controller,
      lastProgress: null,
      subscribers: new Set(),
    };
    inFlightJobs.set(run.id, newJob);
    job = newJob;

    runWorkerLift(
      run,
      (done, total) => {
        newJob.lastProgress = { done, total };
        for (const sub of newJob.subscribers) {
          sub.onProgress?.(done, total);
        }
      },
      controller.signal,
    )
      .then((track) => {
        inFlightJobs.delete(run.id);
        rememberTrack(run.id, track);
        for (const sub of newJob.subscribers) {
          sub.cleanup();
          sub.resolve(track);
        }
        newJob.subscribers.clear();
      })
      .catch((err: unknown) => {
        inFlightJobs.delete(run.id);
        for (const sub of newJob.subscribers) {
          sub.cleanup();
          sub.reject(err);
        }
        newJob.subscribers.clear();
      });
  }

  const activeJob = job;
  return new Promise<PoseTrack>((resolve, reject) => {
    const onCallerAbort = () => {
      activeJob.subscribers.delete(subscriber);
      reject(new DOMException('中止しました。', 'AbortError'));
      if (activeJob.subscribers.size === 0) {
        inFlightJobs.delete(run.id);
        activeJob.controller.abort();
      }
    };
    const subscriber: LiftSubscriber = {
      onProgress,
      resolve,
      reject,
      cleanup: () => {
        signal?.removeEventListener('abort', onCallerAbort);
      },
    };
    activeJob.subscribers.add(subscriber);
    signal?.addEventListener('abort', onCallerAbort, { once: true });
    if (activeJob.lastProgress) {
      onProgress?.(activeJob.lastProgress.done, activeJob.lastProgress.total);
    }
  });
}
