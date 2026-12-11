/**
 * 追尾ズーム・骨格オーバーレイ・角度 HUD を焼き込んだ解析動画の書き出しモジュール。
 *
 * Canvas + MediaRecorder を用いて、選択されたトリミング区間 `[startSec, endSec]` を
 * MP4（Safari / 対応 Chrome）または WebM としてローカル書き出しする。
 */

import type { FrameMetrics, LandmarkPoint } from '../types';
import { drawMarkupShape, type StrokeShape } from './markup';
import { drawSkeletonOnCanvas } from './skeletonDraw';
import { seekVideoTo } from './poseEngine';
import {
  IDENTITY_VIEWPORT,
  interpolateLandmarksAtTime,
  sampleTrackingViewport,
  type TrackingKeyframe,
} from './trackingView';

/** 書き出し動画の最大長辺ピクセル数（H.264 / VP9 エンコード負荷と画質のバランス）。 */
const EXPORT_MAX_DIM = 1280;

/** 動画書き出し結果。 */
export interface ExportedVideoResult {
  blob: Blob;
  extension: 'mp4' | 'webm';
}

/** ブラウザが対応する最適な MediaRecorder MIME タイプを選択する。 */
function pickSupportedVideoMimeType(): { mimeType: string; extension: 'mp4' | 'webm' } {
  if (typeof MediaRecorder === 'undefined') {
    throw new Error('このブラウザは動画書き出し（MediaRecorder）に対応していません。');
  }
  const candidates: Array<{ mimeType: string; extension: 'mp4' | 'webm' }> = [
    { mimeType: 'video/mp4;codecs=avc1.42E01E', extension: 'mp4' },
    { mimeType: 'video/mp4', extension: 'mp4' },
    { mimeType: 'video/webm;codecs=vp9', extension: 'webm' },
    { mimeType: 'video/webm;codecs=vp8', extension: 'webm' },
    { mimeType: 'video/webm', extension: 'webm' },
  ];
  for (const c of candidates) {
    if (MediaRecorder.isTypeSupported(c.mimeType)) {
      return c;
    }
  }
  return { mimeType: '', extension: 'webm' };
}

/**
 * トリミング区間の動画を、現在の追尾ズーム・骨格オーバーレイ設定のまま録画して Blob として返す。
 */
export async function exportAnnotatedVideo(params: {
  video: HTMLVideoElement;
  startSec: number;
  endSec: number;
  frames: FrameMetrics[];
  trackingCamera: TrackingKeyframe[];
  centerTrack: boolean;
  showSkeleton: boolean;
  showAngles?: boolean;
  markupShapes?: StrokeShape[];
  onProgress?: (percent: number, message: string) => void;
  signal?: AbortSignal;
}): Promise<ExportedVideoResult> {
  const {
    video,
    frames,
    trackingCamera,
    centerTrack,
    showSkeleton,
    showAngles = true,
    markupShapes = [],
    onProgress,
    signal,
  } = params;

  const { mimeType, extension } = pickSupportedVideoMimeType();
  const origW = video.videoWidth || 640;
  const origH = video.videoHeight || 360;
  const scale = Math.min(1, EXPORT_MAX_DIM / Math.max(origW, origH));
  // 動画エンコーダ互換のため偶数サイズへ丸める
  const outW = Math.max(128, Math.round((origW * scale) / 2) * 2);
  const outH = Math.max(128, Math.round((origH * scale) / 2) * 2);

  const canvas = document.createElement('canvas');
  canvas.width = outW;
  canvas.height = outH;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('書き出し用 Canvas を初期化できませんでした。');
  }

  const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : params.endSec;
  const startSec = Math.max(0, Math.min(params.startSec, Math.max(0, duration - 0.1)));
  const endSec = Math.min(duration, Math.max(startSec + 0.2, params.endSec));
  const totalSpan = Math.max(0.2, endSec - startSec);

  const savedTime = video.currentTime;
  const savedRate = video.playbackRate;
  const savedMuted = video.muted;

  onProgress?.(2, '書き出し準備中…');
  video.pause();
  video.muted = true;
  video.playbackRate = 1.0;
  await seekVideoTo(video, startSec, signal);

  const stream = canvas.captureStream(30);
  const recorderOptions: MediaRecorderOptions = mimeType
    ? { mimeType, videoBitsPerSecond: 5_000_000 }
    : { videoBitsPerSecond: 5_000_000 };
  const recorder = new MediaRecorder(stream, recorderOptions);
  const chunks: BlobPart[] = [];

  recorder.ondataavailable = (ev) => {
    if (ev.data && ev.data.size > 0) {
      chunks.push(ev.data);
    }
  };

  /** 1フレーム分の映像・追尾トリミング・骨格・角度 HUD を書き出し Canvas へ描画する。 */
  const renderFrame = (timeSec: number) => {
    const vp =
      centerTrack && trackingCamera.length > 0
        ? sampleTrackingViewport(trackingCamera, timeSec)
        : IDENTITY_VIEWPORT;

    ctx.clearRect(0, 0, outW, outH);
    ctx.drawImage(
      video,
      vp.cropX * origW,
      vp.cropY * origH,
      vp.cropW * origW,
      vp.cropH * origH,
      0,
      0,
      outW,
      outH,
    );

    const pose = frames.length > 0 ? interpolateLandmarksAtTime(frames, timeSec) : null;
    if (showSkeleton && pose) {
      // 追尾トリミング領域に合わせてランドマークを 0〜1 出力座標へ再射影する
      const projected: LandmarkPoint[] = pose.landmarks.map((pt) => ({
        x: (pt.x - vp.cropX) / vp.cropW,
        y: (pt.y - vp.cropY) / vp.cropH,
        z: pt.z,
        visibility: pt.visibility,
      }));
      drawSkeletonOnCanvas(ctx, projected, outW, outH, 0, 0.92, 1);
    }

    for (const shape of markupShapes) {
      drawMarkupShape(ctx, shape, outW, outH);
    }

    if (showAngles && pose?.nearestFrame.detected) {
      const f = pose.nearestFrame;
      const pills = [
        `内傾 ${f.bodyInclinationDeg}°`,
        `外向傾 ${f.angulationDeg}°`,
        `肩 ${f.shoulderTiltDeg}°`,
        `左膝 ${f.leftKneeFlexionDeg}°`,
        `右膝 ${f.rightKneeFlexionDeg}°`,
      ];
      ctx.save();
      const fontSize = Math.max(13, Math.round(outW / 54));
      ctx.font = `600 ${fontSize}px -apple-system, BlinkMacSystemFont, sans-serif`;
      let curX = 12;
      const pillY = 12;
      const pillH = fontSize + 10;
      for (const text of pills) {
        const tw = ctx.measureText(text).width + 14;
        ctx.fillStyle = 'rgba(11, 18, 32, 0.78)';
        ctx.fillRect(curX, pillY, tw, pillH);
        ctx.fillStyle = '#f8fafc';
        ctx.fillText(text, curX + 7, pillY + fontSize + 2);
        curX += tw + 6;
      }
      ctx.restore();
    }
  };

  try {
    const blob = await new Promise<Blob>((resolve, reject) => {
      let rafId = 0;
      let finished = false;

      const stopRecording = (abortErr?: Error) => {
        if (finished) return;
        finished = true;
        if (rafId) window.cancelAnimationFrame(rafId);
        video.pause();
        signal?.removeEventListener('abort', onAbort);

        if (abortErr) {
          try {
            if (recorder.state !== 'inactive') recorder.stop();
          } catch {
            // 無視
          }
          reject(abortErr);
          return;
        }

        recorder.onstop = () => {
          resolve(new Blob(chunks, { type: mimeType || 'video/webm' }));
        };
        recorder.onerror = () => {
          reject(new Error('動画のエンコード中にエラーが発生しました。'));
        };

        if (recorder.state !== 'inactive') {
          recorder.stop();
        } else {
          resolve(new Blob(chunks, { type: mimeType || 'video/webm' }));
        }
      };

      const onAbort = () => {
        stopRecording(new DOMException('動画の書き出しがキャンセルされました。', 'AbortError'));
      };
      signal?.addEventListener('abort', onAbort, { once: true });

      const step = () => {
        if (finished) return;
        const t = video.currentTime;
        renderFrame(t);
        const pct = Math.min(99, Math.max(5, Math.round(((t - startSec) / totalSpan) * 95) + 4));
        onProgress?.(pct, `動画を書き出し中… (${pct}%)`);

        if (t >= endSec - 0.02 || video.ended) {
          stopRecording();
          return;
        }
        rafId = window.requestAnimationFrame(step);
      };

      renderFrame(startSec);
      recorder.start(250);
      video
        .play()
        .then(() => {
          rafId = window.requestAnimationFrame(step);
        })
        .catch(() => {
          stopRecording(new Error('書き出し用の動画再生を開始できませんでした。'));
        });
    });

    onProgress?.(100, '動画書き出し完了');
    return { blob, extension };
  } finally {
    stream.getTracks().forEach((tr) => tr.stop());
    video.pause();
    video.playbackRate = savedRate;
    video.muted = savedMuted;
    if (Number.isFinite(savedTime)) {
      video.currentTime = savedTime;
    }
  }
}

/**
 * 3D 姿勢タブの再生映像を、現在の視点・選択中の再生速度のまま録画して Blob として返す。
 *
 * 初回バンドルへ three.js を巻き込まないよう、3D シーンそのものは受け取らず、
 * 時刻 `timeSec` のフレームを描画して WebGL キャンバスを返す `renderAtTime` コールバックを受け取る。
 *
 * @param params.startSec 書き出し開始時刻（秒）。
 * @param params.endSec 書き出し終了時刻（秒）。
 * @param params.playbackRate 再生速度倍率（例: 0.25, 0.5, 1.0）。スロー倍率に応じて出力動画の長さも伸びる。
 * @param params.renderAtTime 指定時刻の 3D シーンを即座に描画し、その描画直後の Canvas を返す関数。
 */
export async function exportPose3DVideo(params: {
  startSec: number;
  endSec: number;
  playbackRate: number;
  renderAtTime: (timeSec: number) => HTMLCanvasElement;
  onProgress?: (percent: number, message: string) => void;
  signal?: AbortSignal;
}): Promise<ExportedVideoResult> {
  const { renderAtTime, onProgress, signal } = params;
  if (signal?.aborted) {
    throw new DOMException('動画の書き出しがキャンセルされました。', 'AbortError');
  }

  const { mimeType, extension } = pickSupportedVideoMimeType();
  const rate = Math.max(0.1, params.playbackRate || 1.0);
  const startSec = params.startSec;
  const endSec = Math.max(startSec + 0.1, params.endSec);
  const totalSpan = Math.max(0.1, endSec - startSec);

  const firstSrc = renderAtTime(startSec);
  const origW = firstSrc.width || 640;
  const origH = firstSrc.height || 480;
  const scale = Math.min(1, EXPORT_MAX_DIM / Math.max(origW, origH));
  // H.264 / VP9 エンコーダ互換のため偶数サイズへ丸める
  const outW = Math.max(128, Math.round((origW * scale) / 2) * 2);
  const outH = Math.max(128, Math.round((origH * scale) / 2) * 2);

  const canvas = document.createElement('canvas');
  canvas.width = outW;
  canvas.height = outH;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('3D 書き出し用 Canvas を初期化できませんでした。');
  }

  const copyFrame = (timeSec: number) => {
    const src = renderAtTime(timeSec);
    ctx.fillStyle = '#0b1220';
    ctx.fillRect(0, 0, outW, outH);
    ctx.drawImage(src, 0, 0, outW, outH);
  };

  onProgress?.(2, '3D 動画の書き出し準備中…');
  // Chromium で captureStream(fps) のフレームバッファを確実に初期化するため、先に1フレーム描画しておく
  copyFrame(startSec);

  const stream = canvas.captureStream(30);
  const recorderOptions: MediaRecorderOptions = mimeType
    ? { mimeType, videoBitsPerSecond: 4_000_000 }
    : { videoBitsPerSecond: 4_000_000 };
  const recorder = new MediaRecorder(stream, recorderOptions);
  const chunks: BlobPart[] = [];
  let encoderReady = false;

  recorder.ondataavailable = (ev) => {
    if (ev.data && ev.data.size > 0) {
      encoderReady = true;
      chunks.push(ev.data);
    }
  };

  try {
    const blob = await new Promise<Blob>((resolve, reject) => {
      let timerId = 0;
      let finished = false;

      const stopRecording = (abortErr?: Error) => {
        if (finished) return;
        finished = true;
        if (timerId) window.clearTimeout(timerId);
        signal?.removeEventListener('abort', onAbort);

        if (abortErr) {
          try {
            if (recorder.state !== 'inactive') recorder.stop();
          } catch {
            // 無視
          }
          reject(abortErr);
          return;
        }

        recorder.onstop = () => {
          resolve(new Blob(chunks, { type: mimeType || 'video/webm' }));
        };
        recorder.onerror = () => {
          reject(new Error('3D 動画のエンコード中にエラーが発生しました。'));
        };

        if (recorder.state !== 'inactive') {
          recorder.stop();
        } else {
          resolve(new Blob(chunks, { type: mimeType || 'video/webm' }));
        }
      };

      const onAbort = () => {
        stopRecording(new DOMException('動画の書き出しがキャンセルされました。', 'AbortError'));
      };
      signal?.addEventListener('abort', onAbort, { once: true });

      // Chromium の H.264 MediaRecorder は初回起動時にエンコーダ初期化へ約 600〜700ms かかり、
      // その間に描画したフレームが落ちる（2026-12-12 実測）。最初のチャンクが届く（または最大 1.2 秒経過する）
      // までは先頭フレームを描き続けて待機し、準備完了時点から時刻進行を始める。
      const bootAt = performance.now();
      let startedAt: number | null = null;
      recorder.start(80);
      copyFrame(startSec);

      // requestAnimationFrame ではなく 33ms 間隔（約30fps）タイマーで駆動することで、
      // 書き出し中に一時的に非フォーカスになっても進行が完全に止まらないようにする
      const step = () => {
        if (finished) return;
        const now = performance.now();
        if (startedAt === null && (encoderReady || now - bootAt >= 1200)) {
          startedAt = now;
        }
        if (startedAt === null) {
          copyFrame(startSec);
          timerId = window.setTimeout(step, 33);
          return;
        }

        const elapsedSec = (now - startedAt) / 1000;
        const simTime = Math.min(endSec, startSec + elapsedSec * rate);
        copyFrame(simTime);
        const pct = Math.min(99, Math.max(5, Math.round(((simTime - startSec) / totalSpan) * 95) + 4));
        onProgress?.(pct, `3D 動画を書き出し中… (${pct}%)`);

        if (simTime >= endSec - 1e-4) {
          // 最終フレームに 1 コマ分の表示時間を与えてから stop する
          timerId = window.setTimeout(() => stopRecording(), 50);
          return;
        }
        timerId = window.setTimeout(step, 33);
      };

      timerId = window.setTimeout(step, 33);
    });

    onProgress?.(100, '3D 動画書き出し完了');
    return { blob, extension };
  } finally {
    stream.getTracks().forEach((tr) => tr.stop());
  }
}
