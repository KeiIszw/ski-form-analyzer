/**
 * 「並列比較＆マークアップ（Compare）」タブコンポーネント。
 *
 * 2本のスキー動画（例: 自分の過去ランと今回、またはお手本と自分）を並べて
 * 同期ポイント合わせ・スロー再生・コマ送りを行うとともに、
 * 動画実アスペクト比に完全一致した Canvas オーバーレイへ自由線・直線・3点角度計測を描画できる。
 */

import React, { useEffect, useRef, useState } from 'react';
import { computeJointAngleDeg } from '../lib/skiMetrics';

interface CompareTabProps {
  /** タブが現在表示中か（非表示時は自動一時停止・再表示時に Canvas を再計測する）。 */
  isActive: boolean;
  /** 解析タブで読み込み済みの動画 URL（動画Aの初期値として引き継ぐ。破棄は App 側が管理）。 */
  primaryVideoUrl: string | null;
}

type DrawTool = 'none' | 'pen' | 'line' | 'angle';

interface StrokeShape {
  tool: 'pen' | 'line' | 'angle';
  color: string;
  points: Array<{ x: number; y: number }>;
}

/** 30fps 動画向けの標準1コマ送り幅（秒）。 */
const FRAME_STEP_SEC = 1 / 30;

export const CompareTab: React.FC<CompareTabProps> = ({ isActive, primaryVideoUrl }) => {
  const videoARef = useRef<HTMLVideoElement | null>(null);
  const videoBRef = useRef<HTMLVideoElement | null>(null);

  // このタブ内で独自に選んだ動画のみローカル Blob URL として管理・解放する
  const [localUrlA, setLocalUrlA] = useState<string | null>(null);
  const [localUrlB, setLocalUrlB] = useState<string | null>(null);
  const [syncOffsetA, setSyncOffsetA] = useState(0);
  const [syncOffsetB, setSyncOffsetB] = useState(0);
  const [playbackRate, setPlaybackRate] = useState(0.5);
  const [isPlaying, setIsPlaying] = useState(false);

  const [drawTool, setDrawTool] = useState<DrawTool>('none');
  const [drawColor, setDrawColor] = useState('#38bdf8');
  const [shapesA, setShapesA] = useState<StrokeShape[]>([]);
  const [shapesB, setShapesB] = useState<StrokeShape[]>([]);

  const urlA = localUrlA ?? primaryVideoUrl;
  const urlB = localUrlB;

  // ローカル生成した Blob URL のメモリリークを防ぐため差し替え・アンマウント時に解放する
  useEffect(() => {
    return () => {
      if (localUrlA) URL.revokeObjectURL(localUrlA);
    };
  }, [localUrlA]);

  useEffect(() => {
    return () => {
      if (localUrlB) URL.revokeObjectURL(localUrlB);
    };
  }, [localUrlB]);

  // 解析タブの動画が変わった際に同期点・描画の整合性を保つ（動画Aを自動引き継ぎ中の場合）
  useEffect(() => {
    if (!localUrlA) {
      setSyncOffsetA(0);
      setShapesA([]);
    }
  }, [primaryVideoUrl, localUrlA]);

  // 他タブへ切り替えた際は再生を止めてリソース消費を防ぐ
  useEffect(() => {
    if (!isActive && isPlaying) {
      videoARef.current?.pause();
      videoBRef.current?.pause();
      setIsPlaying(false);
    }
  }, [isActive, isPlaying]);

  useEffect(() => {
    if (videoARef.current) videoARef.current.playbackRate = playbackRate;
    if (videoBRef.current) videoBRef.current.playbackRate = playbackRate;
  }, [playbackRate]);

  const handleFilePick = (side: 'A' | 'B', file: File) => {
    const nextUrl = URL.createObjectURL(file);
    if (side === 'A') {
      setLocalUrlA(nextUrl);
      setSyncOffsetA(0);
      setShapesA([]);
    } else {
      setLocalUrlB(nextUrl);
      setSyncOffsetB(0);
      setShapesB([]);
    }
  };

  const toggleSyncPlay = () => {
    const a = videoARef.current;
    const b = videoBRef.current;
    if (isPlaying) {
      a?.pause();
      b?.pause();
      setIsPlaying(false);
    } else {
      if (a) {
        a.playbackRate = playbackRate;
        void a.play();
      }
      if (b) {
        b.playbackRate = playbackRate;
        void b.play();
      }
      setIsPlaying(true);
    }
  };

  const jumpToSyncStart = () => {
    const a = videoARef.current;
    const b = videoBRef.current;
    a?.pause();
    b?.pause();
    setIsPlaying(false);
    if (a) a.currentTime = clampVideoTime(a, syncOffsetA);
    if (b) b.currentTime = clampVideoTime(b, syncOffsetB);
  };

  const stepBoth = (deltaSec: number) => {
    const a = videoARef.current;
    const b = videoBRef.current;
    a?.pause();
    b?.pause();
    setIsPlaying(false);
    if (a) a.currentTime = clampVideoTime(a, a.currentTime + deltaSec);
    if (b) b.currentTime = clampVideoTime(b, b.currentTime + deltaSec);
  };

  const handleAnyVideoEnded = () => {
    const aPaused = !videoARef.current || videoARef.current.paused || videoARef.current.ended;
    const bPaused = !videoBRef.current || videoBRef.current.paused || videoBRef.current.ended;
    if (aPaused && bPaused) {
      setIsPlaying(false);
    }
  };

  return (
    <>
      <div className="card">
        <div className="card-title">
          <span>2動画の並列同期比較 & マークアップ</span>
        </div>

        <div className="playback-bar" style={{ marginTop: 0, marginBottom: 10 }}>
          <div className="playback-transport">
            <button
              type="button"
              className="btn btn-icon"
              disabled={!urlA && !urlB}
              onClick={jumpToSyncStart}
              aria-label="最初（同期点）に戻る"
              title="最初（同期点）に戻る"
            >
              <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                <rect x="4.5" y="5" width="2.4" height="14" rx="1" />
                <path d="M13.5 5.8L7.2 12l6.3 6.2V5.8z" />
                <path d="M19.8 5.8L13.5 12l6.3 6.2V5.8z" />
              </svg>
            </button>
            <button
              type="button"
              className="btn btn-icon"
              disabled={!urlA && !urlB}
              onClick={() => stepBoth(-FRAME_STEP_SEC)}
              aria-label="1コマ戻る"
              title="1コマ戻る"
            >
              <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                <rect x="5" y="5" width="2.5" height="14" rx="1" />
                <path d="M18.5 5.6L9.5 12l9 6.4V5.6z" />
              </svg>
            </button>
            <button
              type="button"
              className={`btn btn-icon ${isPlaying ? 'btn-primary' : ''}`}
              disabled={!urlA && !urlB}
              onClick={toggleSyncPlay}
              aria-label={isPlaying ? '同時一時停止' : '同時再生'}
              title={isPlaying ? '同時一時停止' : '同時再生'}
            >
              {isPlaying ? (
                <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                  <rect x="6" y="5" width="4" height="14" rx="1" />
                  <rect x="14" y="5" width="4" height="14" rx="1" />
                </svg>
              ) : (
                <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                  <path d="M7 5.2v13.6L18.5 12 7 5.2z" />
                </svg>
              )}
            </button>
            <button
              type="button"
              className="btn btn-icon"
              disabled={!urlA && !urlB}
              onClick={() => stepBoth(FRAME_STEP_SEC)}
              aria-label="1コマ進む"
              title="1コマ進む"
            >
              <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                <path d="M5.5 5.6v12.8l9-6.4-9-6.4z" />
                <rect x="16.5" y="5" width="2.5" height="14" rx="1" />
              </svg>
            </button>
          </div>

          <div className="playback-speed-group" aria-label="再生速度">
            {[0.25, 0.5, 1.0].map((rate) => (
              <button
                key={rate}
                type="button"
                className={`btn btn-chip ${playbackRate === rate ? 'active' : ''}`}
                onClick={() => setPlaybackRate(rate)}
              >
                {rate}x
              </button>
            ))}
          </div>
        </div>

        <div className="row">
          <span className="muted">描画ツール:</span>
          {(
            [
              ['none', '操作'],
              ['pen', '自由線'],
              ['line', '直線'],
              ['angle', '角度(3点)'],
            ] as const
          ).map(([tool, label]) => (
            <button
              key={tool}
              type="button"
              className={`btn btn-chip ${drawTool === tool ? 'active' : ''}`}
              onClick={() => setDrawTool(tool)}
            >
              {label}
            </button>
          ))}
          {['#38bdf8', '#34d399', '#fbbf24', '#fb7185'].map((c) => (
            <button
              key={c}
              type="button"
              aria-label={`描画色 ${c}`}
              onClick={() => setDrawColor(c)}
              style={{
                width: 24,
                height: 24,
                borderRadius: '999px',
                background: c,
                border: drawColor === c ? '2px solid #fff' : '1px solid rgba(255,255,255,0.25)',
                cursor: 'pointer',
              }}
            />
          ))}
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => {
              setShapesA([]);
              setShapesB([]);
            }}
          >
            描画全消去
          </button>
        </div>
      </div>

      <div className="compare-grid">
        <ComparePane
          label="動画 A"
          isActive={isActive}
          videoRef={videoARef}
          videoUrl={urlA}
          syncOffset={syncOffsetA}
          playbackRate={playbackRate}
          drawTool={drawTool}
          drawColor={drawColor}
          shapes={shapesA}
          onShapesChange={setShapesA}
          onPickFile={(f) => handleFilePick('A', f)}
          onSetSyncHere={() => {
            if (videoARef.current) setSyncOffsetA(videoARef.current.currentTime);
          }}
          onVideoEnded={handleAnyVideoEnded}
        />
        <ComparePane
          label="動画 B（比較対象）"
          isActive={isActive}
          videoRef={videoBRef}
          videoUrl={urlB}
          syncOffset={syncOffsetB}
          playbackRate={playbackRate}
          drawTool={drawTool}
          drawColor={drawColor}
          shapes={shapesB}
          onShapesChange={setShapesB}
          onPickFile={(f) => handleFilePick('B', f)}
          onSetSyncHere={() => {
            if (videoBRef.current) setSyncOffsetB(videoBRef.current.currentTime);
          }}
          onVideoEnded={handleAnyVideoEnded}
        />
      </div>
    </>
  );
};

/** 動画の実尺内にシーク時刻を収める。 */
function clampVideoTime(video: HTMLVideoElement, targetSec: number): number {
  const maxSec = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : targetSec;
  return Math.max(0, Math.min(maxSec, targetSec));
}

interface ComparePaneProps {
  label: string;
  isActive: boolean;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  videoUrl: string | null;
  syncOffset: number;
  playbackRate: number;
  drawTool: DrawTool;
  drawColor: string;
  shapes: StrokeShape[];
  onShapesChange: React.Dispatch<React.SetStateAction<StrokeShape[]>>;
  onPickFile: (file: File) => void;
  onSetSyncHere: () => void;
  onVideoEnded: () => void;
}

/** 1本分の動画＋実アスペクト比一致マークアップ Canvas ペイン。 */
const ComparePane: React.FC<ComparePaneProps> = ({
  label,
  isActive,
  videoRef,
  videoUrl,
  syncOffset,
  playbackRate,
  drawTool,
  drawColor,
  shapes,
  onShapesChange,
  onPickFile,
  onSetSyncHere,
  onVideoEnded,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [draftShape, setDraftShape] = useState<StrokeShape | null>(null);
  const [angleBuffer, setAngleBuffer] = useState<Array<{ x: number; y: number }>>([]);
  const [timeSec, setTimeSec] = useState(0);
  const [videoAspect, setVideoAspect] = useState<{ width: number; height: number } | null>(null);
  const [canvasTick, setCanvasTick] = useState(0);

  // 動画差し替え時にアスペクト比・現在時刻・途中入力を初期化する
  useEffect(() => {
    setVideoAspect(null);
    setTimeSec(0);
    setDraftShape(null);
    setAngleBuffer([]);
  }, [videoUrl]);

  // ウィンドウリサイズやタブ再表示時に Canvas 実サイズを再計測して線ズレを防ぐ
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => {
      setCanvasTick((n) => n + 1);
    });
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [videoUrl]);

  // 図形一覧・ドラッグ中図形を Canvas へ再描画する
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const w = Math.max(1, Math.round(rect.width));
    const h = Math.max(1, Math.round(rect.height));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    ctx.clearRect(0, 0, w, h);

    const allShapes = draftShape ? [...shapes, draftShape] : shapes;
    for (const shape of allShapes) {
      drawShape(ctx, shape, w, h);
    }

    // 3点角度計測の入力途中ポイントを表示
    if (angleBuffer.length > 0) {
      ctx.save();
      ctx.strokeStyle = drawColor;
      ctx.fillStyle = drawColor;
      ctx.lineWidth = 2.5;
      if (angleBuffer.length === 2) {
        ctx.beginPath();
        ctx.moveTo(angleBuffer[0].x * w, angleBuffer[0].y * h);
        ctx.lineTo(angleBuffer[1].x * w, angleBuffer[1].y * h);
        ctx.stroke();
      }
      for (const p of angleBuffer) {
        ctx.beginPath();
        ctx.arc(p.x * w, p.y * h, 5, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }
  }, [shapes, draftShape, angleBuffer, drawColor, videoAspect, isActive, canvasTick]);

  const toNormalizedPoint = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width))),
      y: Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(1, rect.height))),
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (drawTool === 'none') return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const pt = toNormalizedPoint(e);

    if (drawTool === 'angle') {
      const next = [...angleBuffer, pt];
      if (next.length >= 3) {
        onShapesChange((prev) => [
          ...prev,
          { tool: 'angle', color: drawColor, points: next.slice(0, 3) },
        ]);
        setAngleBuffer([]);
      } else {
        setAngleBuffer(next);
      }
      return;
    }

    setDraftShape({ tool: drawTool, color: drawColor, points: [pt] });
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!draftShape) return;
    const pt = toNormalizedPoint(e);
    if (draftShape.tool === 'pen') {
      setDraftShape({ ...draftShape, points: [...draftShape.points, pt] });
    } else if (draftShape.tool === 'line') {
      setDraftShape({ ...draftShape, points: [draftShape.points[0], pt] });
    }
  };

  const handlePointerUp = () => {
    if (!draftShape) return;
    if (draftShape.points.length >= 2) {
      onShapesChange((prev) => [...prev, draftShape]);
    }
    setDraftShape(null);
  };

  /** 動画フレーム＋マークアップ線を合成した PNG を保存する。 */
  const handleSaveSnapshot = () => {
    const video = videoRef.current;
    if (!video || video.videoWidth === 0) return;
    const out = document.createElement('canvas');
    out.width = video.videoWidth;
    out.height = video.videoHeight;
    const ctx = out.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, out.width, out.height);
    for (const s of shapes) {
      drawShape(ctx, s, out.width, out.height);
    }
    const link = document.createElement('a');
    link.href = out.toDataURL('image/png');
    link.download = `edgetrace-markup-${timeSec.toFixed(1)}s.png`;
    link.click();
  };

  const handleLoadedMetadata = () => {
    const v = videoRef.current;
    if (!v) return;
    if (v.videoWidth > 0 && v.videoHeight > 0) {
      setVideoAspect({ width: v.videoWidth, height: v.videoHeight });
    }
    v.playbackRate = playbackRate;
  };

  return (
    <div className="card">
      <div className="card-title">
        <span>{label}</span>
        <div className="row">
          <label className="btn btn-sm" style={{ cursor: 'pointer' }}>
            動画選択
            <input
              type="file"
              accept="video/*"
              style={{ display: 'none' }}
              onChange={(e) => {
                const file = e.target.files?.[0];
                e.target.value = '';
                if (file) onPickFile(file);
              }}
            />
          </label>
          {videoUrl && (
            <button type="button" className="btn btn-sm" onClick={handleSaveSnapshot}>
              画像保存
            </button>
          )}
        </div>
      </div>

      {!videoUrl ? (
        <label className="upload-zone" style={{ padding: '18px 12px' }}>
          <span>比較する動画を選択</span>
          <input
            type="file"
            accept="video/*"
            onChange={(e) => {
              const file = e.target.files?.[0];
              e.target.value = '';
              if (file) onPickFile(file);
            }}
          />
        </label>
      ) : (
        <>
          <div className="video-stage">
            <div
              className="video-viewport"
              style={
                videoAspect
                  ? {
                      width: `min(100%, calc(62dvh * ${(videoAspect.width / videoAspect.height).toFixed(5)}))`,
                      aspectRatio: `${videoAspect.width} / ${videoAspect.height}`,
                    }
                  : undefined
              }
            >
              <div className="video-track-layer">
                <video
                  key={videoUrl}
                  ref={videoRef}
                  src={videoUrl}
                  playsInline
                  muted
                  preload="metadata"
                  controls={drawTool === 'none'}
                  onLoadedMetadata={handleLoadedMetadata}
                  onTimeUpdate={(e) => setTimeSec(e.currentTarget.currentTime)}
                  onSeeked={(e) => setTimeSec(e.currentTarget.currentTime)}
                  onEnded={onVideoEnded}
                />
                <canvas
                  ref={canvasRef}
                  className={drawTool !== 'none' ? 'interactive' : ''}
                  onPointerDown={handlePointerDown}
                  onPointerMove={handlePointerMove}
                  onPointerUp={handlePointerUp}
                />
              </div>
            </div>
          </div>
          <div className="row-between" style={{ marginTop: 8 }}>
            <span className="muted">
              現在 {timeSec.toFixed(2)}s / 同期点 {syncOffset.toFixed(2)}s
            </span>
            <div className="row">
              <button type="button" className="btn btn-sm" onClick={onSetSyncHere}>
                ここを同期点に
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={shapes.length === 0}
                onClick={() => onShapesChange((prev) => prev.slice(0, -1))}
              >
                戻す
              </button>
            </div>
          </div>
        </>
      )}
    </div>
  );
};

/** 1つのマークアップ図形（自由線・直線・3点角度）を Canvas へ描画する。 */
function drawShape(ctx: CanvasRenderingContext2D, shape: StrokeShape, w: number, h: number): void {
  if (shape.points.length < 2) return;
  ctx.save();
  ctx.strokeStyle = shape.color;
  ctx.fillStyle = shape.color;
  ctx.lineWidth = Math.max(2.5, w / 220);
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  if (shape.tool === 'pen') {
    ctx.beginPath();
    ctx.moveTo(shape.points[0].x * w, shape.points[0].y * h);
    for (let i = 1; i < shape.points.length; i += 1) {
      ctx.lineTo(shape.points[i].x * w, shape.points[i].y * h);
    }
    ctx.stroke();
  } else if (shape.tool === 'line') {
    const [a, b] = shape.points;
    ctx.beginPath();
    ctx.moveTo(a.x * w, a.y * h);
    ctx.lineTo(b.x * w, b.y * h);
    ctx.stroke();
  } else if (shape.tool === 'angle' && shape.points.length >= 3) {
    const [a, b, c] = shape.points;
    ctx.beginPath();
    ctx.moveTo(a.x * w, a.y * h);
    ctx.lineTo(b.x * w, b.y * h);
    ctx.lineTo(c.x * w, c.y * h);
    ctx.stroke();

    const deg = computeJointAngleDeg(
      { x: a.x * w, y: a.y * h },
      { x: b.x * w, y: b.y * h },
      { x: c.x * w, y: c.y * h },
    );
    ctx.font = `700 ${Math.max(13, Math.round(w / 32))}px sans-serif`;
    ctx.fillStyle = '#0b1220';
    const text = `${deg.toFixed(1)}°`;
    const tx = b.x * w + 8;
    const ty = b.y * h - 8;
    const tw = ctx.measureText(text).width + 10;
    ctx.fillRect(tx - 4, ty - 16, tw, 22);
    ctx.fillStyle = shape.color;
    ctx.fillText(text, tx, ty);
  }
  ctx.restore();
}
