/**
 * 「並列比較＆マークアップ（Compare）」タブコンポーネント。
 *
 * 2本のスキー動画（例: 自分の過去ランと今回、またはお手本と自分）を並べて
 * 同期ポイント合わせ・スロー再生・コマ送りを行うとともに、
 * 動画上の Canvas オーバーレイへ自由線・直線・3点角度計測を描画できる。
 */

import React, { useEffect, useRef, useState } from 'react';
import { computeJointAngleDeg } from '../lib/skiMetrics';

interface CompareTabProps {
  /** 解析タブで読み込み済みの動画 URL（動画Aの初期値として引き継ぐ）。 */
  primaryVideoUrl: string | null;
}

type DrawTool = 'none' | 'pen' | 'line' | 'angle';

interface StrokeShape {
  tool: 'pen' | 'line' | 'angle';
  color: string;
  points: Array<{ x: number; y: number }>;
}

export const CompareTab: React.FC<CompareTabProps> = ({ primaryVideoUrl }) => {
  const videoARef = useRef<HTMLVideoElement | null>(null);
  const videoBRef = useRef<HTMLVideoElement | null>(null);

  const [urlA, setUrlA] = useState<string | null>(primaryVideoUrl);
  const [urlB, setUrlB] = useState<string | null>(null);
  const [syncOffsetA, setSyncOffsetA] = useState(0);
  const [syncOffsetB, setSyncOffsetB] = useState(0);
  const [playbackRate, setPlaybackRate] = useState(0.5);
  const [isPlaying, setIsPlaying] = useState(false);

  const [drawTool, setDrawTool] = useState<DrawTool>('none');
  const [drawColor, setDrawColor] = useState('#38bdf8');
  const [shapesA, setShapesA] = useState<StrokeShape[]>([]);
  const [shapesB, setShapesB] = useState<StrokeShape[]>([]);

  // 動画Aがまだ未設定なら、解析タブの動画を引き継ぐ
  useEffect(() => {
    if (primaryVideoUrl && !urlA) {
      setUrlA(primaryVideoUrl);
    }
  }, [primaryVideoUrl, urlA]);

  useEffect(() => {
    if (videoARef.current) videoARef.current.playbackRate = playbackRate;
    if (videoBRef.current) videoBRef.current.playbackRate = playbackRate;
  }, [playbackRate]);

  const handleFilePick = (side: 'A' | 'B', file: File) => {
    const nextUrl = URL.createObjectURL(file);
    if (side === 'A') {
      setUrlA(nextUrl);
      setSyncOffsetA(0);
      setShapesA([]);
    } else {
      setUrlB(nextUrl);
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
    if (a) a.currentTime = syncOffsetA;
    if (b) b.currentTime = syncOffsetB;
  };

  const stepBoth = (deltaSec: number) => {
    const a = videoARef.current;
    const b = videoBRef.current;
    a?.pause();
    b?.pause();
    setIsPlaying(false);
    if (a) a.currentTime = Math.max(0, a.currentTime + deltaSec);
    if (b) b.currentTime = Math.max(0, b.currentTime + deltaSec);
  };

  return (
    <>
      <div className="card">
        <div className="card-title">
          <span>2動画の並列同期比較 & マークアップ</span>
        </div>

        <div className="row" style={{ marginBottom: 10 }}>
          <button
            type="button"
            className="btn btn-primary btn-sm"
            disabled={!urlA && !urlB}
            onClick={toggleSyncPlay}
          >
            {isPlaying ? '同時一時停止' : '同時再生'}
          </button>
          <button type="button" className="btn btn-sm" onClick={jumpToSyncStart}>
            同期点へ戻す
          </button>
          <button type="button" className="btn btn-sm" onClick={() => stepBoth(-1 / 15)}>
            -1コマ
          </button>
          <button type="button" className="btn btn-sm" onClick={() => stepBoth(1 / 15)}>
            +1コマ
          </button>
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
          videoRef={videoARef}
          videoUrl={urlA}
          syncOffset={syncOffsetA}
          drawTool={drawTool}
          drawColor={drawColor}
          shapes={shapesA}
          onShapesChange={setShapesA}
          onPickFile={(f) => handleFilePick('A', f)}
          onSetSyncHere={() => {
            if (videoARef.current) setSyncOffsetA(videoARef.current.currentTime);
          }}
        />
        <ComparePane
          label="動画 B（比較対象）"
          videoRef={videoBRef}
          videoUrl={urlB}
          syncOffset={syncOffsetB}
          drawTool={drawTool}
          drawColor={drawColor}
          shapes={shapesB}
          onShapesChange={setShapesB}
          onPickFile={(f) => handleFilePick('B', f)}
          onSetSyncHere={() => {
            if (videoBRef.current) setSyncOffsetB(videoBRef.current.currentTime);
          }}
        />
      </div>
    </>
  );
};

interface ComparePaneProps {
  label: string;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  videoUrl: string | null;
  syncOffset: number;
  drawTool: DrawTool;
  drawColor: string;
  shapes: StrokeShape[];
  onShapesChange: React.Dispatch<React.SetStateAction<StrokeShape[]>>;
  onPickFile: (file: File) => void;
  onSetSyncHere: () => void;
}

/** 1本分の動画＋マークアップ Canvas ペイン。 */
const ComparePane: React.FC<ComparePaneProps> = ({
  label,
  videoRef,
  videoUrl,
  syncOffset,
  drawTool,
  drawColor,
  shapes,
  onShapesChange,
  onPickFile,
  onSetSyncHere,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [draftShape, setDraftShape] = useState<StrokeShape | null>(null);
  const [angleBuffer, setAngleBuffer] = useState<Array<{ x: number; y: number }>>([]);
  const [timeSec, setTimeSec] = useState(0);

  // 図形一覧・ドラッグ中図形を Canvas へ再描画する
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const rect = canvas.getBoundingClientRect();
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
  }, [shapes, draftShape, angleBuffer, drawColor]);

  const toNormalizedPoint = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)),
      y: Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height)),
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (drawTool === 'none') return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const pt = toNormalizedPoint(e);

    if (drawTool === 'angle') {
      const next = [...angleBuffer, pt];
      if (next.length >= 3) {
        onShapesChange((prev) => [...prev, { tool: 'angle', color: drawColor, points: next.slice(0, 3) }]);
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
              if (file) onPickFile(file);
            }}
          />
        </label>
      ) : (
        <>
          <div className="video-stage">
            <video
              ref={videoRef}
              src={videoUrl}
              playsInline
              muted
              controls={drawTool === 'none'}
              onTimeUpdate={(e) => setTimeSec(e.currentTarget.currentTime)}
            />
            <canvas
              ref={canvasRef}
              className={drawTool !== 'none' ? 'interactive' : ''}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
            />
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
