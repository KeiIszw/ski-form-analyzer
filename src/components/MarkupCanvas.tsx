/**
 * 表示の上に重ねて、自由線・直線・3点角度を描くマークアップ用 Canvas。
 *
 * 座標は表示枠に対する 0〜1 の正規化座標で保持するため、枠の大きさが変わっても線がずれない。
 * 描画ツールが 'none' の間はポインタ操作を下（3D の視点操作など）へ通す。
 */

import React, { useEffect, useState } from 'react';
import { drawAngleDraft, drawMarkupShape, type DrawTool, type StrokeShape } from '../lib/markup';

export const MarkupCanvas: React.FC<{
  drawTool: DrawTool;
  drawColor: string;
  shapes: StrokeShape[];
  onShapesChange: React.Dispatch<React.SetStateAction<StrokeShape[]>>;
  className: string;
}> = ({ drawTool, drawColor, shapes, onShapesChange, className }) => {
  const canvasRef = React.useRef<HTMLCanvasElement | null>(null);
  const [draftShape, setDraftShape] = useState<StrokeShape | null>(null);
  const [angleBuffer, setAngleBuffer] = useState<Array<{ x: number; y: number }>>([]);
  const [sizeTick, setSizeTick] = useState(0);

  // 操作モードへ戻したら書きかけの図形を捨てる
  useEffect(() => {
    if (drawTool === 'none') {
      setDraftShape(null);
      setAngleBuffer([]);
    }
  }, [drawTool]);

  // 枠の大きさが変わったら（全画面・リサイズ）描き直す
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => setSizeTick((n) => n + 1));
    observer.observe(canvas);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const w = Math.max(1, Math.round(rect.width));
    const h = Math.max(1, Math.round(rect.height));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    ctx.clearRect(0, 0, w, h);
    for (const s of draftShape ? [...shapes, draftShape] : shapes) drawMarkupShape(ctx, s, w, h);
    drawAngleDraft(ctx, angleBuffer, drawColor, w, h);
  }, [shapes, draftShape, angleBuffer, drawColor, sizeTick]);

  const toPoint = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width))),
      y: Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(1, rect.height))),
    };
  };

  return (
    <canvas
      ref={canvasRef}
      className={`${className} ${drawTool !== 'none' ? 'interactive' : ''}`}
      onPointerDown={(e) => {
        if (drawTool === 'none') return;
        e.currentTarget.setPointerCapture(e.pointerId);
        const pt = toPoint(e);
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
      }}
      onPointerMove={(e) => {
        if (!draftShape) return;
        const pt = toPoint(e);
        if (draftShape.tool === 'pen') setDraftShape({ ...draftShape, points: [...draftShape.points, pt] });
        else if (draftShape.tool === 'line') setDraftShape({ ...draftShape, points: [draftShape.points[0], pt] });
      }}
      onPointerUp={() => {
        if (!draftShape) return;
        if (draftShape.points.length >= 2) onShapesChange((prev) => [...prev, draftShape]);
        setDraftShape(null);
      }}
    />
  );
};
