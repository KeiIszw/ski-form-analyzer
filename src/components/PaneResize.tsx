/**
 * 比較タブのウィンドウ（動画・3D 姿勢）の大きさを、指やマウスのドラッグで変えるための部品。
 *
 * - `usePaneHeight` + `ResizeGrip`: ウィンドウ直下のつまみを上下にドラッグして表示の高さを変える。
 *   動画のネイティブ操作バー（右下の全画面ボタン等）を隠さないよう、ウィンドウの外側に置く。
 *   幅は動画の縦横比から決まる（列の幅が上限）。ダブルタップで既定の大きさへ戻す。
 * - `ColumnSplitter`: PC など2列表示の時に、左右の列の幅の割合を変える縦の仕切り。
 *
 * CSS の `resize` は iOS Safari のタッチで使えないため、Pointer Events で自前に実装している。
 */

import React, { useCallback, useRef, useState } from 'react';

/** ウィンドウの高さの下限（ピクセル）。操作ボタンが隠れない程度。 */
const MIN_PANE_HEIGHT_PX = 140;
/** ウィンドウの高さの上限（画面の高さに対する割合）。 */
const MAX_PANE_HEIGHT_RATIO = 0.92;
/**
 * 既定の高さ（CSS 式）。比較タブのウィンドウは大きく見たいという要望から画面高の 78%
 * （解析タブの動画は 62%）。縦長の動画で効き、横長の動画は列の幅が上限になる。
 */
export const DEFAULT_PANE_HEIGHT_CSS = '78dvh';

/** ウィンドウの高さ（未調整なら null）と、つまみに渡す操作関数を返す。 */
export function usePaneHeight(): {
  heightPx: number | null;
  /** 表示に使う高さの CSS 式。 */
  heightCss: string;
  startResize: (startHeightPx: number, startClientY: number) => (clientY: number) => void;
  reset: () => void;
} {
  const [heightPx, setHeightPx] = useState<number | null>(null);
  const startResize = useCallback((startHeightPx: number, startClientY: number) => {
    return (clientY: number) => {
      const max = window.innerHeight * MAX_PANE_HEIGHT_RATIO;
      setHeightPx(Math.round(Math.max(MIN_PANE_HEIGHT_PX, Math.min(max, startHeightPx + clientY - startClientY))));
    };
  }, []);
  const reset = useCallback(() => setHeightPx(null), []);
  return {
    heightPx,
    heightCss: heightPx !== null ? `${heightPx}px` : DEFAULT_PANE_HEIGHT_CSS,
    startResize,
    reset,
  };
}

/**
 * ウィンドウ直下に置くリサイズ用つまみ。
 * `targetRef` の現在の高さを起点に、ドラッグした縦方向の移動量だけ高さを変える。
 */
export const ResizeGrip: React.FC<{
  targetRef: React.RefObject<HTMLElement | null>;
  pane: ReturnType<typeof usePaneHeight>;
}> = ({ targetRef, pane }) => {
  const moveRef = useRef<((clientY: number) => void) | null>(null);
  return (
    <div
      className="pane-resize-grip"
      role="separator"
      aria-label="ドラッグで大きさを変更（ダブルタップで元に戻す）"
      title="ドラッグで大きさを変更（ダブルタップで元に戻す）"
      onPointerDown={(e) => {
        const el = targetRef.current;
        if (!el) return;
        e.preventDefault();
        e.stopPropagation();
        e.currentTarget.setPointerCapture(e.pointerId);
        moveRef.current = pane.startResize(el.getBoundingClientRect().height, e.clientY);
      }}
      onPointerMove={(e) => moveRef.current?.(e.clientY)}
      onPointerUp={(e) => {
        moveRef.current = null;
        if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
      }}
      onPointerCancel={() => {
        moveRef.current = null;
      }}
      onDoubleClick={pane.reset}
    >
      <span className="pane-resize-bar" aria-hidden="true" />
    </div>
  );
};

/** 左列の幅の割合（%）の範囲。片方が操作できないほど細くならないようにする。 */
const MIN_SPLIT_PCT = 25;
const MAX_SPLIT_PCT = 75;

/**
 * 2列表示の左右の幅の割合を変える縦の仕切り（PC 幅のみ表示、CSS で制御）。
 * `gridRef` の左端からのポインタ位置で左列の割合（%）を決める。ダブルクリックで半々へ戻す。
 */
export const ColumnSplitter: React.FC<{
  gridRef: React.RefObject<HTMLElement | null>;
  onChange: (leftPct: number) => void;
}> = ({ gridRef, onChange }) => {
  const draggingRef = useRef(false);
  const apply = (clientX: number) => {
    const grid = gridRef.current;
    if (!grid) return;
    const rect = grid.getBoundingClientRect();
    const pct = ((clientX - rect.left) / Math.max(1, rect.width)) * 100;
    onChange(Math.round(Math.max(MIN_SPLIT_PCT, Math.min(MAX_SPLIT_PCT, pct))));
  };
  return (
    <div
      className="compare-splitter"
      role="separator"
      aria-orientation="vertical"
      aria-label="ドラッグで左右の幅を変更（ダブルクリックで半々に戻す）"
      title="ドラッグで左右の幅を変更（ダブルクリックで半々に戻す）"
      onPointerDown={(e) => {
        e.preventDefault();
        draggingRef.current = true;
        e.currentTarget.setPointerCapture(e.pointerId);
      }}
      onPointerMove={(e) => {
        if (draggingRef.current) apply(e.clientX);
      }}
      onPointerUp={(e) => {
        draggingRef.current = false;
        if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
      }}
      onPointerCancel={() => {
        draggingRef.current = false;
      }}
      onDoubleClick={() => onChange(50)}
    />
  );
};
