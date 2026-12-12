/**
 * 指定した要素を全画面表示にする React フック。
 *
 * Fullscreen API（webkit 接頭辞を含む）を使い、要素の全画面化に対応しない iPhone Safari では
 * 画面いっぱいに固定表示する「疑似全画面」へ切り替える。解析タブと同じ挙動にそろえるために使う。
 */

import { useEffect, useState } from 'react';

type FullscreenDoc = Document & {
  webkitFullscreenElement?: Element | null;
  webkitExitFullscreen?: () => Promise<void> | void;
};
type FullscreenEl = HTMLElement & { webkitRequestFullscreen?: () => Promise<void> | void };

export function useFullscreen(shellRef: React.RefObject<HTMLElement | null>): {
  isFullscreen: boolean;
  isPseudoFullscreen: boolean;
  isAnyFullscreen: boolean;
  toggle: () => Promise<void>;
} {
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [isPseudoFullscreen, setIsPseudoFullscreen] = useState(false);

  // ブラウザの全画面状態（Esc での終了を含む）を state に反映する
  useEffect(() => {
    const onChange = () => {
      const doc = document as FullscreenDoc;
      const el = doc.fullscreenElement ?? doc.webkitFullscreenElement;
      setIsFullscreen(Boolean(el && el === shellRef.current));
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setIsPseudoFullscreen(false);
    };
    document.addEventListener('fullscreenchange', onChange);
    document.addEventListener('webkitfullscreenchange', onChange as EventListener);
    window.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('fullscreenchange', onChange);
      document.removeEventListener('webkitfullscreenchange', onChange as EventListener);
      window.removeEventListener('keydown', onKey);
    };
  }, [shellRef]);

  const toggle = async () => {
    const shell = shellRef.current as FullscreenEl | null;
    if (!shell) return;
    if (isPseudoFullscreen) {
      setIsPseudoFullscreen(false);
      return;
    }
    const doc = document as FullscreenDoc;
    if (doc.fullscreenElement || doc.webkitFullscreenElement) {
      try {
        if (doc.exitFullscreen) await doc.exitFullscreen();
        else await doc.webkitExitFullscreen?.();
      } catch {
        setIsFullscreen(false);
      }
      return;
    }
    try {
      if (shell.requestFullscreen) await shell.requestFullscreen();
      else if (shell.webkitRequestFullscreen) await shell.webkitRequestFullscreen();
      else setIsPseudoFullscreen(true);
    } catch {
      setIsPseudoFullscreen(true);
    }
  };

  return { isFullscreen, isPseudoFullscreen, isAnyFullscreen: isFullscreen || isPseudoFullscreen, toggle };
}
