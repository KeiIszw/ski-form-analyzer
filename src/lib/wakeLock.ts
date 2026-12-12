/**
 * 解析中に画面が自動ロックされないようにする Screen Wake Lock のラッパー。
 *
 * iPhone は画面がロックされたりほかのアプリへ切り替えたりすると、ページの処理（Worker の推論を含む）を
 * 大きく遅くする。数分かかる解析の途中で自動ロックが働くと何倍も時間がかかるため、解析中だけ画面を点けたままにする。
 * Wake Lock API は HTTPS（安全なコンテキスト）でしか使えないため、使えない環境では何もしない。
 */

type WakeLockSentinelLike = { release: () => Promise<void> };
type NavigatorWithWakeLock = Navigator & {
  wakeLock?: { request: (type: 'screen') => Promise<WakeLockSentinelLike> };
};

/** 画面のスリープ防止が使えるか（HTTPS かつ対応ブラウザ）。 */
export function isWakeLockSupported(): boolean {
  return typeof navigator !== 'undefined' && Boolean((navigator as NavigatorWithWakeLock).wakeLock);
}

/**
 * 画面のスリープ防止を開始し、解除関数を返す。
 * ページが非表示になるとブラウザが自動で解除するため、再表示された時に取り直す。
 */
export async function holdScreenWakeLock(): Promise<() => void> {
  const wakeLock = (navigator as NavigatorWithWakeLock).wakeLock;
  if (!wakeLock) return () => undefined;
  let sentinel: WakeLockSentinelLike | null = null;
  let released = false;
  const request = async () => {
    try {
      sentinel = await wakeLock.request('screen');
      if (released) await sentinel.release();
    } catch {
      // 低電力モード等で拒否されても解析自体は続ける
      sentinel = null;
    }
  };
  const onVisibility = () => {
    if (document.visibilityState === 'visible' && !released) void request();
  };
  document.addEventListener('visibilitychange', onVisibility);
  await request();
  return () => {
    released = true;
    document.removeEventListener('visibilitychange', onVisibility);
    sentinel?.release().catch(() => undefined);
    sentinel = null;
  };
}
