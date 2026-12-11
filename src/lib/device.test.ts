/**
 * device.ts の iPad 判定テスト。
 * iPadOS の Safari・Chrome は Mac と同じ UA を名乗るため、タッチ点の数で見分けられることを確かめる。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { isIPadDevice } from './device';

const IPAD_DESKTOP_UA =
  'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15';

function stubNavigator(userAgent: string, maxTouchPoints: number) {
  vi.stubGlobal('navigator', { userAgent, maxTouchPoints });
}

describe('isIPadDevice', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('Mac と同じ UA でもタッチ点が複数あれば iPad とみなす', () => {
    stubNavigator(IPAD_DESKTOP_UA, 5);
    expect(isIPadDevice()).toBe(true);
  });

  it('タッチ点のない Mac は iPad とみなさない', () => {
    stubNavigator(IPAD_DESKTOP_UA, 0);
    expect(isIPadDevice()).toBe(false);
  });

  it('UA に iPad を含む旧 iPadOS は iPad とみなす', () => {
    stubNavigator('Mozilla/5.0 (iPad; CPU OS 12_5 like Mac OS X) AppleWebKit/605.1.15', 5);
    expect(isIPadDevice()).toBe(true);
  });

  it('iPhone は iPad とみなさない', () => {
    stubNavigator('Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15', 5);
    expect(isIPadDevice()).toBe(false);
  });
});
