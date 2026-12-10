/**
 * `modelLoader.ts` の URL 解決および Cache Storage キャッシュ動作のユニットテスト。
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { MODEL_CACHE_NAME, fetchModelBytesWithCache, resolveModelUrl } from './modelLoader';

describe('resolveModelUrl', () => {
  it('VITE_MODEL_BASE_URL 指定時は外部ベース URL（末尾スラッシュ有無を正規化）から解決する', () => {
    expect(
      resolveModelUrl('deimv2-n-coco-640.onnx', {
        modelBaseUrl: 'https://pub-example.r2.dev',
      }),
    ).toBe('https://pub-example.r2.dev/deimv2-n-coco-640.onnx');

    expect(
      resolveModelUrl('rtmpose-m-halpe26-256x192.onnx', {
        modelBaseUrl: 'https://pub-example.r2.dev/models///',
      }),
    ).toBe('https://pub-example.r2.dev/models/rtmpose-m-halpe26-256x192.onnx');
  });

  it('VITE_MODEL_BASE_URL 未指定時はローカル models/ 配下へフォールバックする', () => {
    expect(
      resolveModelUrl('deimv2-n-coco-640.onnx', {
        modelBaseUrl: '',
        baseUrl: '/',
        originHref: 'https://edgetrace.pages.dev/',
      }),
    ).toBe('https://edgetrace.pages.dev/models/deimv2-n-coco-640.onnx');

    expect(
      resolveModelUrl('/vitpose-base-u8-256x192.onnx', {
        modelBaseUrl: '   ',
        baseUrl: '/app',
        originHref: 'http://127.0.0.1:4173/app/',
      }),
    ).toBe('http://127.0.0.1:4173/app/models/vitpose-base-u8-256x192.onnx');
  });
});

describe('fetchModelBytesWithCache', () => {
  const originalCaches = globalThis.caches;
  const originalFetch = globalThis.fetch;

  afterEach(() => {
    vi.restoreAllMocks();
    Object.defineProperty(globalThis, 'caches', {
      value: originalCaches,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'fetch', {
      value: originalFetch,
      configurable: true,
      writable: true,
    });
  });

  it('キャッシュヒット時は fetch を呼ばずにキャッシュからバイト列を返す', async () => {
    const cachedBytes = new Uint8Array([1, 2, 3, 4]);
    const matchMock = vi.fn().mockResolvedValue(new Response(cachedBytes, { status: 200 }));
    const putMock = vi.fn();
    const openMock = vi.fn().mockResolvedValue({ match: matchMock, put: putMock });
    const fetchMock = vi.fn();

    Object.defineProperty(globalThis, 'caches', {
      value: { open: openMock },
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'fetch', {
      value: fetchMock,
      configurable: true,
      writable: true,
    });

    const bytes = await fetchModelBytesWithCache('https://pub-example.r2.dev/model.onnx');
    expect(Array.from(bytes)).toEqual([1, 2, 3, 4]);
    expect(openMock).toHaveBeenCalledWith(MODEL_CACHE_NAME);
    expect(fetchMock).not.toHaveBeenCalled();
    expect(putMock).not.toHaveBeenCalled();
  });

  it('キャッシュミス時は fetch して正常レスポンスをキャッシュへ保存する', async () => {
    const remoteBytes = new Uint8Array([9, 8, 7]);
    const matchMock = vi.fn().mockResolvedValue(undefined);
    const putMock = vi.fn().mockResolvedValue(undefined);
    const openMock = vi.fn().mockResolvedValue({ match: matchMock, put: putMock });
    const fetchMock = vi.fn().mockResolvedValue(new Response(remoteBytes, { status: 200 }));

    Object.defineProperty(globalThis, 'caches', {
      value: { open: openMock },
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'fetch', {
      value: fetchMock,
      configurable: true,
      writable: true,
    });

    const bytes = await fetchModelBytesWithCache('https://pub-example.r2.dev/model.onnx');
    expect(Array.from(bytes)).toEqual([9, 8, 7]);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(putMock).toHaveBeenCalledTimes(1);
  });

  it('Cache Storage が例外を投げても fetch へ安全にフォールバックし、HTTP エラーはキャッシュせず例外化する', async () => {
    const openMock = vi.fn().mockRejectedValue(new Error('SecurityError'));
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response(new Uint8Array([5, 6]), { status: 200 }))
      .mockResolvedValueOnce(new Response('Not Found', { status: 404 }));

    Object.defineProperty(globalThis, 'caches', {
      value: { open: openMock },
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'fetch', {
      value: fetchMock,
      configurable: true,
      writable: true,
    });

    const bytes = await fetchModelBytesWithCache('https://pub-example.r2.dev/ok.onnx');
    expect(Array.from(bytes)).toEqual([5, 6]);

    await expect(
      fetchModelBytesWithCache('https://pub-example.r2.dev/missing.onnx'),
    ).rejects.toThrow('(404)');
  });
});
