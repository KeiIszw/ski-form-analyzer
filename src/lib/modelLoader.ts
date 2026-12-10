/**
 * ONNX モデルファイルの URL 解決とブラウザ永続キャッシュ（Cache Storage API）読み込みを担うユーティリティ。
 *
 * Cloudflare Pages（単一ファイル 25 MiB 上限）と Cloudflare R2 の分離配信構成に対応するため、
 * 環境変数 `VITE_MODEL_BASE_URL` が設定されていれば外部 R2 バケットから、未設定時はローカルの
 * `public/models/` からモデルを読み込む。
 *
 * また、14〜83 MB の ONNX モデルを毎回ダウンロードするとモバイル回線・スキー場での再訪時に
 * 待ち時間と通信量が増えるため、Cache Storage API に永続キャッシュし 2回目以降は即時読み込む。
 */

/** ONNX モデルの永続キャッシュを格納する Cache Storage の名前。 */
export const MODEL_CACHE_NAME = 'edgetrace-models-v1';

/** `resolveModelUrl` へ渡すテスト・環境差し替え用オプション。 */
export interface ResolveModelUrlOptions {
  /** 外部モデル配信ベース URL（例: `https://pub-xxxx.r2.dev`）。未指定時は `VITE_MODEL_BASE_URL` を参照。 */
  modelBaseUrl?: string;
  /** アプリの配信ベースパス。未指定時は `import.meta.env.BASE_URL` を参照。 */
  baseUrl?: string;
  /** 相対パスを絶対 URL へ解決する際の基準オリジン URL。未指定時は `window.location.href` を参照。 */
  originHref?: string;
}

/**
 * モデルファイル名から読み込み先の絶対 URL を解決する。
 *
 * - `VITE_MODEL_BASE_URL` が設定されている場合は `${modelBaseUrl}/${fileName}` を返す（R2 バケットルートや任意サブパスに対応）。
 * - 未設定の場合はローカル配信用の `${BASE_URL}models/${fileName}` を現在オリジン基準で絶対 URL 化する。
 */
export function resolveModelUrl(fileName: string, options: ResolveModelUrlOptions = {}): string {
  const cleanFileName = fileName.replace(/^\/+/, '');
  const rawModelBase =
    options.modelBaseUrl !== undefined
      ? options.modelBaseUrl
      : (import.meta.env?.VITE_MODEL_BASE_URL ?? '');
  const trimmedModelBase = rawModelBase.trim().replace(/\/+$/, '');

  if (trimmedModelBase.length > 0) {
    return `${trimmedModelBase}/${cleanFileName}`;
  }

  const rawBaseUrl =
    options.baseUrl !== undefined ? options.baseUrl : (import.meta.env?.BASE_URL ?? '/');
  const normalizedBase = rawBaseUrl.endsWith('/') ? rawBaseUrl : `${rawBaseUrl}/`;
  const joined = `${normalizedBase}models/${cleanFileName}`;

  const originHref =
    options.originHref !== undefined
      ? options.originHref
      : typeof window !== 'undefined' && window.location?.href
        ? window.location.href
        : undefined;

  if (originHref) {
    return new URL(joined, originHref).href;
  }
  return joined;
}

/**
 * 指定 URL の ONNX モデルを Cache Storage API 経由で取得する。
 *
 * プライベートブラウジングや非 HTTPS 環境（ローカル IP アクセス等）では `caches` が未定義または
 * 例外を投げる場合があるため、キャッシュ操作の失敗は握りつぶして通常の `fetch` にフォールバックする。
 */
export async function fetchModelBytesWithCache(
  modelUrl: string,
  cacheName: string = MODEL_CACHE_NAME,
): Promise<Uint8Array> {
  let cache: Cache | null = null;
  if (typeof caches !== 'undefined') {
    try {
      cache = await caches.open(cacheName);
      const cachedRes = await cache.match(modelUrl);
      if (cachedRes && cachedRes.ok) {
        return new Uint8Array(await cachedRes.arrayBuffer());
      }
    } catch {
      // Cache Storage 利用不可（プライベートモード等）の場合はネットワーク取得へフォールバックする
      cache = null;
    }
  }

  const res = await fetch(modelUrl);
  if (!res.ok) {
    throw new Error(`ONNX モデルの読み込みに失敗しました (${res.status}): ${modelUrl}`);
  }

  if (cache) {
    try {
      // 本文ストリームを読み切る前に複製して永続キャッシュへ保存する（容量上限エラーでも推論は継続）
      await cache.put(modelUrl, res.clone());
    } catch {
      // Safari のストレージ容量制限等で失敗しても今回分の推論自体は続行する
    }
  }

  return new Uint8Array(await res.arrayBuffer());
}
