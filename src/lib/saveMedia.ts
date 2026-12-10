/**
 * 静止画（PNG）・動画（MP4/WebM）の保存ヘルパー。
 *
 * iPhone（iOS Safari / iOS Chrome）では `<a download>` が常に「ファイル」アプリへ保存されるため、
 * モバイル端末で Web Share API（ファイル共有）が使える場合はネイティブ共有シートを開き、
 * 「画像を保存」「ビデオを保存」から写真アプリ（カメラロール）へ直接保存できるようにする。
 * PC や非対応ブラウザでは従来どおり即時ファイルダウンロードを行う。
 */

import { isMobileDevice } from './device';

/** Data URL（Base64）を同期的に Blob へ変換する（iOS Safari のユーザージェスチャ有効期限を切らさないため）。 */
function dataUrlToBlob(dataUrl: string, fallbackMime: string): Blob {
  const commaIdx = dataUrl.indexOf(',');
  const header = commaIdx >= 0 ? dataUrl.slice(0, commaIdx) : '';
  const base64 = commaIdx >= 0 ? dataUrl.slice(commaIdx + 1) : dataUrl;
  const mimeMatch = /data:([^;]+);/i.exec(header);
  const mime = mimeMatch?.[1] || fallbackMime;
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return new Blob([bytes], { type: mime });
}

/** 従来の `<a download>` によるローカルファイル保存を実行する。 */
function triggerBlobDownload(blob: Blob, fileName: string): void {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = fileName;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 5000);
}

/**
 * Blob を端末に最適な方法（スマホは共有シート→写真アプリ保存優先、PC は直接ダウンロード）で保存する。
 */
export async function saveBlobWithShare(
  blob: Blob,
  fileName: string,
  mimeType: string,
): Promise<void> {
  if (
    isMobileDevice() &&
    typeof navigator !== 'undefined' &&
    typeof navigator.share === 'function' &&
    typeof File !== 'undefined'
  ) {
    const file = new File([blob], fileName, { type: mimeType });
    const canShareFiles =
      typeof navigator.canShare !== 'function' || navigator.canShare({ files: [file] });
    if (canShareFiles) {
      try {
        await navigator.share({
          files: [file],
          title: fileName,
        });
        return;
      } catch (err) {
        // ユーザーが共有シートをキャンセルした場合はフォールバック保存しない
        if ((err as Error)?.name === 'AbortError') {
          return;
        }
      }
    }
  }

  triggerBlobDownload(blob, fileName);
}

/**
 * Canvas の内容を PNG として保存する。
 *
 * スマホでは同期的に File を生成してクリックハンドラ内で即座に `navigator.share` を呼び出し、
 * iOS Safari のジェスチャ制約で共有シートが拒否されるのを防ぐ。
 */
export async function saveCanvasPngWithShare(
  canvas: HTMLCanvasElement,
  fileName: string,
): Promise<void> {
  if (isMobileDevice() && typeof navigator !== 'undefined' && typeof navigator.share === 'function') {
    const blob = dataUrlToBlob(canvas.toDataURL('image/png'), 'image/png');
    await saveBlobWithShare(blob, fileName, 'image/png');
    return;
  }

  if (typeof canvas.toBlob === 'function') {
    await new Promise<void>((resolve) => {
      canvas.toBlob((blob) => {
        if (blob) {
          triggerBlobDownload(blob, fileName);
        }
        resolve();
      }, 'image/png');
    });
  } else {
    const blob = dataUrlToBlob(canvas.toDataURL('image/png'), 'image/png');
    triggerBlobDownload(blob, fileName);
  }
}
