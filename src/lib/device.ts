/**
 * スマホ・タブレット端末向けの環境判定およびメモリ／速度最適化パラメータ提供モジュール。
 *
 * iPhone Safari / Android Chrome は 1 タブあたりの Canvas・WASM メモリ上限や CPU 性能が
 * PC より厳しいため、端末種別に応じた安全な初期 FPS・既定トリミング長・最大解像度を提供する。
 */

/**
 * iPad かを判定する。iPadOS 13 以降の Safari・Chrome は既定で Mac と同じ UA（Macintosh）を名乗るため、
 * UA だけでは PC と区別できない。Mac にはタッチ点がないことを使い、Macintosh かつ maxTouchPoints > 1 を iPad とみなす。
 */
export function isIPadDevice(): boolean {
  if (typeof navigator === 'undefined') return false;
  const ua = navigator.userAgent || '';
  if (/iPad/i.test(ua)) return true;
  return /Macintosh/i.test(ua) && (navigator.maxTouchPoints ?? 0) > 1;
}

/**
 * 実行中のブラウザがスマートフォン・タブレット相当（狭幅画面またはタッチ主体・モバイル UA・iPad）かを判定する。
 * iPad は画面が広くても RAM・CPU は iPhone と同程度かそれ以下（第7世代は 3GB）なので、同じ軽量設定で扱う。
 */
export function isMobileDevice(): boolean {
  if (typeof window === 'undefined') return false;
  const ua = typeof navigator !== 'undefined' ? navigator.userAgent : '';
  const mobileUa = /iPhone|iPod|Android.*Mobile|Windows Phone/i.test(ua) || isIPadDevice();
  const coarsePointer =
    typeof window.matchMedia === 'function' && window.matchMedia('(pointer: coarse)').matches;
  const narrowScreen = window.innerWidth <= 768;
  return mobileUa || (coarsePointer && narrowScreen);
}

/** 端末種別に応じた解析・表示の推奨上限値。 */
export interface DevicePerformanceProfile {
  isMobile: boolean;
  /** 初回読み込み時の推奨トリミング上限（秒）。 */
  recommendedMaxRangeSec: number;
  /** 既定の解析サンプリング FPS。 */
  defaultSampleFps: number;
  /** Worker 推論へ転送する ImageBitmap の最大長辺ピクセル（4K 動画のメモリ暴騰を防止）。 */
  maxInferenceLongEdge: number;
  /** 単一合成表示 Canvas の最大長辺ピクセル（iOS Safari の Canvas RAM 上限対策）。 */
  maxDisplayLongEdge: number;
  /** 骨格追尾トラッキング時に第1段人物検出（DEIMv2-N）を再検証するフレーム間隔。 */
  detectorRefreshInterval: number;
}

/** 現在の端末に適したパフォーマンス設定を返す。 */
export function getDevicePerformanceProfile(): DevicePerformanceProfile {
  const mobile = isMobileDevice();
  if (mobile) {
    return {
      isMobile: true,
      recommendedMaxRangeSec: 10,
      defaultSampleFps: 8,
      maxInferenceLongEdge: 960,
      maxDisplayLongEdge: 960,
      detectorRefreshInterval: 6,
    };
  }
  return {
    isMobile: false,
    recommendedMaxRangeSec: 20,
    defaultSampleFps: 12,
    maxInferenceLongEdge: 1280,
    maxDisplayLongEdge: 1280,
    detectorRefreshInterval: 5,
  };
}
