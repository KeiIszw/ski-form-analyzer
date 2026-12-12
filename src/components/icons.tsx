/**
 * ボタン用の小さな SVG アイコン集。
 *
 * 解析・3D・比較の各タブでボタンの見た目をそろえるため、同じ操作には同じアイコンを使う。
 * 文字ラベルを置かない代わりに、呼び出し側のボタンへ aria-label と title を必ず付ける。
 */

import React from 'react';
import type { ViewPreset } from '../lib/pose3dScene';

type IconProps = { size?: number };

const Stroke: React.FC<React.PropsWithChildren<IconProps>> = ({ size, children }) => (
  <svg
    viewBox="0 0 24 24"
    width={size}
    height={size}
    fill="none"
    stroke="currentColor"
    strokeWidth="2.1"
    strokeLinecap="round"
    strokeLinejoin="round"
    aria-hidden="true"
  >
    {children}
  </svg>
);

const Fill: React.FC<React.PropsWithChildren<IconProps>> = ({ size, children }) => (
  <svg viewBox="0 0 24 24" width={size} height={size} fill="currentColor" aria-hidden="true">
    {children}
  </svg>
);

/** 最初（同期点）に戻る。 */
export const IconFirst: React.FC<IconProps> = (p) => (
  <Fill {...p}>
    <rect x="4.5" y="5" width="2.4" height="14" rx="1" />
    <path d="M13.5 5.8L7.2 12l6.3 6.2V5.8z" />
    <path d="M19.8 5.8L13.5 12l6.3 6.2V5.8z" />
  </Fill>
);

/** 1コマ戻る。 */
export const IconPrevFrame: React.FC<IconProps> = (p) => (
  <Fill {...p}>
    <rect x="5" y="5" width="2.5" height="14" rx="1" />
    <path d="M18.5 5.6L9.5 12l9 6.4V5.6z" />
  </Fill>
);

/** 1コマ進む。 */
export const IconNextFrame: React.FC<IconProps> = (p) => (
  <Fill {...p}>
    <path d="M5.5 5.6v12.8l9-6.4-9-6.4z" />
    <rect x="16.5" y="5" width="2.5" height="14" rx="1" />
  </Fill>
);

export const IconPlay: React.FC<IconProps> = (p) => (
  <Fill {...p}>
    <path d="M7 5.2v13.6L18.5 12 7 5.2z" />
  </Fill>
);

export const IconPause: React.FC<IconProps> = (p) => (
  <Fill {...p}>
    <rect x="6" y="5" width="4" height="14" rx="1" />
    <rect x="14" y="5" width="4" height="14" rx="1" />
  </Fill>
);

/** 画像保存（カメラ）。 */
export const IconCamera: React.FC<IconProps> = (p) => (
  <Stroke {...p}>
    <path d="M4 7h3l2-2h6l2 2h3a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2z" />
    <circle cx="12" cy="13" r="3.5" />
  </Stroke>
);

/** 動画の保存（ダウンロード）。 */
export const IconDownload: React.FC<IconProps> = (p) => (
  <Stroke {...p}>
    <path d="M12 4v11" />
    <path d="M7.5 11.5L12 16l4.5-4.5" />
    <path d="M5 20h14" />
  </Stroke>
);

export const IconFullscreen: React.FC<IconProps> = (p) => (
  <Stroke {...p}>
    <path d="M8 3H5a2 2 0 0 0-2 2v3" />
    <path d="M16 3h3a2 2 0 0 1 2 2v3" />
    <path d="M3 16v3a2 2 0 0 0 2 2h3" />
    <path d="M21 16v3a2 2 0 0 1-2 2h-3" />
  </Stroke>
);

export const IconExitFullscreen: React.FC<IconProps> = (p) => (
  <Stroke {...p}>
    <path d="M8 3v3a2 2 0 0 1-2 2H3" />
    <path d="M21 8h-3a2 2 0 0 1-2-2V3" />
    <path d="M3 16h3a2 2 0 0 1 2 2v3" />
    <path d="M16 21v-3a2 2 0 0 1 2-2h3" />
  </Stroke>
);

/** マークアップ（ペン）。 */
export const IconPen: React.FC<IconProps> = (p) => (
  <Stroke {...p}>
    <path d="M4 20l4-1L19 8a2.1 2.1 0 0 0-3-3L5 16l-1 4z" />
    <path d="M14 7l3 3" />
  </Stroke>
);

/** 元に戻す（取り消し）。 */
export const IconUndo: React.FC<IconProps> = (p) => (
  <Stroke {...p}>
    <path d="M9 14L4 9l5-5" />
    <path d="M4 9h10a6 6 0 0 1 0 12h-3" />
  </Stroke>
);

/** すべて元に戻す（二重の取り消し）。 */
export const IconUndoAll: React.FC<IconProps> = (p) => (
  <Stroke {...p}>
    <path d="M11 13L6 8l5-5" />
    <path d="M7 13L2 8l5-5" />
    <path d="M6 8h9a6 6 0 0 1 0 12h-3" />
  </Stroke>
);

/** 動画と同じ視点（ビデオカメラ）。 */
export const IconViewVideo: React.FC<IconProps> = (p) => (
  <Stroke {...p}>
    <rect x="2.5" y="6.5" width="13" height="11" rx="2" />
    <path d="M15.5 10.5l6-3.5v10l-6-3.5" />
  </Stroke>
);

/** 横から見る（横向きの矢印と人）。 */
export const IconViewSide: React.FC<IconProps> = (p) => (
  <Stroke {...p}>
    <circle cx="15" cy="5" r="2" />
    <path d="M15 8v7l-2 6M15 15l2 6" />
    <path d="M2 12h7M6.5 9.5L9 12l-2.5 2.5" />
  </Stroke>
);

/** 上から見る（真上から見た床と人の頭）。保存アイコン（下向き矢印）と紛れないよう矢印を使わない。 */
export const IconViewTop: React.FC<IconProps> = (p) => (
  <Stroke {...p}>
    <rect x="3.5" y="3.5" width="17" height="17" rx="3" />
    <circle cx="12" cy="12" r="3" />
    <path d="M12 3.5v3M12 17.5v3M3.5 12h3M17.5 12h3" />
  </Stroke>
);

/** 動画ファイルを選ぶ（フォルダ）。 */
export const IconFolder: React.FC<IconProps> = (p) => (
  <Stroke {...p}>
    <path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7z" />
  </Stroke>
);

/** ここを同期点にする（旗）。 */
export const IconFlag: React.FC<IconProps> = (p) => (
  <Stroke {...p}>
    <path d="M5 21V4" />
    <path d="M5 4h11l-2 4 2 4H5" />
  </Stroke>
);

/** 骨格の表示（棒人間）。 */
export const IconSkeleton: React.FC<IconProps> = (p) => (
  <Stroke {...p}>
    <circle cx="12" cy="4.5" r="2" />
    <path d="M12 7v7M7 10l5-1 5 1M9 21l3-7 3 7" />
  </Stroke>
);

/** 比較動画（フィルム）。 */
export const IconFilm: React.FC<IconProps> = (p) => (
  <Stroke {...p}>
    <rect x="3" y="4" width="18" height="16" rx="2" />
    <path d="M7 4v16M17 4v16M3 9h4M3 15h4M17 9h4M17 15h4" />
  </Stroke>
);

/** 3D 姿勢（立方体）。 */
export const IconCube: React.FC<IconProps> = (p) => (
  <Stroke {...p}>
    <path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z" />
    <path d="M12 12l8-4.5M12 12v9M12 12L4 7.5" />
  </Stroke>
);

/** 解析動画に戻す（戻り矢印＋棒人間ではなく、リンクを戻す矢印）。 */
export const IconReturn: React.FC<IconProps> = (p) => (
  <Stroke {...p}>
    <path d="M9 10L4 15l5 5" />
    <path d="M4 15h11a5 5 0 0 0 0-10h-3" />
  </Stroke>
);

/** 3D の視点プリセット（動画と同じ視点・横・上）のボタンに使うアイコン。 */
export const VIEW_PRESET_ICONS: Record<ViewPreset, React.FC<IconProps>> = {
  video: IconViewVideo,
  side: IconViewSide,
  top: IconViewTop,
};
