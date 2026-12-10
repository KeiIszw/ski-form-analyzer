# EdgeTrace — ブラウザ完結スキー動画フォーム解析

動画のアップロード不要・サーバー不要で、スマホ／PC のブラウザ内だけでスキー滑走フォームを AI 解析できるフロントエンド完結 Web アプリです。

## 主な機能

- **AI骨格推定 & ターン自動検出**: MediaPipe Pose Landmarker（WebGL/WASM）でブラウザ内解析。左右ターン切り返しを自動検出し、内傾角・外向傾（アンギュレーション）・肩水平度・膝屈曲・左右対称性スコアを算出。
- **優先改善ポイント & 雪上ドリル提案**: 算出した指標から改善優先度の高い項目と具体的な雪上ドリルを提示。
- **Motion Photo（連続分解写真）**: 人物セグメンテーションマスクを用いて1ターンを1枚の多重露光風画像に合成（固定カメラ合成 / 追尾カメラ横展開、重心軌跡・骨格重ね描き、PNG保存対応）。
- **2動画の並列同期比較 & マークアップ**: 同期点合わせ・スロー再生（0.25x / 0.5x / 1.0x）・コマ送り・自由線／直線／3点角度計測・スナップショットPNG保存。
- **ローカル履歴・進捗トラッキング**: 解析結果を端末内の IndexedDB に保存し、スコア推移を可視化。

## ローカル起動・検証

```bash
npm install
npm test
npm run dev
```

本番ビルド:

```bash
npm run build
npm run preview
```

## Cloudflare Pages への無料デプロイ

1. このリポジトリを GitHub へ push する。
2. Cloudflare ダッシュボード → **Workers & Pages** → **Pages** → **Connect to Git** でリポジトリを選択。
3. ビルド設定を以下にする:
   - Framework preset: `Vite`
   - Build command: `npm run build`
   - Build output directory: `dist`
4. デプロイ完了後、発行された `*.pages.dev` URL をスマホの Safari / Chrome で開く（「ホーム画面に追加」で PWA として利用可能）。

## スマホ利用時のヒント

- iOS Safari のメモリ制限を回避するため、解析時は「見たい 1〜3 ターン（10〜20秒程度）」に区間を絞り、480p / 10〜12fps / Pose Lite の設定を推奨します。
- 初回解析時のみ MediaPipe の WASM と骨格モデル（数MB）を CDN から読み込みます。
