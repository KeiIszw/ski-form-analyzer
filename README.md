# EdgeTrace — ブラウザ完結スキー動画 AI フォーム解析

動画のサーバーアップロード不要で、PC／スマホのブラウザ内だけでスキー滑走フォームの骨格推定・角度解析・並列比較を行えるフロントエンド Web アプリです。

![EdgeTrace Demo](docs/demo.gif)

## 主な機能

- **2段階 Top-Down AI 骨格推定（Web Worker + ONNX Runtime Web）**
  - 第1段に **DEIMv2-N (COCO)**、第2段に **RTMPose-M Body7-Halpe26（高速・推奨）** または **ViTPose-Base UINT8（高精度）** を組み合わせ、遠景や黒ウェア・深い内傾角のスキーヤーも安定して検出します。
  - 専用 Web Worker での推論分離と骨格追尾トラッキング（検出器間引き＋低信頼時自動フォールバック）により、ブラウザ UI を止めずに解析できます。
- **スキーヤー中央自動追尾ズーム & フレーム同期再生**
  - 単一 Canvas への一括合成描画＋`requestVideoFrameCallback` により、0.25x / 0.5x / 1.0x 再生やコマ送り時の動画・ズーム・骨格のブレを抑えています。
  - 正面撮り／追い撮り切替、トリミング区間限定再生、全画面モード、対象指定（ロックオン）に対応しています。
- **フォーム指標・3点角度ハイライト・縦型内傾角ゲージ**
  - ターン自動検出（左右ターン数・左右対称性・平均外向傾・左右膝角度・肩傾き）とターン別ピークジャンプ。
  - 動画左上の角度 HUD（内傾 / 外向傾 / 肩 / 左膝 / 右膝）をタップすると、該当角度を構成する 3 点・線分・角度弧を骨格上にハイライト表示できます（角度表示の ON/OFF 切替・スマホ横スワイプ対応）。
  - 縦型内傾角ゲージのドラッグスクラブで任意のターン局面へ即移動できます。
- **マークアップ・静止画／動画書き出し・2動画並列比較**
  - 解析・比較の両タブに折りたたみ式のマークアップバー（自由線 / 直線 / 3点角度計測）を搭載。
  - 骨格・追尾ズーム・マークアップ・角度 HUD を合成した PNG 静止画保存および MP4/WebM 動画書き出しに対応（スマホでは Web Share API 経由で写真アプリへ保存可能）。

## セットアップ & ローカル起動

### 1. 依存パッケージのインストール

```bash
npm install
```

### 2. ONNX モデルの取得

モデルファイル（`public/models/*.onnx`）はサイズおよびライセンス分離のためリポジトリに含めていません。各モデルのライセンス（[THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)）をご確認のうえ、付属スクリプトで Hugging Face から取得してください。

```bash
chmod +x scripts/download-models.sh
./scripts/download-models.sh
```

### 3. 開発サーバー起動・テスト・ビルド

```bash
npm test
npm run dev
```

本番ビルドとプレビュー:

```bash
npm run build
npm run preview
```

## ホスティング時の注意

- 本アプリは静的サイトとして配信できますが、`public/models/` に配置する ONNX モデルは 1 ファイルあたり 14〜83 MB になります。
- Cloudflare Pages など単一ファイルサイズ上限（例: 25 MiB）がある静的ホスティングへ公開する場合は、モデルファイルを Cloudflare R2 や Hugging Face 等の外部ストレージへ配置し、`src/lib/poseEngine.ts` のモデル URL を向けてご利用ください。

## ライセンス・サードパーティ表記

- 本リポジトリのソースコードは **[MIT License](./LICENSE)** のもとで公開しています。
- 利用しているライブラリ（React / ONNX Runtime Web / Vite 等）および外部取得する AI モデル（DEIMv2-N / RTMPose-M / ViTPose-Base、いずれも Apache License 2.0 系）の著作権・ライセンス表記およびデータセット利用上の注意事項は **[THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)** および [public/models/ATTRIBUTION.md](./public/models/ATTRIBUTION.md) をご参照ください。
