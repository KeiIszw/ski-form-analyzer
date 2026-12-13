# EdgeTrace — ブラウザ完結スキー動画 AI フォーム解析

動画のサーバーアップロード不要で、PC／スマホのブラウザ内だけでスキー滑走フォームの骨格推定・角度解析・並列比較を行えるフロントエンド Web アプリです。

**デモ**: https://ski-form-analyzer.keiszw.workers.dev/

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
- **3D 姿勢表示（3D タブ）**
  - 解析した 2D 骨格の時系列を **MotionAGFormer-XS** で 3D 姿勢へ変換し、解析タブで選んだコマの姿勢を 3D の人形で表示します。
  - 視点の回転・ズーム、関節のドラッグによる姿勢の変更（骨の長さは固定）、3D での膝・股関節角度、上体の傾き、外向（肩と腰のねじれ）の表示に対応しています。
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

3D タブの 2D→3D 変換モデル（`motionagformer-xs-h36m-27.onnx`）は ONNX の配布元が無いため、公式の学習済み重みから変換します。手順は [scripts/export-lifter-onnx.py](./scripts/export-lifter-onnx.py) 冒頭のコメントを参照してください。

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

## デプロイ

Cloudflare Workers（アプリ本体）と Cloudflare R2（ONNX モデル）での公開手順は [docs/deploy-cloudflare.md](./docs/deploy-cloudflare.md) を参照してください。

## License

MIT（[LICENSE](./LICENSE)）
