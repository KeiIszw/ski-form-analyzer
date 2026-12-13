# Cloudflare Workers + Cloudflare R2 での公開手順

EdgeTrace はフロントエンド（約 430 KB）を **Cloudflare Workers の静的アセット**、大容量の ONNX モデル（計約 151 MB、単一ファイル最大約 83 MB）を **Cloudflare R2** から分離配信する構成に対応しています。

- アプリ本体は初回アクセス時に Cache Storage API（`edgetrace-models-v1`）へモデルを永続キャッシュするため、2 回目以降はモデルを再ダウンロードせずに動作します。
- ONNX Runtime Web の WASM バイナリは実行時に jsDelivr CDN から読み込まれるため、ビルド成果物 `dist/` には 25 MiB を超えるファイルが含まれません。

## 1. Cloudflare R2 バケットの作成と公開設定

1. Cloudflare ダッシュボードで **R2 Object Storage → バケットを作成**（例: `edgetrace-models`）。
2. バケットの **設定（Settings）** から **公開開発 URL（`r2.dev`）を有効化**（または独自ドメインを接続）し、発行されたベース URL（例: `https://pub-xxxxxxxxxxxxxxxx.r2.dev`）を控えます。
3. 同じくバケットの **設定 → CORS ポリシー** に以下を設定します（本番ドメインだけに絞る場合は `AllowedOrigins` を `https://<worker名>.<アカウントのサブドメイン>.workers.dev` に変更してください）。

```json
[
  {
    "AllowedOrigins": ["*"],
    "AllowedMethods": ["GET", "HEAD"],
    "AllowedHeaders": ["*"],
    "MaxAgeSeconds": 86400
  }
]
```

## 2. ONNX モデル 3 ファイルを R2 へアップロード

あらかじめ `./scripts/download-models.sh` で `public/models/` に取得した以下 3 ファイルを、R2 バケットのルートに配置します。

- `deimv2-n-coco-640.onnx`（約 14 MB）
- `rtmpose-m-halpe26-256x192.onnx`（約 53 MB）
- `vitpose-base-u8-256x192.onnx`（約 83 MB）

ブラウザの R2 管理画面からドラッグ＆ドロップでアップロードするか、付属スクリプト（Wrangler CLI 経由・`Cache-Control: immutable` 付き）で一括アップロードできます。

```bash
npx wrangler login
./scripts/upload-models-r2.sh edgetrace-models
```

## 3. Cloudflare Workers へデプロイ

アプリは Worker スクリプトを持たない静的アセットだけの構成です。設定はリポジトリ直下の [`wrangler.jsonc`](../wrangler.jsonc)（`dist/` を配信、SPA として未知のパスにも `index.html` を返す）にあります。`public/_headers` のセキュリティヘッダーは Workers でもそのまま適用されます。

R2 の公開ベース URL（手順 1 で控えたもの、末尾 `/` 不要）をビルド時に埋め込み、Wrangler でデプロイします。

```bash
npx wrangler login
VITE_MODEL_BASE_URL=https://pub-xxxxxxxxxxxxxxxx.r2.dev npm run build
npx wrangler deploy
```

GitHub への push で自動デプロイしたい場合は、Cloudflare ダッシュボードの **Workers & Pages → 対象の Worker → 設定 → ビルド** でリポジトリを接続し、ビルドコマンド `npm run build`、デプロイコマンド `npx wrangler deploy`、ビルド変数 `VITE_MODEL_BASE_URL` を設定します。

ローカル開発時は `VITE_MODEL_BASE_URL` を未設定のままにすると、`public/models/` から自動で読み込まれます（[`.env.example`](../.env.example) 参照）。
