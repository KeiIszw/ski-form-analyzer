#!/usr/bin/env bash
# EdgeTrace 用 ONNX モデル（public/models/*.onnx）を Cloudflare R2 バケットへアップロードするスクリプト。
#
# 使い方:
#   ./scripts/upload-models-r2.sh <R2_BUCKET_NAME>
#
# 前提:
#   - 事前に `./scripts/download-models.sh` で public/models/*.onnx を取得済みであること
#   - Cloudflare へのログイン（`npx wrangler login`）または `CLOUDFLARE_API_TOKEN` 設定済みであること
#   - `--remote` を明示してローカルエミュレータではなく本番 R2 バケットへ直接アップロードする

set -euo pipefail

if [[ $# -ne 1 || -z "${1:-}" ]]; then
  echo "Usage: $0 <R2_BUCKET_NAME>" >&2
  exit 1
fi

BUCKET_NAME="$1"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="${ROOT_DIR}/public/models"

MODELS=(
  "deimv2-n-coco-640.onnx"
  "rtmpose-m-halpe26-256x192.onnx"
  "vitpose-base-u8-256x192.onnx"
  # 3D タブ用。scripts/export-lifter-onnx.py で生成する
  "motionagformer-xs-h36m-27.onnx"
)

for file in "${MODELS[@]}"; do
  if [[ ! -f "${MODEL_DIR}/${file}" ]]; then
    echo "Error: ${MODEL_DIR}/${file} が見つかりません。先に ./scripts/download-models.sh（3D 用は scripts/export-lifter-onnx.py）を実行してください。" >&2
    exit 1
  fi
done

for file in "${MODELS[@]}"; do
  echo "==> Uploading ${file} to r2://${BUCKET_NAME}/${file}"
  npx --yes wrangler r2 object put "${BUCKET_NAME}/${file}" \
    --file "${MODEL_DIR}/${file}" \
    --content-type "application/octet-stream" \
    --cache-control "public, max-age=31536000, immutable" \
    --remote
done

echo ""
echo "完了しました。Cloudflare R2 バケットの公開 URL（https://pub-xxxx.r2.dev 等）を"
echo "ビルド時の環境変数 VITE_MODEL_BASE_URL に設定して Cloudflare Workers へデプロイしてください（docs/deploy-cloudflare.md 参照）。"
