#!/usr/bin/env bash
# EdgeTrace が使用する 3 つの ONNX モデル（Apache-2.0 系）を Hugging Face から public/models/ へ取得するスクリプト。
# モデルバイナリ自体はリポジトリに含めていないため、初回セットアップ時に実行する。
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MODELS_DIR="${ROOT_DIR}/public/models"
mkdir -p "${MODELS_DIR}"

echo "[1/3] Downloading DEIMv2-N (COCO 640x640)..."
curl -fL \
  "https://huggingface.co/tatsuyaaaaaaa/deimv2-onnx/resolve/main/deimv2_hgnetv2_n_coco.onnx" \
  -o "${MODELS_DIR}/deimv2-n-coco-640.onnx"

echo "[2/3] Downloading RTMPose-M Body7-Halpe26 (256x192)..."
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT
curl -fL \
  "https://huggingface.co/Tau-J/RTMPose/resolve/main/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip" \
  -o "${TMP_DIR}/rtmpose.zip"
unzip -o -q "${TMP_DIR}/rtmpose.zip" -d "${TMP_DIR}/rtmpose"
RTM_ONNX="$(find "${TMP_DIR}/rtmpose" -name '*.onnx' | head -n 1)"
if [[ -z "${RTM_ONNX}" ]]; then
  echo "Error: RTMPose ONNX file not found inside zip." >&2
  exit 1
fi
cp "${RTM_ONNX}" "${MODELS_DIR}/rtmpose-m-halpe26-256x192.onnx"

echo "[3/3] Downloading ViTPose-Base UINT8 (256x192)..."
curl -fL \
  "https://huggingface.co/onnx-community/vitpose-base-simple/resolve/main/onnx/model_uint8.onnx" \
  -o "${MODELS_DIR}/vitpose-base-u8-256x192.onnx"

ls -lh "${MODELS_DIR}"/*.onnx
echo "Done! All models saved to ${MODELS_DIR}"

# 3D タブの 2D→3D 変換モデル（MotionAGFormer-XS）は ONNX の配布元が無いため、ここでは取得しない。
if [[ ! -f "${MODELS_DIR}/motionagformer-xs-h36m-27.onnx" ]]; then
  echo ""
  echo "Note: 3D タブを使う場合は scripts/export-lifter-onnx.py で motionagformer-xs-h36m-27.onnx を生成してください。"
fi
