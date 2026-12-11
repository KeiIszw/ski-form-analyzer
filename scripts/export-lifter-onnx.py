#!/usr/bin/env python3
"""3D タブ用の 2D→3D 変換モデル（MotionAGFormer-XS, Human3.6M）を公式重みから ONNX へ書き出す。

ONNX 版の配布元が無いため、公式リポジトリのコードと公式の学習済み重みから自分で変換する。
出力は public/models/motionagformer-xs-h36m-27.onnx（約 9.8 MB）。変換後に PyTorch と ONNX Runtime の
出力差（最大絶対誤差）を表示する。2026-12-12 の確認では 1e-6 程度だった。

前提: git と Python 3.10 以降。依存は一時ディレクトリの仮想環境に入れる（torch CPU 版で約 1 GB）。

実行例（uv を使う場合）:
    uv venv /tmp/lifter-venv && . /tmp/lifter-venv/bin/activate
    uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    uv pip install onnx onnxruntime gdown einops "timm==0.6.11" pyyaml easydict numpy
    python scripts/export-lifter-onnx.py

副作用: 作業ディレクトリ（既定 /tmp/motionagformer-export）へ公式リポジトリを clone し、重み（約 28 MB）を
Google Drive から取得する。public/models/ の同名ファイルは上書きする。
"""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

# 公式リポジトリと、変換を確認したコミット（2024-03 時点の最新）。
REPO_URL = "https://github.com/TaatiTeam/MotionAGFormer.git"
REPO_COMMIT = "4756fd1eb7cc73f0e991f091ff2280e030ab85f3"
# README の表「MotionAGFormer-XS / H3.6M weights」の Google Drive ファイル ID と、取得物の SHA-256。
CHECKPOINT_GDRIVE_ID = "1Pab7cPvnWG8NOVd0nnL1iqAfYCUY4hDH"
CHECKPOINT_SHA256 = "7abb32ea4a4bc1f675e2580f7b5aeb7c3bf9add46cfe4a770b18fb0cfcf64597"
CONFIG_NAME = "MotionAGFormer-xsmall.yaml"
OUTPUT_NAME = "motionagformer-xs-h36m-27.onnx"
# アプリ側（liftWorker.ts）が batch=2（元の向き＋左右反転）で呼ぶため、batch 次元は可変にする。
OPSET = 17


def sha256(path: Path) -> str:
    """ファイルの SHA-256 を16進文字列で返す。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_repo(work: Path) -> Path:
    """公式リポジトリを確認済みコミットで用意し、そのパスを返す。"""
    repo = work / "MotionAGFormer"
    if not repo.exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", REPO_COMMIT], check=True)
    return repo


def fetch_checkpoint(work: Path) -> Path:
    """公式の学習済み重みを取得し、ハッシュを検証して返す。

    Raises:
        SystemExit: ハッシュが一致しない場合（配布物が差し替わった可能性があるため変換しない）。
    """
    import gdown

    ckpt = work / "motionagformer-xs-h36m.pth.tr"
    if not ckpt.exists():
        gdown.download(id=CHECKPOINT_GDRIVE_ID, output=str(ckpt), quiet=False)
    digest = sha256(ckpt)
    if digest != CHECKPOINT_SHA256:
        sys.exit(f"重みのハッシュが一致しません: {digest}")
    return ckpt


def export(repo: Path, ckpt: Path, out: Path) -> None:
    """モデルを組み立てて ONNX に書き出し、PyTorch との出力差を表示する。"""
    import numpy as np
    import onnxruntime as ort
    import torch
    import yaml
    from easydict import EasyDict

    sys.path.insert(0, str(repo))
    from utils.learning import load_model  # 公式リポジトリのモデル生成関数

    args = EasyDict(yaml.safe_load((repo / "configs" / "h36m" / CONFIG_NAME).read_text()))
    model = load_model(args)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]
    # 学習時の DataParallel が付けた "module." 接頭辞を外す
    model.load_state_dict({k.replace("module.", "", 1): v for k, v in state.items()}, strict=True)
    model.eval()

    frames = args.n_frames
    sample = torch.randn(2, frames, 17, 3) * 0.3
    sample[..., 2] = torch.rand(2, frames, 17)
    with torch.no_grad():
        reference = model(sample).numpy()

    torch.onnx.export(
        model,
        (sample,),
        str(out),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=OPSET,
        dynamo=False,
    )
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = session.run(None, {"input": sample.numpy()})[0]
    print(f"書き出し: {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"PyTorch との最大絶対誤差: {np.abs(got - reference).max():.2e}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/motionagformer-export"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "public" / "models" / OUTPUT_NAME,
    )
    opts = parser.parse_args()
    opts.work_dir.mkdir(parents=True, exist_ok=True)
    repo = prepare_repo(opts.work_dir)
    ckpt = fetch_checkpoint(opts.work_dir)
    export(repo, ckpt, opts.out)


if __name__ == "__main__":
    main()
