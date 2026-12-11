# Included ONNX Models Attribution

The `.onnx` model files placed in this directory are all Apache License 2.0 compatible models selected via real ski-video benchmarking:

1. `deimv2-n-coco-640.onnx` (14.1 MB)
   - Architecture: DEIMv2 HGNetv2-N (COCO, 640×640) — [Intellindust-AI-Lab/DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2)
   - ONNX Export: [tatsuyaaaaaaa/deimv2-onnx](https://huggingface.co/tatsuyaaaaaaa/deimv2-onnx)
   - License: Apache License 2.0

2. `vitpose-base-u8-256x192.onnx` (83.4 MB)
   - Architecture: ViTPose-Base-Simple (UINT8 quantized, 256×192) — [ViTAE-Transformer/ViTPose](https://github.com/ViTAE-Transformer/ViTPose)
   - ONNX Export: [onnx-community/vitpose-base-simple](https://huggingface.co/onnx-community/vitpose-base-simple)
   - License: Apache License 2.0

3. `rtmpose-m-halpe26-256x192.onnx` (53.1 MB)
   - Architecture: RTMPose-M SimCC Body7 + Halpe26 (700e, 256×192) — [open-mmlab/mmpose](https://github.com/open-mmlab/mmpose)
   - ONNX Export: [Tau-J/RTMPose](https://huggingface.co/Tau-J/RTMPose)
   - License: Apache License 2.0

4. `motionagformer-xs-h36m-27.onnx` (9.8 MB)
   - Architecture: MotionAGFormer-XS (2D-to-3D pose lifting, 27 frames, Human3.6M) — [TaatiTeam/MotionAGFormer](https://github.com/TaatiTeam/MotionAGFormer)
   - ONNX Export: converted locally from the official checkpoint with `scripts/export-lifter-onnx.py`
   - License: Apache License 2.0 (code and released weights). The weights were trained on Human3.6M, whose license restricts use to non-commercial research.
