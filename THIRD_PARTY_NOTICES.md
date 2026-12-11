# Third-Party Licenses & Model Attributions

EdgeTrace のソースコード本体は [MIT License](./LICENSE) のもとで公開されています。
本アプリが利用するサードパーティライブラリおよび外部から取得して使用する AI モデル（ONNX）のライセンス・出典は以下のとおりです。

## 1. ランタイム・ビルドライブラリ（npm）

| パッケージ | バージョン | ライセンス | 配布元 |
| --- | --- | --- | --- |
| React / React DOM | 19.3.1 | MIT | https://github.com/facebook/react |
| ONNX Runtime Web (`onnxruntime-web`) | 1.31.1 | MIT | https://github.com/microsoft/onnxruntime |
| Vite | 8.4.2 | MIT | https://github.com/vitejs/vite |
| `@vitejs/plugin-react` | 6.3.1 | MIT | https://github.com/vitejs/vite-plugin-react |
| Vitest | 5.1.2 | MIT | https://github.com/vitest-dev/vitest |
| three.js (`three`) | 0.187.0 | MIT | https://github.com/mrdoob/three.js |
| TypeScript | 7.0.2 | Apache-2.0 | https://github.com/microsoft/TypeScript |

※ ONNX Runtime Web の WASM ランタイムは実行時に jsDelivr CDN (`https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/`) から読み込みます。

## 2. AI モデル（ONNX・本リポジトリには未同梱）

モデルバイナリ（`public/models/*.onnx`）はファイルサイズおよびライセンス分離のため本リポジトリには含めていません。利用時は各配布元のライセンス条件を確認のうえ、`scripts/download-models.sh` 等で別途取得して配置してください。

1. **DEIMv2-N (COCO, 640×640)** (`deimv2-n-coco-640.onnx`, 約 14.1 MB)
   - 元プロジェクト: [Intellindust-AI-Lab/DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2)
   - ONNX 配布元: [tatsuyaaaaaaa/deimv2-onnx](https://huggingface.co/tatsuyaaaaaaa/deimv2-onnx) (`deimv2_hgnetv2_n_coco.onnx`)
   - ライセンス: **Apache License 2.0**
   - 備考: 本アプリは HGNetv2 バックボーン版（N）を使用しており、Meta DINOv3 ライセンス対象の上位サイズ（S/M/L/X）は使用していません。

2. **RTMPose-M SimCC Body7-Halpe26 (256×192)** (`rtmpose-m-halpe26-256x192.onnx`, 約 53.1 MB)
   - 元プロジェクト: [open-mmlab/mmpose](https://github.com/open-mmlab/mmpose)
   - ONNX 配布元: [Tau-J/RTMPose](https://huggingface.co/Tau-J/RTMPose) (`rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip`)
   - ライセンス: **Apache License 2.0**（コード・フレームワーク）
   - 備考: 学習済み重みは複数データセット（COCO / Halpe / Body7 等）を用いて学習されています。商用サービス等で再配布・運用する場合は、各学習データセットの利用規約もあわせてご確認ください。

3. **ViTPose-Base-Simple UINT8 (256×192)** (`vitpose-base-u8-256x192.onnx`, 約 83.4 MB)
   - 元プロジェクト: [ViTAE-Transformer/ViTPose](https://github.com/ViTAE-Transformer/ViTPose)
   - ONNX 配布元: [onnx-community/vitpose-base-simple](https://huggingface.co/onnx-community/vitpose-base-simple) (`onnx/model_uint8.onnx`)
   - ライセンス: **Apache License 2.0**
   - 備考: 学習済み重みは MS COCO データセット由来です。商用利用・再配布時は学習データセット条件をご確認ください。

4. **MotionAGFormer-XS (Human3.6M, 27 フレーム)** (`motionagformer-xs-h36m-27.onnx`, 約 9.8 MB)
   - 元プロジェクト: [TaatiTeam/MotionAGFormer](https://github.com/TaatiTeam/MotionAGFormer)（WACV 2024）
   - ONNX: 配布元が無いため、公式の学習済み重みから [scripts/export-lifter-onnx.py](./scripts/export-lifter-onnx.py) で変換して使用します。
   - ライセンス: **Apache License 2.0**（コード・公開重み）
   - 備考: 学習済み重みは Human3.6M データセットで学習されています。Human3.6M の利用規約は非商用の研究目的に限定されているため、商用サービス等で使う場合は学習データセットの条件をご確認ください。
