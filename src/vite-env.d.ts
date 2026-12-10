/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Cloudflare R2 等の外部ストレージから ONNX モデルを配信する場合のベース URL（末尾スラッシュ不要）。 */
  readonly VITE_MODEL_BASE_URL?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
