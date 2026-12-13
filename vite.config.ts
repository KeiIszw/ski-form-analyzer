/**
 * Vite ビルド・開発サーバー設定。
 *
 * Cloudflare Workers（静的アセット）向けの静的フロントエンドビルドと、Vitest テスト環境を定義する。
 * ONNX Runtime Web の WASM バイナリは実行時に jsDelivr CDN（`ort.env.wasm.wasmPaths`）から
 * 読み込むため、`onnxruntime-web-use-extern-wasm` 条件を指定して未使用の巨大 `.wasm` が
 * `dist/assets/` へ出力されないようにし、静的アセット 1 ファイルあたり 25 MiB の上限を回避している。
 */
import { defaultClientConditions } from 'vite';
import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  resolve: {
    conditions: ['onnxruntime-web-use-extern-wasm', ...defaultClientConditions],
  },
  optimizeDeps: {
    // onnxruntime-web の動的 WASM ローダーが事前バンドルで壊れないよう除外する
    exclude: ['onnxruntime-web', 'onnxruntime-web/wasm'],
  },
  server: {
    host: true,
    port: 5173,
  },
  test: {
    environment: 'node',
    include: ['src/**/*.test.ts'],
  },
});
