/**
 * Vite ビルド・開発サーバー設定。
 *
 * Cloudflare Pages 向けの静的フロントエンドビルドと、Vitest テスト環境を定義する。
 * MediaPipe の WASM / モデルロードと競合しないよう、不要な COEP は強制せず、
 * モバイル実機確認用に dev サーバーを LAN からも開けるようにしている。
 */
import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  optimizeDeps: {
    // onnxruntime-web の動的 WASM/JSEP ローダーが事前バンドルで壊れないよう除外する
    exclude: ['onnxruntime-web'],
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
