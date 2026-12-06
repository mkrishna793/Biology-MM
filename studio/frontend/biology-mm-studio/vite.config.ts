import { defaultClientConditions, defineConfig } from 'vite';

const apiPort = process.env.STUDIO_API_PORT ?? '8765';

export default defineConfig({
  resolve: {
    conditions: ['molstar-src', ...defaultClientConditions],
    dedupe: ['react', 'react-dom', 'rxjs'],
  },
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: `http://127.0.0.1:${apiPort}`,
        changeOrigin: true,
      },
      '/ws': {
        target: `ws://127.0.0.1:${apiPort}`,
        ws: true,
      },
    },
  },
  css: {
    preprocessorOptions: {
      scss: {
        quietDeps: true,
      },
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    target: 'es2022',
    sourcemap: false,
  },
});
