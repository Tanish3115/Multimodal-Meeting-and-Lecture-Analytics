import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss()],
  server: { strictPort: true, proxy: { '/api': { target: 'http://127.0.0.1:8018', changeOrigin: false } } },
  build: { chunkSizeWarningLimit: 800 },
});

