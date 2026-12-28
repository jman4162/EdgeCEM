import react from '@vitejs/plugin-react';
import { viteSingleFile } from 'vite-plugin-singlefile';
import { defineConfig } from 'vitest/config';

// One HTML file with everything in it: src/edgecem/report.py puts the data inside.
export default defineConfig({
  plugins: [react(), viteSingleFile({ removeViteModuleLoader: true })],
  build: {
    target: 'es2022',
    outDir: 'dist',
    assetsInlineLimit: () => true,
    chunkSizeWarningLimit: 4000,
  },
  test: { include: ['test/**/*.test.ts'] },
});
