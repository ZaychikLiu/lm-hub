import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  base: './',
  build: {
    outDir: 'dist',
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('node_modules')) {
            return 'vendor';
          }
          if (id.includes('src/data/benchmark_data.json')) {
            return 'benchmark-data';
          }
          if (id.includes('src/data/research_atlas.json')) {
            return 'atlas-data';
          }
          if (id.includes('src/data/t3_scaling.json')) {
            return 't3-data';
          }
          if (id.includes('src/data/t2_50b.json')) {
            return 't2-data';
          }
          if (id.includes('src/data/arena_cards.json')) {
            return 'arena-data';
          }
          return undefined;
        },
      },
    },
  },
});
