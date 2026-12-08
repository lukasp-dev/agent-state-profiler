import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// base './': the built site works under any path (GitHub Pages serves it at /<repo>/).
export default defineConfig({
  plugins: [react()],
  base: './',
  build: { outDir: 'dist', emptyOutDir: true },
})
