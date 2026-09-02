import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import path from 'node:path'

const projectRoot = path.resolve(__dirname, '../..')

export default defineConfig({
  plugins: [vue()],
  resolve: {
    alias: {
      '@shared-styles': path.resolve(projectRoot, 'src/rl_trading/dashboard/styles.css'),
    },
  },
  server: {
    host: '127.0.0.1',
    port: 5173,
    fs: {
      allow: [projectRoot],
    },
    proxy: {
      '/api': 'http://127.0.0.1:8080',
    },
  },
  test: {
    environment: 'node',
  },
})


