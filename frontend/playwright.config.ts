import { defineConfig, devices } from '@playwright/test'

const python = process.env.RAGFORGE_PYTHON ?? 'python'
const apiPort = process.env.RAGFORGE_TEST_API_PORT ?? '8765'
const webPort = process.env.RAGFORGE_TEST_WEB_PORT ?? '4173'
const apiOrigin = `http://127.0.0.1:${apiPort}`
const webOrigin = `http://127.0.0.1:${webPort}`
const browserUrl = process.env.RAGFORGE_BROWSER_TEST_URL
export default defineConfig({
  testDir: './tests',
  testMatch: browserUrl ? '**/*.browser.spec.ts' : undefined,
  testIgnore: browserUrl ? undefined : '**/*.browser.spec.ts',
  timeout: browserUrl ? 120000 : 60000,
  expect: { timeout: browserUrl ? 30000 : 5000 },
  workers: 1,
  use: { baseURL: browserUrl ?? webOrigin, trace: 'retain-on-failure' },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'], viewport: { width: 1440, height: 980 } } }],
  webServer: browserUrl ? undefined : [
    { command: `"${python}" -m uvicorn ragforge.api:create_app --factory --port ${apiPort} --no-access-log`, url: apiOrigin + '/api/health', timeout: 35000 },
    { command: `node node_modules/vite/bin/vite.js preview --host 127.0.0.1 --strictPort --port ${webPort}`, url: webOrigin, timeout: 35000, env: { RAGFORGE_API_TARGET: apiOrigin } },
  ],
})
