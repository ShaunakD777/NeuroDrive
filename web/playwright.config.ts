import { defineConfig, devices } from "@playwright/test";

import { portFrom } from "./ports";

// The browser tests build the app, start their own two servers, the Python one (port 8001) and one
// for the built page (port 5174), and stop them at the end. They never use a server that is already running:
// the app a person has open on 8000 and 5173 is left alone, and the tests always see the code as
// it is now. ND_E2E_API_PORT and ND_E2E_WEB_PORT choose other ports (limitation L5.5, ADR-116); a
// port that is taken stops the run with a message naming it. Both still show the repository's
// runs/ and data/demos/. The Python server is started through `python -m neurodrive`, because
// Windows Smart App Control can block the generated nd.exe launcher. global-setup.ts trains the
// small toy runs the toy-lab test opens (task 3.8).
const API_PORT = portFrom("ND_E2E_API_PORT", 8001);
const WEB_PORT = portFrom("ND_E2E_WEB_PORT", 5174);

// Why the built app and not the dev server: the dev server hands a page 134 separate files, the
// built app 12. Windows now and then refuses a connection (net::ERR_NO_BUFFER_SPACE), and a page
// that lost one file stays blank. Built into a folder of its own, so `dist/` is left alone.
const BUILT = "node_modules/.e2e-dist";

export default defineConfig({
  testDir: "e2e",
  globalSetup: "./e2e/global-setup.ts",
  reporter: "list",
  // How long a check waits before it gives up. All tests share one Python server, and beside the
  // heavy ones a page was seen to take 4 s to show its first frame, so the default 5 s is too close.
  // It is a limit, not a wait: a check goes on as soon as its condition holds.
  expect: { timeout: 15_000 },
  timeout: 60_000,
  // Reduced motion: the Environment camera then jumps instead of gliding (task E3), so a camera
  // is settled the frame it changes, as the tests expect.
  use: { baseURL: `http://127.0.0.1:${WEB_PORT}`, reducedMotion: "reduce" },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: [
    {
      command: `uv run python -m neurodrive serve --port ${API_PORT}`,
      cwd: "..",
      url: `http://127.0.0.1:${API_PORT}/api/health`,
      reuseExistingServer: false,
      timeout: 120_000,
    },
    {
      command: `npx vite build --outDir ${BUILT} --emptyOutDir && npx vite preview --outDir ${BUILT}`,
      env: { ND_E2E_API_PORT: String(API_PORT), ND_E2E_WEB_PORT: String(WEB_PORT) },
      url: `http://127.0.0.1:${WEB_PORT}`,
      reuseExistingServer: false,
      timeout: 120_000,
    },
  ],
});
