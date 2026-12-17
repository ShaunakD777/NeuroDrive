// Does the live view reach its target (docs/ARCHITECTURE.md §9): 30 frames per second with 50 cars?
// Task 12.3. Start both servers, then, from web/:
//
//   node scripts/live-fps.mjs                          # the newest GA run's last generation
//   node scripts/live-fps.mjs --run <run_id> --unit 45 --after 35 --seconds 10
//
// It opens Chromium (in its headless mode that paints like the normal one), races one whole GA generation (50 cars, plus the ghost) at normal
// speed and prints, per layout:
//
//   frames    frames per second that arrived from the Python server (at most 30 by design)
//   updates   how often per second the page got to draw (the screen rate = never held up; under 30 = the
//             target is missed, because some frames are never shown)
//   busy      the share of time the browser's drawing thread was working; near 100 % it stutters
//   gap p95   95 % of the waits between two arriving frames were shorter than this
//
// --after is how long the race runs before the measurement starts: the look-back strip grows for
// 60 s, so a young race is easier. Timings depend on the machine and on what else runs.
import { chromium } from "@playwright/test";

const args = process.argv.slice(2);
const option = (name, fallback) => {
  const at = args.indexOf(`--${name}`);
  return at === -1 ? fallback : args[at + 1];
};
const url = option("url", "http://127.0.0.1:5173");
const after = Number(option("after", "35"));
const seconds = Number(option("seconds", "10"));
const TARGET = 30;

const CASES = [
  { name: "Environment, network in the drawer", layout: "Environment", tab: "drawer-tab-network" },
  { name: "Environment, standings in the drawer", layout: "Environment", tab: "drawer-tab-standings" },
  { name: "All three views", layout: "All" },
];

async function gaRun(page) {
  const { runs } = await (await page.request.get(`${url}/api/runs`)).json();
  const wanted = option("run", null);
  const run = wanted !== null ? runs.find((r) => r.run_id === wanted) : runs.filter((r) => r.method === "ga" && r.status === "completed").sort((a, b) => b.run_id.localeCompare(a.run_id))[0];
  if (!run) throw new Error(wanted !== null ? `no run ${wanted}` : "no completed GA run in runs/: train one with configs/ga.yaml");
  return run.run_id;
}

async function measure(browser, { name, layout, tab }) {
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  await page.addInitScript(() => {
    window.arrived = [];
    window.updates = 0;
    const Socket = window.WebSocket;
    window.WebSocket = class extends Socket {
      constructor(...a) {
        super(...a);
        if (!String(a[0]).includes("/ws/live")) return;
        this.addEventListener("message", (e) => {
          if (e.data.startsWith('{"type":"frame"')) window.arrived.push(performance.now());
        });
      }
    };
    const count = () => {
      window.updates += 1;
      requestAnimationFrame(count);
    };
    requestAnimationFrame(count);
  });
  await page.goto(`${url}/#/experiment`);
  const run = await gaRun(page);
  await page.getByTestId("experiment-tab-timeline").click();
  await page.getByTestId("timeline-run").selectOption(run, { timeout: 60_000 });
  const slider = page.getByTestId("timeline-slider");
  await slider.waitFor();
  await slider.fill(option("unit", await slider.getAttribute("max")));
  const race = page.getByTestId("timeline-race");
  await race.click();
  await page.waitForFunction(() => /races in the/.test(document.querySelector('[data-testid="timeline-race"]')?.textContent ?? ""));
  if (layout === "All") await page.getByRole("group", { name: "Layout" }).getByRole("button", { name: "All", exact: true }).click();
  else await page.goto(`${url}/#/${layout.toLowerCase()}`); // only the hash changes: the race stays
  if (tab) await page.getByTestId(tab).click();
  await page.getByTestId("speed-1").first().click();
  await page.getByTestId("btn-play").first().click();
  await page.waitForTimeout(after * 1000);

  const devtools = await page.context().newCDPSession(page);
  await devtools.send("Performance.enable");
  const worked = async () => (await devtools.send("Performance.getMetrics")).metrics.find((m) => m.name === "TaskDuration").value;
  const busyBefore = await worked();
  const t0 = await page.evaluate(() => {
    window.arrived = [];
    window.updates = 0;
    return performance.now();
  });
  await page.waitForTimeout(seconds * 1000);
  const { t1, arrived, updates } = await page.evaluate(() => ({ t1: performance.now(), arrived: window.arrived, updates: window.updates }));
  const busy = (await worked()) - busyBefore;
  const span = (t1 - t0) / 1000;
  const cars = await page.getByTestId("environment-canvas").first().getAttribute("data-cars");
  await page.close();
  const gaps = arrived.slice(1).map((t, i) => t - arrived[i]).sort((a, b) => a - b);
  return {
    name,
    run,
    cars: cars.split(",").length,
    frames: arrived.length / span,
    updates: updates / span,
    busy: busy / span,
    gap: gaps[Math.floor(0.95 * gaps.length)] ?? NaN,
  };
}

const browser = await chromium.launch({ channel: "chromium" });
let met = true;
for (const one of CASES) {
  const r = await measure(browser, one);
  const ok = r.updates >= TARGET && r.frames >= TARGET - 1; // the server's clock rounds: 29.8 is 30
  met &&= ok;
  console.log(
    `${r.name.padEnd(38)} ${r.cars} cars  frames ${r.frames.toFixed(1)}/s  updates ${r.updates.toFixed(1)}/s  ` +
      `busy ${(100 * r.busy).toFixed(0)} %  gap p95 ${r.gap.toFixed(0)} ms  ${ok ? "meets" : "MISSES"} ${TARGET} per second`,
  );
}
await browser.close();
process.exitCode = met ? 0 : 1;
