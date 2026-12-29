// Does the live view reach its target (docs/ARCHITECTURE.md §9): 30 frames per second with 50 cars?
// Task 12.3. Start both servers, then, from web/:
//
//   node scripts/live-fps.mjs                          # the newest GA run's last generation
//   node scripts/live-fps.mjs --run <run_id> --unit 45 --after 35 --seconds 10
//   node scripts/live-fps.mjs --track monza_cw --after 180   # a long drive (limitation L5.6)
//   node scripts/live-fps.mjs --cases drawer --sessions 2 --repeat 5   # limitation L12.13
//
// It opens Chromium (in its headless mode that paints like the normal one), races one whole GA generation (50 cars, plus the ghost) at normal
// speed and prints, per layout:
//
//   frames    frames per second that arrived from the Python server (at most 30 by design)
//   updates   how often per second the page got to draw (the screen rate = never held up; under 30 = the
//             target is missed, because some frames are never shown)
//   busy      the share of time the browser's drawing thread was working; near 100 % it stutters
//   gap p95   95 % of the waits between two arriving frames were shorter than this
//   late      the share of those waits longer than 45 ms (a frame missed: 1.5 frames' time)
//
// --after is how many seconds of driving come before the measurement: the server's memory of
// the drive grows (limitation L5.6), so a young race is easier. With --track, 50 cars drive that track
// with the scripted expert instead of a race, their trail coloured by the reward (the dearest one to
// draw), and the driving before the measurement runs at speed 4. Timings depend on the machine and
// on what else runs.
//
// Since limitation L12.13: --cases drawer measures only the first case (the network in the
// drawer), --sessions 2 opens a second browser that races the same generation in a live session
// of its own, playing beside the measured one but not measured, and --repeat N measures N times
// and prints each case's median, as the criterion reads it. The target then also asks for at
// most 1 % late frames.
//
// Since limitation LV.4:
//   --visible          a normal window, maximised, as a person has it (its size and pixel density are the
//                      screen's); leave it in front while it runs, a covered window is not drawn
//   --browser msedge   an installed browser instead of Playwright's Chromium
//   --size 1528x779    the hidden window's size (default 1920x1080)
//   --density 1.25     pixels per point (default: 1 when hidden, the screen's own when visible). It matters:
//                      on a 1920-pixel screen scaled by 1.25 a window is 1528 points wide, and the All layout
//                      then shows the network's short summary; with 1 it shows the full diagram
//   --cases drawer,standings,all-layout   any of the three layouts (default: all three)
//   --url http://127.0.0.1:5174   another address, such as the built app's
//   merged    driving steps per second that never had a frame of their own. Every frame carries its step
//             number, so this says who lost a frame: many merged steps = the server sent fewer frames;
//             none, but many late waits = it sent them all and the page took them late
import { chromium } from "@playwright/test";

const args = process.argv.slice(2);
const option = (name, fallback) => {
  const at = args.indexOf(`--${name}`);
  return at === -1 ? fallback : args[at + 1];
};
const url = option("url", "http://127.0.0.1:5173");
const after = Number(option("after", "35"));
const seconds = Number(option("seconds", "10"));
const longTrack = option("track", null);
const sessions = Number(option("sessions", "1"));
const repeat = Number(option("repeat", "1"));
const visible = args.includes("--visible");
const channel = option("browser", "chromium");
const [width, height] = option("size", "1920x1080").split("x").map(Number);
const density = option("density", null); // null: 1 when hidden, the screen's own when visible
const TARGET = 30;
const LATE_MS = 45;
const LATE_SHARE = 0.01;

const CASES = [
  { id: "drawer", name: "Environment, network in the drawer", layout: "Environment", tab: "drawer-tab-network" },
  { id: "standings", name: "Environment, standings in the drawer", layout: "Environment", tab: "drawer-tab-standings" },
  { id: "all-layout", name: "All three views", layout: "All" },
];

const launch = () => chromium.launch({ channel, headless: !visible, args: visible ? ["--start-maximized", ...(density === null ? [] : [`--force-device-scale-factor=${density}`])] : [] });
/** A page of its own; a visible one fills its window instead of pretending to a size. */
const newPage = (browser) =>
  browser.newPage(visible ? { viewport: null } : { viewport: { width, height }, deviceScaleFactor: Number(density ?? 1) });

async function gaRun(page) {
  const { runs } = await (await page.request.get(`${url}/api/runs`)).json();
  const wanted = option("run", null);
  const run = wanted !== null ? runs.find((r) => r.run_id === wanted) : runs.filter((r) => r.method === "ga" && r.status === "completed").sort((a, b) => b.run_id.localeCompare(a.run_id))[0];
  if (!run) throw new Error(wanted !== null ? `no run ${wanted}` : "no completed GA run in runs/: train one with configs/ga.yaml");
  return run.run_id;
}

/** Race the GA run's last generation (or --unit's) from its first start. */
async function raceGeneration(page) {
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
}

/** 50 expert cars on --track, the trail coloured by the step reward. */
async function longDrive(page) {
  await page.goto(`${url}/#/environment`);
  await page.getByTestId("select-track").selectOption(longTrack);
  await page.getByTestId("select-policy").selectOption("expert");
  const cars = page.getByTestId("input-cars");
  await cars.fill("50");
  await cars.press("Enter");
  await page.waitForFunction(() => document.querySelector('[data-testid="select-car"]')?.querySelectorAll("option").length === 50);
}

/** A second live session (--sessions 2): its own browser, the same race, paused on the Environment page. */
async function secondSession() {
  const browser = await launch();
  const page = await newPage(browser);
  if (longTrack === null) await raceGeneration(page);
  else await longDrive(page);
  await page.goto(`${url}/#/environment`);
  await page.getByTestId("speed-1").first().click();
  return { browser, page };
}

async function measure(browser, { name, layout, tab }) {
  const other = sessions > 1 ? await secondSession() : null;
  const page = await newPage(browser);
  await page.addInitScript(() => {
    window.arrived = [];
    window.steps = [];
    window.updates = 0;
    const Socket = window.WebSocket;
    window.WebSocket = class extends Socket {
      constructor(...a) {
        super(...a);
        if (!String(a[0]).includes("/ws/live")) return;
        this.addEventListener("message", (e) => {
          if (!e.data.startsWith('{"type":"frame","step":')) return;
          window.arrived.push(performance.now());
          window.steps.push(parseInt(e.data.slice(23), 10));
        });
      }
    };
    const count = () => {
      window.updates += 1;
      requestAnimationFrame(count);
    };
    requestAnimationFrame(count);
  });
  if (longTrack === null) await raceGeneration(page);
  else await longDrive(page);
  if (layout === "All") await page.getByRole("group", { name: "Layout" }).getByRole("button", { name: "All", exact: true }).click();
  else await page.goto(`${url}/#/${layout.toLowerCase()}`); // only the hash changes: the race stays
  if (tab) await page.getByTestId(tab).click();
  if (longTrack !== null) {
    // the choice is in the look-back strip, which shows only while paused (limitation LV.6)
    await page.getByTestId("btn-step").first().click();
    await page.getByTestId("trail-colour").first().selectOption("reward");
  }
  const fast = longTrack === null ? 1 : 4;
  await page.getByTestId(`speed-${fast}`).first().click();
  await page.getByTestId("btn-play").first().click();
  if (other !== null) await other.page.getByTestId("btn-play").first().click(); // both play from now on
  await page.waitForTimeout((after * 1000) / fast);
  await page.getByTestId("speed-1").first().click();

  const devtools = await page.context().newCDPSession(page);
  await devtools.send("Performance.enable");
  const worked = async () => (await devtools.send("Performance.getMetrics")).metrics.find((m) => m.name === "TaskDuration").value;
  const busyBefore = await worked();
  const t0 = await page.evaluate(() => {
    window.arrived = [];
    window.steps = [];
    window.updates = 0;
    return performance.now();
  });
  await page.waitForTimeout(seconds * 1000);
  const { t1, arrived, steps, updates, screen } = await page.evaluate(() => ({
    t1: performance.now(),
    arrived: window.arrived,
    steps: window.steps,
    updates: window.updates,
    screen: `${window.innerWidth}x${window.innerHeight} at ${window.devicePixelRatio}`,
  }));
  const busy = (await worked()) - busyBefore;
  const span = (t1 - t0) / 1000;
  const cars = await page.getByTestId("environment-canvas").first().getAttribute("data-cars");
  await page.close();
  if (other !== null) await other.browser.close();
  const gaps = arrived.slice(1).map((t, i) => t - arrived[i]).sort((a, b) => a - b);
  return {
    name,
    cars: cars.split(",").length,
    frames: arrived.length / span,
    updates: updates / span,
    busy: busy / span,
    merged: (steps.at(-1) - steps[0] - (steps.length - 1)) / span,
    screen,
    gap: gaps[Math.floor(0.95 * gaps.length)] ?? NaN,
    late: gaps.length > 0 ? gaps.filter((g) => g > LATE_MS).length / gaps.length : NaN,
  };
}

const median = (values) => {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
};

const line = (r) =>
  `${r.name.padEnd(38)} ${r.cars} cars  frames ${r.frames.toFixed(1)}/s  updates ${r.updates.toFixed(1)}/s  ` +
  `busy ${(100 * r.busy).toFixed(0)} %  merged ${r.merged.toFixed(1)}/s  gap p95 ${r.gap.toFixed(0)} ms  late ${(100 * r.late).toFixed(1)} %`;

const meets = (r) => r.updates >= TARGET && r.frames >= TARGET - 1 && r.late <= LATE_SHARE; // the server's clock rounds: 29.8 is 30

const wantedCases = option("cases", "drawer,standings,all-layout").split(",");
const cases = CASES.filter((c) => wantedCases.includes(c.id));
if (cases.length !== wantedCases.length) throw new Error(`--cases takes ${CASES.map((c) => c.id).join(", ")}, separated by commas`);
const browser = await launch();
console.log(`${sessions} live session${sessions > 1 ? "s" : ""}, ${repeat} run${repeat > 1 ? "s" : ""}`);
const results = cases.map(() => []);
for (let k = 0; k < repeat; k++) {
  for (const [c, one] of cases.entries()) {
    const r = await measure(browser, one);
    results[c].push(r);
    console.log(`${repeat > 1 ? `run ${k + 1}  ` : ""}${line(r)}  ${meets(r) ? "meets" : "MISSES"} the target`);
  }
}
let met = true;
for (const runs of results) {
  const keys = ["frames", "updates", "busy", "merged", "gap", "late"];
  const r = { name: runs[0].name, cars: runs[0].cars, ...Object.fromEntries(keys.map((key) => [key, median(runs.map((x) => x[key]))])) };
  met &&= meets(r);
  if (repeat > 1) console.log(`median ${line(r)}  ${meets(r) ? "meets" : "MISSES"} the target`);
}
console.log(`window: ${visible ? "visible" : "hidden"} ${channel}, ${results[0][0].screen} pixels per point`);
console.log(`target: ${TARGET} frames and screen updates per second, at most ${100 * LATE_SHARE} % of waits over ${LATE_MS} ms`);
await browser.close();
process.exitCode = met ? 0 : 1;
