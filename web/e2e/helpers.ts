import { expect, type Locator, type Page } from "@playwright/test";

// The waits the browser tests share (limitation L5.5). The page shows what the server last said,
// so a test that acts right after a change can act on the old state: it must first wait for a sign
// that the change has arrived. Never wait for a length of time instead: how long a change takes
// depends on how busy the machine is.

/**
 * Wait until a scenario is loaded and its first frame is here. While one is loading, the scenario
 * controls are disabled for a moment, and a click or key press that falls into it is lost.
 * Call it only after something has shown that the new scenario arrived (a car count, a track).
 */
export async function scenarioReady(page: Page) {
  await expect(page.getByTestId("select-policy").first()).toBeEnabled();
}

/**
 * How many datasets carry `tag`. A test that checks that nothing was saved counts its own tag only:
 * the tests run side by side and others save datasets of their own meanwhile.
 */
export async function datasetsTagged(page: Page, tag: string): Promise<number> {
  const answer = await (await page.request.get("/api/datasets")).json();
  return (answer.datasets as { dataset_id: string }[]).filter((d) => d.dataset_id.includes(`-${tag}`)).length;
}

/**
 * Wait until the drive the app loads by itself after opening has its first frame. Before that the
 * app has no track list, and a race or a replay asked for from the Timeline is dropped. The
 * Environment view must be on screen (its own page, or the Split or All layout).
 */
export async function driveLoaded(page: Page) {
  await expect(page.getByTestId("hud-step").first()).toHaveText("0");
}

/**
 * Open the scenario fields if they are folded behind their line: while paused, and in a narrow view
 * (limitation LV.7). While driving there is no line either: pause first.
 */
export async function openFields(page: Page) {
  const line = page.getByTestId("scenario-toggle").first();
  const bar = page.getByTestId("scenario-bar").first();
  await expect(line.or(bar).first()).toBeVisible();
  if ((await bar.count()) === 0) await line.click();
  await expect(bar).toBeVisible();
}

/** Choose the driver and wait for the server's scenario with it. */
export async function chooseDriver(page: Page, policy: string) {
  const picker = page.getByTestId("select-policy").first();
  await picker.selectOption(policy);
  await expect(picker).toHaveValue(policy); // it shows the server's scenario, not the click
  await scenarioReady(page);
}

/** Set the number of cars (2 or more) and wait for the server's scenario with them. */
export async function setCars(page: Page, cars: number) {
  const box = page.getByTestId("input-cars");
  await box.fill(String(cars));
  await box.press("Enter");
  // not the box itself: that shows the typed number at once
  await expect(page.getByTestId("select-car").first().locator("option")).toHaveCount(cars);
  await scenarioReady(page);
}

/** Tick "Random start" and wait for the server's scenario with a seed. */
export async function startAtRandom(page: Page) {
  const box = page.getByTestId("check-random-start");
  await box.click();
  await expect(box).toBeChecked(); // it shows the server's scenario, so it ticks a moment later
  await scenarioReady(page);
}

/**
 * Wait until the canvas has drawn what it was last told: three display frames pass (a change is
 * drawn on one of them) and the camera and the cars are where they were at the previous look.
 */
export async function settled(canvas: Locator) {
  let previous = "";
  await expect
    .poll(async () => {
      const now = await canvas.evaluate(async (c: HTMLElement) => {
        for (let i = 0; i < 3; i++) await new Promise((next) => requestAnimationFrame(next));
        return `${c.dataset.cameraMode}|${c.dataset.camera}|${c.dataset.cars}`;
      });
      const same = now === previous;
      previous = now;
      return same;
    })
    .toBe(true);
}

/**
 * Wait until the road's outline has arrived and is drawn. It is fetched after the scenario; until
 * then "Whole track" has nothing to fit and shows a placeholder camera (scale 1).
 */
export async function roadDrawn(canvas: Locator) {
  await expect(canvas).toHaveAttribute("data-road", /./);
  await settled(canvas);
}

/**
 * The step the panel over the track shows. Read this and not `hud-step` while driving: the slim line
 * has no step count (limitation LV.8), but carries it as an attribute.
 */
export async function stepNow(page: Page): Promise<number> {
  return Number(await page.getByTestId("hud").first().getAttribute("data-step"));
}

/** The selected car's distance along the lap, in metres, also while driving (as `stepNow`). */
export async function progressNow(page: Page): Promise<number> {
  return Number(await page.getByTestId("hud").first().getAttribute("data-progress"));
}

/** Let the simulation run until it has passed `step`. It may have ended by itself by then. */
export async function drivePast(page: Page, step: number, timeout = 30_000) {
  await expect
    .poll(() => stepNow(page), { timeout, intervals: [50] })
    .toBeGreaterThan(step);
}

/** Pause, and wait until the server has stopped. A drive that has just ended counts as paused. */
export async function pause(page: Page) {
  const button = page.getByTestId("btn-play").first();
  await expect(async () => {
    if ((await button.textContent()) === "Pause") await button.click({ timeout: 1_000 });
    await expect(button).toHaveText("Play", { timeout: 1_000 });
  }).toPass({ timeout: 15_000 });
}

/**
 * Every neuron's bias ring in the Network diagram matches the server's numbers (limitation L7.8,
 * ADR-128): `change` is c = change / largest change per layer and neuron; `mutated` and
 * `fromOther` (Mutation diff only) mark the genes. The ring's kind is "pos" or "neg" by the sign
 * of a changed (or mutated) bias, "other" for an unmutated bias from the second parent, none else.
 */
export async function expectBiasRings(page: Page, change: number[][], mutated?: boolean[][], fromOther?: boolean[][]) {
  const diagram = page.getByTestId("network-diagram").first();
  for (const [l, layer] of change.entries()) {
    for (const [i, c] of layer.entries()) {
      const node = diagram.getByTestId(`net-node-${l + 1}-${i}`);
      const isMutated = mutated ? (mutated[l]?.[i] ?? false) : c !== 0;
      const kind = isMutated ? (c < 0 ? "neg" : "pos") : fromOther?.[l]?.[i] ? "other" : null;
      await expect(node).toHaveAttribute("data-bias-change", String(c));
      if (kind === null) await expect(node).not.toHaveAttribute("data-bias-ring");
      else await expect(node).toHaveAttribute("data-bias-ring", kind);
    }
  }
}

/** The parts of a what-if answer the network picture draws (limitation LV.3); a NEAT car's are the dag ones. */
export interface WhatIfAnswer {
  type: string;
  observation: number[];
  base_outputs: number[];
  trace: { activations: number[][] } | null;
  explain: { contributions: number[][][] } | null;
  dag_trace: { values: number[] } | null;
  dag_explain: { contributions: number[] } | null;
}

/** Listen to the server's what-if answers as they arrive. Call it before the page opens. */
export function whatIfAnswers(page: Page): WhatIfAnswer[] {
  const answers: WhatIfAnswer[] = [];
  page.on("websocket", (socket) =>
    socket.on("framereceived", ({ payload }) => {
      const text = typeof payload === "string" ? payload : payload.toString();
      if (!text.includes('"explanation"')) return;
      const message = JSON.parse(text) as WhatIfAnswer;
      if (message.type === "explanation") answers.push(message);
    }),
  );
  return answers;
}

/** One attribute of every element whose test id starts with `prefix`, by the rest of the test id. */
export async function readAll(page: Page, prefix: string, attribute: string): Promise<Record<string, number>> {
  return page.locator(`[data-testid^="${prefix}"][${attribute}]`).evaluateAll(
    (all, [p, a]) => Object.fromEntries(all.map((e) => [e.getAttribute("data-testid")!.slice(p.length), Number(e.getAttribute(a))])),
    [prefix, attribute] as const,
  );
}
