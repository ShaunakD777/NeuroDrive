import { expect, type Page, test } from "@playwright/test";

import { chooseDriver, driveLoaded, drivePast, openFields, pause, setCars } from "./helpers";

// Limitation LV.5 (ADR-151): one hint belongs to the whole window, so none can be cut off by the
// panel it is used in. This test points at every control with a hint (`data-tip`), on every page, in
// a wide window and in a phone's, and reads where its hint ended up.

const WINDOWS = [
  { name: "a wide window", width: 1440, height: 900 },
  { name: "a phone's width", width: 390, height: 844 },
];
/** The hint stays this far from every edge of the window (`hintPlace.ts`, HINT_BORDER). */
const BORDER = 8;

/** What the hint on screen looks like, read at one instant, or null when there is none. */
const readHint = (page: Page) =>
  page.evaluate(() => {
    const e = document.querySelector<HTMLElement>('[data-testid="hint"]');
    if (e === null) return null;
    const { left, top, right, bottom } = e.getBoundingClientRect();
    /** How bright a colour is, 0 (black) to 1 (white), as WCAG defines it. */
    const light = (css: string) => {
      const [r, g, b] = css.match(/[\d.]+/g)!.map((text) => {
        const v = Number(text) / 255;
        return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
      });
      return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    };
    const style = getComputedStyle(e);
    const [dark, bright] = [light(style.color), light(style.backgroundColor)].sort((a, b) => a - b);
    return {
      text: e.textContent,
      box: { left, top, right, bottom },
      whole: e.scrollWidth <= e.clientWidth && e.scrollHeight <= e.clientHeight, // no text runs out of it
      contrast: (bright + 0.05) / (dark + 0.05),
    };
  });

/** Point at everything with a hint that can be pointed at; the hints read, and what is wrong. */
async function readHints(page: Page, where: string): Promise<{ read: string[]; faults: string[] }> {
  const read: string[] = [];
  const faults: string[] = [];
  const { width, height } = page.viewportSize()!;
  const controls = page.locator("[data-tip]");
  // A tab shows its controls as its data arrives: wait until no more have come for half a second.
  let count = -1;
  await expect
    .poll(async () => count === (count = await controls.count()), { intervals: [500] })
    .toBe(true);
  for (let k = 0; k < (await controls.count()); k++) {
    const control = controls.nth(k);
    // Again if a page that is still loading moves the control away from under the mouse.
    await expect(async () => {
      await page.mouse.move(0, height - 1);
      expect(await readHint(page)).toBeNull();
      // Its middle, if the mouse can reach it: not folded away, and nothing lies over it.
      const spot = await control.evaluate((e) => {
        e.scrollIntoView({ block: "nearest", inline: "nearest" });
        const r = e.getBoundingClientRect();
        const [x, y] = [r.left + r.width / 2, r.top + r.height / 2];
        const reached = r.width > 0 && document.elementFromPoint(x, y)?.closest("[data-tip]") === e;
        return reached ? { x, y, text: e.getAttribute("data-tip")! } : null;
      });
      if (spot === null) return;
      const name = `${where}: "${spot.text.slice(0, 50)}"`;
      await page.mouse.move(spot.x, spot.y);
      await expect.poll(async () => (await readHint(page))?.text, { message: name, timeout: 2_000 }).toBe(spot.text);
      const hint = await readHint(page);
      expect(hint?.text, name).toBe(spot.text);
      const { box, whole, contrast } = hint!;
      read.push(name);
      const least = BORDER - 0.5;
      const inside = Math.min(box.left, box.top, width - box.right, height - box.bottom) >= least;
      const clear = spot.y < box.top || spot.y > box.bottom; // it does not hide what it explains
      if (!inside || !whole || !clear || contrast < 4.5) {
        faults.push(`${name} ${JSON.stringify({ box, inside, whole, clear, contrast })}`);
      }
    }).toPass({ timeout: 15_000 });
  }
  await page.mouse.move(0, height - 1);
  return { read, faults };
}

const go = (page: Page, name: "Environment" | "Network" | "Experiment") =>
  page.getByRole("link", { name, exact: true }).click();

for (const window of WINDOWS) {
  test(`no hint is cut off on any page in ${window.name}`, async ({ page }) => {
    test.setTimeout(300_000);
    await page.setViewportSize({ width: window.width, height: window.height });
    const read: string[] = [];
    const faults: string[] = [];
    const look = async (where: string, least: number) => {
      const found = await readHints(page, where);
      expect(found.read.length, `hints read on ${where}`).toBeGreaterThanOrEqual(least);
      read.push(...found.read);
      faults.push(...found.faults);
    };

    await page.goto("/#/environment");
    await driveLoaded(page);
    await look("Environment, keyboard", 12);
    await openFields(page);
    await chooseDriver(page, "random_networks");
    await setCars(page, 5);
    await page.getByTestId("btn-play").first().click();
    await drivePast(page, 20);
    await pause(page);
    await look("Environment, paused", 12);
    await go(page, "Network");
    await look("Network, random networks", 5);

    // A raced generation: the Network page then has its Change and Mutation switches.
    const { runs } = (await (await page.request.get("/api/runs")).json()) as { runs: { run_id: string; status: string }[] };
    const ga = runs.find((r) => r.run_id.endsWith("-ga-e2e") && r.status === "completed")!.run_id;
    await go(page, "Experiment");
    await look("Toy lab", 6);
    await page.getByTestId("experiment-tab-timeline").click();
    await expect(page.getByTestId("timeline-run")).toBeEnabled();
    await page.getByTestId("timeline-run").selectOption(ga);
    await expect(page.getByTestId("timeline-label")).toHaveAttribute("data-unit", /\d/);
    await look("Timeline", 8);
    await page.getByTestId("timeline-race").click();
    await expect(page.getByTestId("timeline-race")).toContainText("races in the Environment view");
    await go(page, "Network");
    await look("Network, a raced generation", 5);

    await go(page, "Experiment");
    for (const tab of ["methods", "compare", "training", "datasets"]) {
      await page.getByTestId(`experiment-tab-${tab}`).click();
      await page.waitForLoadState("networkidle");
      await look(`Experiment, ${tab}`, 6);
    }

    for (const layout of ["split", "all"]) {
      await page.getByTestId(`layout-${layout}`).click();
      await look(`Layout ${layout}`, 12);
    }
    await page.getByTestId("layout-page").click();
    await page.getByTestId("tour-open").click();
    await expect(page.getByTestId("tour-next")).toBeVisible();
    await look("Tour", 6);

    console.log(`${window.name}: ${read.length} hints read`);
    expect(faults).toEqual([]);
  });
}

test("a hint follows its control: it changes with it, and goes when the control goes", async ({ page }) => {
  await page.goto("/#/environment");
  await driveLoaded(page);
  await chooseDriver(page, "expert");
  const hint = page.getByTestId("hint");
  const play = page.getByTestId("btn-play");
  await play.hover();
  await expect(hint).toHaveText(/^Run the simulation/);
  await play.click();
  await expect(hint).toHaveText(/^Pause/); // the mouse did not move
  await pause(page);
  await page.getByTestId("btn-save-drive").hover();
  await expect(hint).toHaveText(/drive/i);
  await play.evaluate((button: HTMLElement) => button.click()); // Save drive leaves while driving (LV.8)
  await expect(page.getByTestId("btn-save-drive")).toHaveCount(0);
  await expect(hint).toHaveCount(0);
  await pause(page);
  await play.hover();
  await expect(hint).toHaveCount(1);
  await page.getByTestId("hud").hover(); // something without a hint
  await expect(hint).toHaveCount(0);
});
