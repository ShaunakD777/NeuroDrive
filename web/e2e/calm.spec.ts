import { expect, test, type Page } from "@playwright/test";

import { openFields } from "./helpers";

// Task 12.3: while driving, the standings follow the race 5 times a second (the look-back strip did
// too, until limitation LV.6 hid it while driving) and the minimap's dots move without being
// rebuilt. What must not change: paused, everything on the page shows the same step.

test.use({ viewport: { width: 1600, height: 950 } });

const step = async (page: Page) => Number(await page.getByTestId("hud-step").textContent());
const dots = (page: Page): Promise<Record<string, [number, number]>> =>
  page.locator(".minimap circle").evaluateAll((all) =>
    Object.fromEntries(
      all.map((c) => [
        String((c as SVGElement).dataset.car),
        [Number(c.getAttribute("cx")), Number(c.getAttribute("cy"))] as [number, number],
      ]),
    ),
  );

test("the strip, the standings and the minimap follow the race and agree once it is paused", async ({ page }) => {
  await page.goto("/#/environment");
  await page.getByTestId("select-policy").selectOption("expert");
  await expect(page.getByTestId("select-policy")).toHaveValue("expert");
  await page.getByTestId("input-cars").fill("6");
  await page.getByTestId("input-cars").press("Enter");
  await expect(page.locator(".minimap circle")).toHaveCount(6);
  await page.getByTestId("drawer-tab-standings").click();
  await expect(page.getByTestId("standings-row")).toHaveCount(6);
  const before = await dots(page);

  await page.getByTestId("btn-play").click();
  await expect.poll(() => step(page), { timeout: 15_000 }).toBeGreaterThan(90);
  await expect(page.getByTestId("trail-panel")).toHaveCount(0); // hidden while driving
  await page.getByTestId("btn-play").click();
  await expect(page.getByTestId("btn-play")).toHaveText("Play");

  const now = String(await step(page));
  await expect(page.getByTestId("trail-slider")).toHaveValue(now);
  await expect(page.getByTestId("trail-readout")).toContainText(`step ${now}.`);
  const progress = Number((await page.getByTestId("hud-progress").textContent())!.replace(" m", ""));
  const row = page.locator('[data-testid="standings-row"][data-selected="true"] .standings-progress');
  await expect(row).toHaveAttribute("title", `${progress.toFixed(0)} m`);
  const after = await dots(page);
  expect(Object.keys(after)).toHaveLength(6);
  for (const [car, [x, y]] of Object.entries(after)) {
    expect(Math.hypot(x - before[car][0], y - before[car][1]), `car ${car} moved on the map`).toBeGreaterThan(5);
  }

  // choosing another car moves the ring, and its dot stays where that car is
  await openFields(page);
  await page.getByTestId("select-car").first().selectOption("3");
  await expect(page.locator(".minimap-selected")).toHaveAttribute("data-car", "3");
  await expect.poll(() => dots(page)).toEqual(after);
});
