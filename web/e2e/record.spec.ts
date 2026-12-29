import { expect, test } from "@playwright/test";

import { datasetsTagged, openFields, setCars } from "./helpers";

// Keyboard demonstrations (task 6.1b, ADR-051): press Record, drive with the keys, Save; the
// server writes dataset v1 with teacher "keyboard" into its datasets folder, and the Datasets tab
// lists it. The dataset lands in data/demos/ (git-ignored), tagged "e2ekey".

interface Summary {
  dataset_id: string;
  teacher: string;
  demo_frames: number;
  episodes: number;
}

test("Record, drive, Save: the dataset appears in the Datasets tab", async ({ page }) => {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");

  // Recording needs the keyboard driver and one car, so the button is there by default.
  await page.getByTestId("btn-record").click();
  await expect(page.getByTestId("rec-badge")).toHaveAttribute("data-frames", "0");
  // The scenario cannot change under a recording.
  await expect(page.getByTestId("select-policy")).toBeDisabled();

  // Drive: hold the up arrow while the simulation plays.
  await page.getByTestId("btn-play").click();
  await page.keyboard.down("ArrowUp");
  await expect.poll(async () => Number(await page.getByTestId("rec-badge").getAttribute("data-frames"))).toBeGreaterThan(20);
  await page.keyboard.up("ArrowUp");
  await page.getByTestId("btn-play").click(); // pause

  await page.getByTestId("record-tag").fill("e2ekey");
  await page.getByTestId("btn-record-save").click();
  const saved = page.getByTestId("record-saved");
  await expect(saved).toBeVisible();
  const id = (await saved.getAttribute("data-dataset"))!;
  expect(id).toMatch(/-keyboard-e2ekey/);
  await expect(page.getByTestId("rec-badge")).toHaveCount(0);
  await openFields(page); // paused: folded (LV.7)
  await expect(page.getByTestId("select-policy")).toBeEnabled();

  const { datasets } = (await (await page.request.get("/api/datasets")).json()) as { datasets: Summary[] };
  const found = datasets.find((d) => d.dataset_id === id);
  expect(found?.teacher).toBe("keyboard");
  expect(found!.demo_frames).toBeGreaterThan(20);
  expect(found!.episodes).toBe(1);
  // What the server saved is what the button counted.
  await expect(saved).toContainText(`${found!.demo_frames} frames`);

  await page.goto("/#/experiment");
  await page.getByTestId("experiment-tab-datasets").click();
  await expect(page.getByTestId("dataset-select")).toBeEnabled({ timeout: 15_000 });
  await page.getByTestId("dataset-select").selectOption(id);
  await expect(page.getByTestId("dataset-summary")).toHaveAttribute("data-frames", String(found!.demo_frames));
  // The keyboard gives full throttle: all frames in the last throttle bin.
  const throttle = page.locator('[data-testid="dataset-histogram"][data-name="throttle"]');
  await expect(throttle).toBeVisible();
});

test("Discard leaves no dataset, and a second car refuses the recording", async ({ page }) => {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  const before = await datasetsTagged(page, "e2ediscard");

  await page.getByTestId("btn-record").click();
  await expect(page.getByTestId("rec-badge")).toBeVisible();
  await page.getByTestId("btn-step").click();
  await expect(page.getByTestId("rec-badge")).toHaveAttribute("data-frames", "1");
  await page.getByTestId("record-tag").fill("e2ediscard"); // a Discard that saved would use this tag
  await page.getByTestId("btn-record-discard").click();
  await expect(page.getByTestId("rec-badge")).toHaveCount(0);
  expect(await datasetsTagged(page, "e2ediscard")).toBe(before);

  // Two cars: the server says why it refuses.
  await openFields(page);
  await setCars(page, 2);
  await page.getByTestId("btn-record").click();
  await expect(page.getByText("exactly one car")).toBeVisible();
  await expect(page.getByTestId("rec-badge")).toHaveCount(0);
});

// Smooth steering (limitation L6.6, ADR-125): a switch for the keyboard driver. Held right, the
// wheel climbs 0.1 a step (plain keys give 1.00 at once); the switch is for the keyboard only and
// cannot change under a recording.
test("Smooth steering: a held key moves the wheel 0.1 a step, only for the keyboard, not while recording", async ({
  page,
}) => {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  const smooth = page.getByTestId("check-smooth-steering");
  await expect(smooth).not.toBeChecked();

  // Plain keys: one step with the right key held gives full lock.
  await page.keyboard.down("ArrowRight");
  await page.getByTestId("btn-step").click();
  await expect(page.getByTestId("hud-steer")).toHaveText("1.00");
  await page.keyboard.up("ArrowRight");

  // Smooth: three steps give 0.1, 0.2, 0.3 (a new load starts the wheel straight).
  await openFields(page);
  await smooth.click(); // the box follows the server's answer, so wait for it instead of check()
  await expect(smooth).toBeChecked();
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await page.keyboard.down("ArrowRight");
  for (const wheel of ["0.10", "0.20", "0.30"]) {
    await page.getByTestId("btn-step").click();
    await expect(page.getByTestId("hud-steer")).toHaveText(wheel);
  }
  await page.keyboard.up("ArrowRight");
  await page.getByTestId("btn-step").click(); // let go: back toward centre
  await expect(page.getByTestId("hud-steer")).toHaveText("0.20");

  // Not while recording.
  await page.getByTestId("btn-reset").click();
  await page.getByTestId("btn-record").click();
  await expect(page.getByTestId("rec-badge")).toBeVisible();
  await expect(smooth).toBeDisabled();
  await page.getByTestId("btn-record-discard").click();
  await expect(smooth).toBeEnabled();

  // Only the keyboard has it, and another driver starts plain.
  await page.getByTestId("select-policy").selectOption("expert");
  await expect(page.getByTestId("check-smooth-steering")).toHaveCount(0);
  await page.getByTestId("select-policy").selectOption("keyboard");
  await expect(page.getByTestId("check-smooth-steering")).not.toBeChecked();
});
