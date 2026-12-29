import { expect, type Page, test } from "@playwright/test";

import { datasetsTagged, openFields } from "./helpers";

// Saving a drive after it was driven (limitation L1.8, ADR-115): wire the neuron, let it drive,
// press Save drive; the server writes a dataset with teacher "live" and the Datasets tab shows it.
// The dataset lands in data/demos/ (git-ignored), tagged "e2elive".

interface Summary {
  dataset_id: string;
  teacher: string;
  demo_frames: number;
  episodes: number;
}

const datasets = async (page: Page) =>
  ((await (await page.request.get("/api/datasets")).json()) as { datasets: Summary[] }).datasets;

async function choose(page: Page, driver: string) {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await page.getByTestId("select-policy").selectOption(driver);
  await expect(page.getByTestId("select-policy")).toHaveValue(driver);
  await expect(page.getByTestId("hud-step")).toHaveText("0");
}

test("Wire the neuron, drive, save: the Datasets tab shows the drive", async ({ page }) => {
  await choose(page, "neuron");
  await expect(page.getByTestId("btn-record")).toHaveCount(0); // Record is the keyboard's
  await expect(page.getByTestId("btn-save-drive")).toBeDisabled(); // nothing driven yet

  await page.getByRole("link", { name: "Network" }).click();
  for (const [name, value] of [["w_left", "-12"], ["w_right", "12"], ["throttle", "0.24"]]) {
    const box = page.getByTestId(`number-${name}`);
    await box.fill(value!);
    await box.press("Enter");
  }
  await page.getByRole("link", { name: "Environment" }).click();
  await page.getByTestId("input-cars").fill("2");
  await page.getByTestId("input-cars").press("Enter");
  await expect(page.getByTestId("select-car")).toBeVisible();
  await page.getByTestId("btn-play").click();
  await expect.poll(async () => Number(await page.getByTestId("hud-step").textContent())).toBeGreaterThan(60);
  await page.getByTestId("btn-play").click(); // pause
  await expect(page.getByTestId("btn-play")).toHaveText("Play");
  const step = Number(await page.getByTestId("hud-step").textContent());

  await page.getByTestId("btn-save-drive").click();
  await expect(page.getByTestId("save-drive-tag")).toHaveValue("neuron"); // the driver's name
  await page.getByTestId("save-drive-tag").fill("not a tag");
  await expect(page.getByTestId("btn-save-drive-confirm")).toBeDisabled();
  await page.getByTestId("save-drive-tag").fill("e2elive");
  await page.getByTestId("btn-save-drive-confirm").click();
  const saved = page.getByTestId("drive-saved");
  await expect(saved).toBeVisible();
  const id = (await saved.getAttribute("data-dataset"))!;
  expect(id).toMatch(/-live-e2elive/);

  const found = (await datasets(page)).find((d) => d.dataset_id === id);
  expect(found).toMatchObject({ teacher: "live", episodes: 2, demo_frames: 2 * step });
  await expect(saved).toContainText(`2 drives, ${2 * step} frames`);
  await expect(page.getByTestId("hud-step")).toHaveText(String(step)); // the drive is untouched

  await page.goto("/#/experiment");
  await page.getByTestId("experiment-tab-datasets").click();
  await expect(page.getByTestId("dataset-select")).toBeEnabled({ timeout: 15_000 });
  await page.getByTestId("dataset-select").selectOption(id);
  await expect(page.getByTestId("dataset-summary")).toHaveAttribute("data-frames", String(2 * step));
  await expect(page.getByTestId("dataset-summary")).toContainText("live");
});

test("Cancel saves nothing, and a held-out track cannot be saved", async ({ page }) => {
  await choose(page, "constant");
  const before = await datasetsTagged(page, "e2ecancel");
  await page.getByTestId("btn-step").click();
  await expect(page.getByTestId("hud-step")).toHaveText("1");
  await page.getByTestId("btn-save-drive").click();
  await page.getByTestId("save-drive-tag").fill("e2ecancel"); // a Cancel that saved would use this tag
  await page.getByTestId("btn-save-drive-cancel").click();
  await expect(page.getByTestId("btn-save-drive")).toBeEnabled();
  expect(await datasetsTagged(page, "e2ecancel")).toBe(before);

  await openFields(page);
  await page.getByTestId("select-track").selectOption("hairpins_01");
  await expect(page.getByTestId("select-track")).toHaveValue("hairpins_01");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await page.getByTestId("btn-step").click();
  await expect(page.getByTestId("hud-step")).toHaveText("1");
  await expect(page.getByTestId("btn-save-drive")).toBeDisabled();
  await expect(page.getByTestId("btn-save-drive")).toHaveAttribute("data-tip", /training tracks/);
});
