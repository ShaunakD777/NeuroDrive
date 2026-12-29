import { expect, test } from "@playwright/test";

// The real circuits in the Track menu (limitation LV.9, api v1.51, ADR-148).

test("the Track menu lists the 23 circuits, and Monaco can be driven by the expert and by hand", async ({ page }) => {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  const menu = page.getByTestId("select-track");
  await expect(menu).toHaveValue("train_loop_01"); // still the track the app opens on
  await expect(menu.locator('optgroup[label="Usual tracks"] option')).toHaveCount(6);
  await expect(menu.locator('optgroup[label="Real circuits"] option')).toHaveCount(23);

  const progress = async () => Number((await page.getByTestId("hud-progress").innerText()).split(" ")[0]);
  await menu.selectOption({ label: "Monaco" });
  await expect(menu).toHaveValue("circuit_monaco");
  await expect(page.getByTestId("environment-canvas").first()).toHaveAttribute("data-road", "circuit_monaco");
  await page.getByTestId("select-policy").selectOption("expert");
  await expect(page.getByTestId("select-policy")).toHaveValue("expert");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await page.getByTestId("speed-8").click();
  await page.getByTestId("btn-play").click();
  await expect.poll(progress, { timeout: 30_000 }).toBeGreaterThan(300);
  await expect(page.getByTestId("hud-status")).toHaveText("Running");

  await page.getByTestId("select-policy").selectOption("keyboard");
  await expect(page.getByTestId("select-policy")).toHaveValue("keyboard");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await expect(menu).toHaveValue("circuit_monaco");
  await page.getByTestId("btn-play").click();
  await page.keyboard.down("ArrowUp");
  await expect.poll(progress).toBeGreaterThan(5);
  await page.keyboard.up("ArrowUp");
});
