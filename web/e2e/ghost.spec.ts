import { expect, type Locator, type Page, test } from "@playwright/test";

import { readAll, whatIfAnswers } from "./helpers";

// Step R1 (ADR-066): these tests use the All layout, whose views are about 620 px wide in a 1920 px
// window. In Playwright's default 1280 px window they would be about 412 px, where the Network view
// shows its compact summary instead of the diagram and the Environment folds its scenario fields.
test.use({ viewport: { width: 1920, height: 1080 } });

// Follow-up to task 2.10: the what-if ghost car (ADR-026) and choosing the car from the Network
// page (drop-down, and clicking a car in the drawer's small track view).

async function randomNetworks(page: Page) {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await page.getByTestId("select-policy").selectOption("random_networks");
  await expect(page.getByTestId("select-policy")).toHaveValue("random_networks");
  const box = page.getByTestId("input-cars");
  await box.fill("20");
  await box.press("Enter");
  await expect(page.getByTestId("select-car").locator("option")).toHaveCount(20);
}

/** Car 5 after 12 steps, Steer selected, Environment and Network side by side. */
async function inspectCar5(page: Page) {
  await randomNetworks(page);
  await page.getByRole("group", { name: "Layout" }).getByRole("button", { name: "All" }).click();
  await page.getByTestId("select-car").selectOption("4");
  for (let i = 0; i < 12; i++) await page.getByTestId("btn-step").click();
  await expect(page.getByTestId("hud-step")).toHaveText("12");
  await page.getByTestId("net-node-3-0").click();
  await expect(page.getByTestId("whatif-panel")).toBeVisible();
}

const ghostOf = (canvas: Locator) => canvas.getAttribute("data-ghost");

async function carPositions(canvas: Locator): Promise<[number, number][]> {
  const text = (await canvas.getAttribute("data-cars")) ?? "";
  return text === "" ? [] : text.split(",").map((p) => p.split(":").map(Number) as [number, number]);
}

test("moving a what-if slider draws the ghost car; resetting or stepping removes it", async ({
  page,
}) => {
  await inspectCar5(page);
  const canvas = page.getByTestId("environment-canvas").first();
  await expect(canvas).toHaveAttribute("data-ghost", "");
  await expect(page.getByTestId("ghost-legend")).toHaveCount(0);

  await page.getByTestId("whatif-6").fill("0.9"); // heading error far to one side
  await expect.poll(() => ghostOf(canvas)).not.toBe("");
  const [x, y, psi] = ((await ghostOf(canvas)) ?? "").split(",").map(Number);
  expect([x, y, psi].every(Number.isFinite)).toBe(true);
  await expect(page.getByTestId("ghost-legend")).toContainText("What-if ghost");
  await expect(page.getByTestId("ghost-legend")).toContainText("car 5");

  // a different question moves the ghost
  await page.getByTestId("whatif-6").fill("-0.9");
  await expect.poll(() => ghostOf(canvas)).not.toBe(`${x},${y},${psi}`);

  await page.getByTestId("whatif-reset").click();
  await expect(canvas).toHaveAttribute("data-ghost", "");

  await page.getByTestId("whatif-6").fill("0.9");
  await expect.poll(() => ghostOf(canvas)).not.toBe("");
  await page.getByTestId("btn-step").click(); // the moment has passed
  await expect(page.getByTestId("hud-step")).toHaveText("13");
  await expect(canvas).toHaveAttribute("data-ghost", "");
});

test("the ghost also shows in the Network page's drawer while the sliders are moved", async ({
  page,
}) => {
  await randomNetworks(page);
  await page.getByTestId("select-car").selectOption("4");
  for (let i = 0; i < 12; i++) await page.getByTestId("btn-step").click();
  await expect(page.getByTestId("hud-step")).toHaveText("12"); // a step that arrives later removes the ghost
  await page.getByRole("link", { name: "Network" }).click();
  await page.getByTestId("net-node-3-0").click();
  await page.getByTestId("whatif-6").fill("0.9");
  const drawerCanvas = page.getByTestId("environment-compact").getByTestId("environment-canvas");
  await expect.poll(() => ghostOf(drawerCanvas)).not.toBe("");
});

test("the Network page's drop-down jumps straight to any car", async ({ page }) => {
  await randomNetworks(page);
  await page.getByRole("link", { name: "Network" }).click();
  const pick = page.getByTestId("car-pick");
  await expect(pick.locator("option")).toHaveCount(20);
  await pick.selectOption("13");
  await expect(page.getByText("The network of car 14")).toBeVisible();
  await expect(page.getByTestId("car-label")).toHaveText("of 20");
  await page.getByTestId("car-next").click();
  await expect(pick).toHaveValue("14");
  await page.getByRole("link", { name: "Environment" }).click();
  await expect(page.getByTestId("select-car")).toHaveValue("14");
});

test("clicking a car in the drawer's track view selects it on the Network page", async ({ page }) => {
  await randomNetworks(page);
  // Seeded random starts spread the 20 cars round the 731 m loop (about 36 m apart), so the
  // drawer's close-up view (it follows the selected car) shows a few of them, well separated.
  await page.getByTestId("check-random-start").click();
  await expect(page.getByTestId("check-random-start")).toBeChecked();
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await page.getByRole("link", { name: "Network" }).click();
  const canvas = page.getByTestId("environment-compact").getByTestId("environment-canvas");
  await expect.poll(async () => (await carPositions(canvas)).length).toBe(20);
  const box = await canvas.boundingBox();
  expect(box).not.toBeNull();
  const cars = await carPositions(canvas);
  const inside = ([x, y]: [number, number]) => x > 8 && y > 8 && x < box!.width - 8 && y < box!.height - 8;
  const alone = cars.findIndex(
    (p, i) => i !== 0 && inside(p) && cars.every((q, j) => j === i || Math.hypot(q[0] - p[0], q[1] - p[1]) > 30),
  );
  expect(alone).toBeGreaterThan(0); // at least one other car stands on its own in view
  await canvas.click({ position: { x: cars[alone][0], y: cars[alone][1] } });
  await expect(page.getByTestId("car-pick")).toHaveValue(String(alone));
  await expect(page.getByText(`The network of car ${alone + 1}`)).toBeVisible();
});

// Limitation LV.3 (ADR-153): while a what-if is open the network picture draws Python's answer to it.

/** What the diagram shows: every circle, input, output and (in Flow) line, by layer and place. */
async function drawn(page: Page) {
  return {
    circles: await readAll(page, "net-node-", "data-activation"),
    inputs: await readAll(page, "net-input-", "data-value"),
    outputs: await readAll(page, "net-output-", "data-value"),
    lines: await readAll(page, "net-edge-", "data-carries"),
  };
}

test("the diagram draws the what-if's circles, outputs and Flow; the rail keeps the real car", async ({ page }) => {
  const answers = whatIfAnswers(page);
  await inspectCar5(page);
  await page.getByTestId("show-flow").click();
  await expect(page.getByTestId("network-flow-legend")).toBeVisible();
  const before = await drawn(page);
  expect(Object.keys(before.circles)).toHaveLength(41);
  expect(Object.keys(before.lines)).toHaveLength(400);
  const headline = await page.getByTestId("inspector-headline").textContent();
  await expect(page.getByTestId("whatif-note")).toBeHidden();
  // the sliders lie under the diagram here: they must not move from under the mouse
  const slider = page.getByTestId("whatif-2");
  await slider.scrollIntoViewIfNeeded();
  const at = await slider.boundingBox();

  await slider.fill("0.2");
  await expect(page.getByTestId("whatif-note")).toBeVisible();
  expect((await slider.boundingBox())!.y).toBeCloseTo(at!.y, 0);
  expect(answers).toHaveLength(1);
  const { trace, explain, base_outputs } = answers[0]!;
  const layers = trace!.activations;
  const by = (rows: number[][]) => Object.fromEntries(rows.flatMap((row, l) => row.map((v, i) => [`${l}-${i}`, v])));
  const flat = (row: number[]) => Object.fromEntries(row.map((v, i) => [String(i), v]));
  const flow = Object.fromEntries(
    explain!.contributions.flatMap((m, l) => m.flatMap((row, to) => row.map((c, from) => [`${l}-${from}-${to}`, c]))),
  );
  await expect.poll(() => drawn(page)).toEqual({
    circles: by(layers),
    inputs: flat(layers[0]!),
    outputs: flat(layers[layers.length - 1]!),
    lines: flow,
  });
  expect(layers[layers.length - 1]).not.toEqual(base_outputs); // it is a different decision

  // The marks stand at the real car's values, on the changed input and the outputs only.
  expect(await readAll(page, "net-real-in-", "data-value")).toEqual({ "2": before.inputs["2"] });
  expect(await readAll(page, "net-real-out-", "data-value")).toEqual(before.outputs);
  // Steer's mark is drawn at its place on the bar: 59 units per 1.0 from the middle of 118.
  const steerMark = page.getByTestId("net-real-out-0");
  const barLeft = Number(await steerMark.locator("xpath=..").locator("rect").first().getAttribute("x"));
  expect(Number(await steerMark.getAttribute("x1")) - barLeft - 59).toBeCloseTo(59 * before.outputs["0"]!, 3);
  await expect(page.getByTestId("net-input-2")).toHaveClass(/net-value-tried/);
  await expect(page.getByTestId("net-input-1")).not.toHaveClass(/net-value-tried/);
  // The rail still explains the real car, and says so.
  await expect(page.getByTestId("inspector-whose")).toHaveText("The real car, now");
  await expect(page.getByTestId("inspector-headline")).toHaveText(headline!);
  await expect(page.getByTestId("inspect-steer")).toHaveAttribute("data-value", String(before.outputs["0"]));

  await page.getByTestId("whatif-reset").click();
  await expect(page.getByTestId("whatif-note")).toBeHidden();
  await expect.poll(() => drawn(page)).toEqual(before);
  await expect(page.locator('[data-testid^="net-real-"]')).toHaveCount(0);

  // A step ends it too: the picture is the real car's again.
  await slider.fill("0.2");
  await expect(page.getByTestId("whatif-note")).toBeVisible();
  await page.getByTestId("btn-step").click();
  await expect(page.getByTestId("hud-step")).toHaveText("13");
  await expect(page.getByTestId("whatif-note")).toBeHidden();
});

test("the short summary shows the what-if too, on a narrow page and in the drawer", async ({ page }) => {
  const answers = whatIfAnswers(page);
  await inspectCar5(page);
  await page.setViewportSize({ width: 1280, height: 900 }); // the All layout's views drop under 560 px
  await expect(page.getByTestId("network-compact")).toBeVisible();
  await expect(page.getByTestId("network-narrow-note")).toBeVisible();
  const steer = page.getByTestId("cnet-output-0");
  const real = await steer.getAttribute("data-value");
  await page.getByTestId("whatif-2").fill("0.2");
  await expect(page.getByTestId("whatif-note")).toBeVisible();
  await expect(steer).toHaveAttribute("data-value", String(answers[0]!.trace!.activations.at(-1)![0]));
  expect(await steer.getAttribute("data-value")).not.toBe(real);

  // the Environment page's drawer, beside the ghost car on the track
  await page.getByTestId("layout-page").click();
  await page.getByRole("link", { name: "Environment" }).click();
  const drawer = page.getByTestId("network-view-compact");
  await expect(drawer.getByTestId("whatif-note")).toBeVisible();
  await expect(drawer.getByTestId("cnet-output-0")).not.toHaveAttribute("data-value", real!);
  await page.getByTestId("btn-step").click();
  await expect(drawer.getByTestId("whatif-note")).toHaveCount(0);
});
