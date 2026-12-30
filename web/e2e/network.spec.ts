import { expect, type Page, test } from "@playwright/test";

// Step R1 (ADR-066): these tests use the All layout, whose views are about 620 px wide in a 1920 px
// window. In Playwright's default 1280 px window they would be about 412 px, where the Network view
// shows its compact summary instead of the diagram and the Environment folds its scenario fields.
test.use({ viewport: { width: 1920, height: 1080 } });

// The multilayer Network view (task 2.7). Every test starts a fresh page, which opens a fresh live
// session on the server. The random-networks driver gives every car its own [7, 16, 16, 2] network.

async function useRandomNetworks(page: Page, cars = 20) {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await page.getByTestId("select-policy").selectOption("random_networks");
  await expect(page.getByTestId("select-policy")).toHaveValue("random_networks");
  const box = page.getByTestId("input-cars");
  await box.fill(String(cars));
  await box.press("Enter");
  await expect(page.getByTestId("select-car").locator("option")).toHaveCount(cars);
  await expect(page.getByTestId("hud-step")).toHaveText("0");
}

async function goToNetwork(page: Page) {
  await page.getByRole("link", { name: "Network" }).click();
  await expect(page.getByTestId("network-diagram")).toBeVisible();
}

async function chooseLayout(page: Page, name: "Page" | "Split" | "All") {
  await page.getByRole("group", { name: "Layout" }).getByRole("button", { name }).click();
}

const nodeValues = (page: Page) =>
  page
    .locator('[data-testid^="net-node-"]')
    .evaluateAll((nodes) => nodes.map((n) => n.getAttribute("data-activation")).join(","));

test("the Network page draws the selected car's network: 4 columns, 41 neurons, 400 weights", async ({
  page,
}) => {
  await useRandomNetworks(page);
  await goToNetwork(page);

  await expect(page.getByTestId("network-view")).toBeVisible();
  await expect(page.locator('[data-testid^="net-node-"]')).toHaveCount(7 + 16 + 16 + 2);
  await expect(page.locator('[data-testid^="net-edge-"]')).toHaveCount(7 * 16 + 16 * 16 + 16 * 2);
  for (const title of ["Inputs (7)", "Hidden 1 (16)", "Hidden 2 (16)", "Outputs (2)"]) {
    await expect(page.getByTestId("network-diagram").getByText(title)).toBeVisible();
  }
  await expect(page.getByText("The network of car 1")).toBeVisible();
  await expect(page.getByText("7 → 16 → 16 → 2 neurons, 434 numbers")).toBeVisible();
  await expect(page.getByTestId("network-legend")).toContainText("positive weight");
  await expect(page.getByTestId("network-legend")).toContainText("negative weight");
});

test("the page says which seed a random network was drawn from, also when none was chosen", async ({ page }) => {
  // limitation LV.2: the browser writes the sentence, so the weights themselves must agree with it
  await useRandomNetworks(page);
  await chooseLayout(page, "All"); // the seed's field and the diagram side by side
  const banner = page.getByTestId("random-banner");
  const says = (car: number, seed: number) => `Car ${car} = a random network: its weights were drawn from seed ${seed} and never trained.`;
  const weights = () =>
    page.locator('[data-testid^="net-edge-0-"]').evaluateAll((lines) => lines.map((l) => l.getAttribute("data-weight")).join(","));

  await expect(page.getByTestId("check-random-start")).not.toBeChecked();
  await expect(banner).toHaveText(says(1, 0));
  const car1 = await weights();
  await page.getByTestId("network-view").getByTestId("car-pick").selectOption("4");
  await expect(banner).toHaveText(says(5, 0));
  await expect(page.getByText("The network of car 5")).toBeVisible();
  await expect.poll(weights).not.toBe(car1);
  const unseeded = await weights();

  const seed = page.getByTestId("input-seed");
  const chooseSeed = async (n: number) => {
    await seed.fill(String(n));
    await seed.press("Enter");
    await expect(banner).toHaveText(says(1, n)); // a load selects car 1 again
    await page.getByTestId("network-view").getByTestId("car-pick").selectOption("4");
    await expect(banner).toHaveText(says(5, n));
    await expect(page.getByText("The network of car 5")).toBeVisible();
  };
  await page.getByTestId("check-random-start").click();
  await expect(seed).toBeVisible();
  await chooseSeed(7);
  await expect.poll(weights).not.toBe(unseeded);
  await chooseSeed(0); // the same networks as without a seed
  await expect.poll(weights).toBe(unseeded);

  // only this driver's networks are random
  await page.getByTestId("select-policy").selectOption("neuron");
  await expect(page.getByTestId("select-policy")).toHaveValue("neuron");
  await expect(banner).toHaveCount(0);
});

test("weights are drawn with a sign colour and a thickness that grows with the size", async ({
  page,
}) => {
  await useRandomNetworks(page);
  await goToNetwork(page);
  const edges = await page.locator('[data-testid^="net-edge-"]').evaluateAll((lines) =>
    lines.map((line) => ({
      weight: Number(line.getAttribute("data-weight")),
      width: Number(line.getAttribute("stroke-width")),
      sign: line.classList.contains("net-edge-neg") ? "neg" : "pos",
    })),
  );
  expect(edges.some((e) => e.weight > 0) && edges.some((e) => e.weight < 0)).toBe(true);
  for (const e of edges) expect(e.sign).toBe(e.weight < 0 ? "neg" : "pos");
  const biggest = edges.reduce((a, b) => (Math.abs(a.weight) > Math.abs(b.weight) ? a : b));
  const smallest = edges.reduce((a, b) => (Math.abs(a.weight) < Math.abs(b.weight) ? a : b));
  expect(biggest.width).toBeGreaterThan(smallest.width);
});

test("the input nodes show the same numbers as the Environment view's rays", async ({ page }) => {
  await useRandomNetworks(page);
  await chooseLayout(page, "All"); // Environment and Network side by side
  await expect(page.getByTestId("network-diagram").first()).toBeVisible();
  await page.getByTestId("select-car").selectOption("4");
  await expect(page.getByText("The network of car 5").first()).toBeVisible();
  for (let i = 0; i < 6; i++) await page.getByTestId("btn-step").click();
  await expect(page.getByTestId("hud-step")).toHaveText("6");

  const read = async (testId: string) =>
    Number(await page.getByTestId(testId).first().getAttribute("data-value"));
  for (const k of [0, 1, 2, 3, 4]) {
    const metres = await read(`ray-${k}`);
    const input = await read(`net-input-${k}`);
    expect(input).toBeCloseTo(metres / 50, 2); // the rays are metres, the inputs metres / 50
  }
});

test("the activations update as the car drives", async ({ page }) => {
  await useRandomNetworks(page);
  await chooseLayout(page, "All");
  await page.getByTestId("select-car").selectOption("4"); // a seed-0 brain that moves
  await expect(page.getByText("The network of car 5").first()).toBeVisible();
  const before = await nodeValues(page);
  for (let i = 0; i < 8; i++) await page.getByTestId("btn-step").click();
  await expect(page.getByTestId("hud-step")).toHaveText("8");
  await expect.poll(() => nodeValues(page)).not.toBe(before);
});

test("choosing another car shows that car's own network", async ({ page }) => {
  await useRandomNetworks(page);
  await chooseLayout(page, "All");
  await expect(page.getByTestId("network-diagram").first()).toBeVisible();
  const weight = () => page.getByTestId("net-edge-0-0-0").first().getAttribute("data-weight");
  const first = await weight();
  await page.getByTestId("select-car").selectOption("7");
  await expect(page.getByText("The network of car 8").first()).toBeVisible();
  await expect.poll(weight).not.toBe(first);
  await page.getByTestId("select-car").selectOption("0");
  await expect(page.getByText("The network of car 1").first()).toBeVisible();
  await expect.poll(weight).toBe(first); // car 1's weights again, exactly
});

test("hovering a circle or a line shows its exact values", async ({ page }) => {
  await useRandomNetworks(page);
  await goToNetwork(page);
  const readout = page.getByTestId("network-readout");
  await expect(readout).toContainText("Hover over a circle or a line");
  await expect(readout).toContainText("click to keep it selected");

  await page.getByTestId("net-node-3-0").hover();
  await expect(readout).toContainText("Steer: z = ");
  await expect(readout).toContainText("tanh(z) = ");

  await page.getByTestId("net-node-0-5").hover();
  await expect(readout).toContainText("Speed: value ");

  // A line: its description holds the exact weight (4 decimals) and the two neurons it joins.
  const edge = page.getByTestId("net-edge-2-3-1"); // Hidden 2, neuron 4 -> Throttle
  const weight = Number(await edge.getAttribute("data-weight"));
  const hit = page.getByTestId("net-hit-2-3-1"); // the wider, invisible line that takes the pointer
  const text = (await hit.getAttribute("aria-label")) ?? ""; // the floating card replaced <title> (step N1)
  expect(text).toContain("Hidden 2, neuron 4 → Throttle: weight ");
  expect(text).toContain(`${weight < 0 ? "−" : ""}${Math.abs(weight).toFixed(4)}`);
  await hit.dispatchEvent("mouseover");
  await expect(readout).toContainText("Hidden 2, neuron 4 → Throttle: weight ");
});

test("the compact network in the Environment page's drawer is a readable summary", async ({
  page,
}) => {
  await useRandomNetworks(page);
  const compact = page.getByTestId("network-view-compact");
  await expect(compact).toBeVisible();
  await expect(compact.locator('[data-testid^="cnet-input-"]')).toHaveCount(7);
  await expect(compact.locator('[data-testid^="cnet-cell-"]')).toHaveCount(32);
  await expect(compact.locator('[data-testid^="cnet-output-"]')).toHaveCount(2);
  await expect(compact.getByTestId("cnet-input-0")).toContainText("Ray +60°");
  await expect(compact.getByTestId("cnet-input-6")).toContainText("Heading error");
  await expect(compact.getByTestId("cnet-output-0")).toContainText("Steer");
  await expect(compact.getByTestId("cnet-output-1")).toContainText("Throttle");
  // the output rows say what the numbers mean
  await expect(compact.getByTestId("cnet-output-1")).toContainText(
    /full throttle|accelerating|coasting|braking/,
  );
  await expect(compact.getByTestId("car-pick")).toHaveValue("0");
  await expect(compact.getByTestId("car-label")).toHaveText("of 20");
  await compact.getByTestId("cnet-open-full").click();
  await expect(page).toHaveURL(/#\/network$/);
  await expect(page.getByTestId("network-diagram")).toBeVisible();
});

test("the drawer's network follows every second frame while driving, exactly when paused, without gliding bars", async ({
  page,
}) => {
  // Limitation L12.13: the drawer's network is rebuilt 15 times a second, not 30, and its bars jump
  // to each value (a 90 ms glide never ended at that rate and kept the browser laying out the page).
  await useRandomNetworks(page);
  await page.getByTestId("select-car").selectOption("15"); // the seed-0 brain that drives longest: 287 steps
  const compact = page.getByTestId("network-view-compact");
  await expect(compact.getByTestId("car-pick")).toHaveValue("15"); // car 16's network is drawn
  await expect(compact.getByTestId("cnet-input-0")).toBeVisible();
  // The property, not the duration: these tests ask for reduced motion, which shortens every
  // transition to 0.001 ms anyway; elsewhere the bars glide over `left, width`. Polled: a bar
  // replaced while it is read (a late re-render) reads as "".
  const glide = () =>
    compact
      .locator(".vbar-fill")
      .first()
      .evaluate((bar) => getComputedStyle(bar).transitionProperty);
  await expect.poll(glide).toBe("none");

  // Note the times of the drawer's updates (a batch of attribute changes) and of the HUD's steps while driving.
  await page.evaluate(() => {
    const w = window as unknown as { drawer: number[]; hud: number[] };
    w.drawer = [];
    w.hud = [];
    // The view's root stays mounted; the summary inside it is replaced while a car's network loads.
    const drawer = document.querySelector('[data-testid="network-view-compact"]')!;
    new MutationObserver(() => w.drawer.push(performance.now())).observe(drawer, { attributes: true, subtree: true, attributeFilter: ["data-value", "data-activation"] });
    // The stage's box: the panel in it is another one while driving (limitation LV.8).
    const stage = document.querySelector(".env-stage")!;
    new MutationObserver(() => w.hud.push(performance.now())).observe(stage, { attributes: true, subtree: true, attributeFilter: ["data-step"] });
  });
  await page.getByTestId("btn-play").first().click();
  // Until enough frames came, however long that takes: a busy machine sends fewer a second.
  await expect.poll(() => page.evaluate(() => (window as unknown as { hud: number[] }).hud.length), { timeout: 30_000 }).toBeGreaterThan(50);
  await page.getByTestId("btn-play").first().click(); // now "Pause"
  await expect(page.getByTestId("btn-play").first()).toHaveText("Play");
  const { drawer, hud } = await page.evaluate(() => {
    const w = window as unknown as { drawer: number[]; hud: number[] };
    return { drawer: w.drawer, hud: w.hud };
  });
  expect(drawer.length).toBeGreaterThan(hud.length * 0.3); // it does follow...
  // ...but not every frame: its updates are at least 60 ms apart (`DRAWER_MS`), which at 30 frames a second is
  // every second frame. When frames come further apart than that, it rightly follows each. The median, because
  // a pause updates it at once and drawing may shift one update by some milliseconds.
  const waits = drawer.slice(1).map((time, k) => time - drawer[k]).sort((a, b) => a - b);
  expect(waits[Math.floor(waits.length / 2)]).toBeGreaterThan(50);

  // Paused, the drawer follows at once: a step shows there without waiting for the next update.
  // Every input, not one: a ray that sees nothing within 50 m stays at 1 while the car drives on.
  const value = () => compact.locator('[data-testid^="cnet-input-"]').evaluateAll((all) => all.map((x) => (x as HTMLElement).dataset.value).join(" "));
  const before = await value();
  for (let i = 0; i < 3; i++) await page.getByTestId("btn-step").first().click();
  await expect.poll(value).not.toBe(before);
});

test("the other drivers still get the Neuron view", async ({ page }) => {
  await page.goto("/#/environment");
  await expect(page.getByTestId("hud-step")).toHaveText("0");
  await page.getByTestId("select-policy").selectOption("neuron");
  await expect(page.getByTestId("select-policy")).toHaveValue("neuron");
  await page.getByRole("link", { name: "Network" }).click();
  await expect(page.getByTestId("neuron-view")).toBeVisible();
  await expect(page.getByTestId("network-diagram")).toHaveCount(0);
});

test("Flow draws what every line carries now, and an output lights its routes back to the inputs", async ({
  page,
}) => {
  // Step F1 (ADR-068): Python sends every layer's c = w × a; the browser only draws and ranks it.
  await useRandomNetworks(page);
  await page.getByTestId("select-car").selectOption("4");
  for (let i = 0; i < 6; i++) await page.getByTestId("btn-step").click();
  await expect(page.getByTestId("hud-step")).toHaveText("6");
  await goToNetwork(page);
  await expect(page.getByText("The network of car 5")).toBeVisible();

  await page.getByTestId("show-flow").click();
  await expect(page.getByTestId("network-diagram")).toHaveAttribute("data-mode", "flow");
  await expect(page.getByTestId("network-flow-legend")).toContainText("thicker = more, within its layer");

  const activations = await page.locator('[data-testid^="net-node-"]').evaluateAll((nodes) =>
    Object.fromEntries(nodes.map((n) => [n.getAttribute("data-testid")!.slice(9), Number(n.getAttribute("data-activation"))])),
  );
  const edges = await page.locator('[data-testid^="net-edge-"]').evaluateAll((lines) =>
    lines.map((line) => {
      const [layer, from, to] = line.getAttribute("data-testid")!.slice(9).split("-").map(Number);
      return {
        layer: layer!,
        from: from!,
        to: to!,
        weight: Number(line.getAttribute("data-weight")),
        carries: Number(line.getAttribute("data-carries")),
        width: Number(line.getAttribute("stroke-width")),
      };
    }),
  );
  expect(edges).toHaveLength(400);
  for (const e of edges) {
    // Python's w × a against the rounded weight and source value the page also received.
    expect(Math.abs(e.carries - e.weight * activations[`${e.layer}-${e.from}`]!)).toBeLessThan(5e-4);
  }
  for (const layer of [0, 1, 2]) {
    const widths = edges.filter((e) => e.layer === layer).map((e) => e.width);
    expect(Math.max(...widths)).toBeCloseTo(4.7, 6); // each layer's largest flow is drawn full width
  }

  await page.getByTestId("inspect-steer").click();
  await expect(page.getByTestId("network-flow-legend")).toContainText("strongest routes from the inputs to Steer");
  const lit = await page.locator('[data-testid^="net-edge-"][data-path="true"]').evaluateAll((lines) =>
    lines.map((line) => Number(line.getAttribute("data-testid")!.slice(9).split("-")[0])),
  );
  expect(lit.filter((l) => l === 2)).toHaveLength(4); // the 4 strongest into Steer
  expect(lit.filter((l) => l === 1)).toHaveLength(8); // 2 into each of those
  expect(lit.filter((l) => l === 0).length).toBeGreaterThan(0); // and on to the inputs
});
