import { expect, test, type Page } from "@playwright/test";

import { driveLoaded, readAll, whatIfAnswers } from "./helpers";

// The Network view of NEAT (DAG) networks (task 9B.5, ADR-081). global-setup.ts trains a
// 9-generation NEAT run of the shipped config with seed 1 (tag "e2e"): its checkpoints 0-5 are
// the minimal 7 → 2 network, checkpoint 8 the first with a hidden neuron (16), checkpoint 9 has
// two (13 and 17). The All layout in a 1920 px window gives the Network view about 620 px, room
// for the full diagram (ADR-066), as in timeline.spec.ts.
test.use({ viewport: { width: 1920, height: 1080 } });

interface RunSummary {
  run_id: string;
  status: string;
}

async function neatRun(page: Page): Promise<{ runId: string; units: number[] }> {
  const { runs } = (await (await page.request.get("/api/runs")).json()) as { runs: RunSummary[] };
  const found = [];
  for (const r of runs.filter((r) => r.run_id.endsWith("-neat-e2e") && r.status === "completed")) {
    const { units } = await (await page.request.get(`/api/runs/${r.run_id}/checkpoints`)).json();
    if (units.includes(9)) found.push({ runId: r.run_id, units: units as number[] });
  }
  expect(found.length, "an e2e NEAT run with checkpoint 9").toBeGreaterThan(0);
  return found[found.length - 1]!;
}

async function openAt(page: Page, runId: string, units: number[], unit: number) {
  await page.goto("/#/experiment");
  await page.getByRole("group", { name: "Layout" }).getByRole("button", { name: "All" }).click();
  await driveLoaded(page);
  await page.getByTestId("experiment-tab-timeline").click();
  await expect(page.getByTestId("timeline-run")).toBeEnabled({ timeout: 15_000 });
  await page.getByTestId("timeline-run").selectOption(runId);
  await expect(page.getByTestId("timeline-slider")).toBeVisible();
  await page.getByTestId("timeline-slider").fill(String(units.indexOf(unit)));
  // Moving the slider replays that checkpoint by itself (and then disables Replay), so asking
  // "is Replay enabled?" races the automatic replay. Only the newest checkpoint, where the slider
  // already stands and moving it replays nothing, needs the button.
  if (units.indexOf(unit) === units.length - 1) await page.getByTestId("timeline-replay").click();
  await expect(page.getByTestId("replay-banner")).toHaveAttribute("data-unit", String(unit));
}

test("a NEAT checkpoint is drawn by depth, with Python's values, Flow and an explanation", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  const { runId, units } = await neatRun(page);
  await openAt(page, runId, units, 9);
  await expect(page.getByText(/The Network view shows the evolved network/)).toBeVisible();

  // Three columns: the inputs, the two hidden neurons (depth 1), both outputs on the right.
  const diagram = page.getByTestId("dag-diagram");
  await expect(diagram).toBeVisible();
  await expect(diagram).toHaveAttribute("data-columns", "3");
  for (const [id, column] of [[0, 0], [6, 0], [13, 1], [17, 1], [7, 2], [8, 2]] as const)
    await expect(page.getByTestId(`dag-node-${id}`)).toHaveAttribute("data-column", String(column));
  await expect(page.locator('[data-testid^="dag-edge-"]')).toHaveCount(18);
  await expect(page.getByTestId("dag-params")).toHaveText("18 weights + 4 biases = 22 numbers");
  await expect(page.getByTestId("dag-colhead-1")).toHaveText("Depth 1 (2)");
  // the old placeholder note is gone
  await expect(page.getByTestId("dag-network-note")).toHaveCount(0);

  // The outputs drawn are the outputs Python computed: the inspector's cards say the same.
  const steer = await page.getByTestId("dag-output-0").getAttribute("data-value");
  await expect(page.getByTestId("inspect-steer")).toHaveAttribute("data-value", steer!);

  // Hovering a hidden neuron shows its numbers, named by its NEAT id.
  await page.getByTestId("dag-node-13").hover();
  await expect(page.getByTestId("dag-tip")).toContainText("Neuron 13");
  await expect(page.getByTestId("dag-readout")).toContainText("Neuron 13: z = ");

  // Flow: every wire carries Python's w × a.
  await page.getByTestId("show-flow").click();
  await expect(page.getByTestId("dag-flow-legend")).toBeVisible();
  await expect(page.locator('[data-testid^="dag-edge-"][data-carries]')).toHaveCount(18);

  // Steer explained: the wires into it, the slopes to each input, routes lit, rays coloured.
  await page.getByTestId("inspect-steer").click();
  await expect(page.getByTestId("inspector-headline")).toContainText("Steer =");
  await expect(page.locator('[data-testid^="dag-receipt-row-"]').first()).toBeVisible();
  await expect(page.locator('[data-testid^="sensitivity-"]')).toHaveCount(7);
  await expect(page.locator('[data-testid^="dag-edge-"][data-path="true"]').first()).toBeVisible();
  await expect(page.getByTestId("dag-node-7")).toHaveAttribute("data-selected", "true");
  const canvas = page.getByTestId("environment-canvas").first();
  await expect.poll(async () => ((await canvas.getAttribute("data-ray-sensitivity")) ?? "").split(",").length).toBe(5);
  // What-if works for a NEAT network too (limitation L9.6): Python's answer for a changed ray.
  await expect(page.getByTestId("whatif-panel")).toBeVisible();
  await page.getByTestId("whatif-1").fill("0.2");
  await expect(page.getByTestId("whatif-result")).toBeVisible();
  await expect(page.getByTestId("whatif-out-0")).toHaveAttribute("data-tried", /\d/);
  await page.getByTestId("whatif-reset").click();
  await expect(page.getByTestId("whatif-result")).toHaveCount(0);

  // Selecting an input lights its ray on the track, as for a layered network.
  await page.getByTestId("dag-node-2").click();
  await expect(canvas).toHaveAttribute("data-highlighted-rays", "2");

  // Driving: the values follow the frames.
  const before = await page.getByTestId("dag-input-5").getAttribute("data-value");
  await page.getByTestId("btn-play").first().click();
  await expect.poll(async () => page.getByTestId("dag-input-5").getAttribute("data-value"), { timeout: 10_000 }).not.toBe(before);
  await page.getByTestId("btn-play").first().click(); // pause again
  expect(errors).toEqual([]);
});

test("Change shows what NEAT grew since the previous checkpoint", async ({ page }) => {
  const { runId, units } = await neatRun(page);
  await openAt(page, runId, units, 8);
  const from = units[units.indexOf(8) - 1]!;
  const diff = await (await page.request.get(`/api/runs/${runId}/checkpoints/8/dag_diff?from=${from}`)).json();
  expect(diff.new_nodes).toEqual([16]);
  await expect(page.getByTestId("show-change")).toHaveAttribute("aria-pressed", "true");
  const legend = page.getByTestId("dag-change-legend");
  await expect(legend).toContainText(`since unit ${from}`);
  await expect(legend).toHaveAttribute("data-new-nodes", "1");
  await expect(page.getByTestId("dag-node-16")).toHaveAttribute("data-new", "true");
  const fresh = (diff.wire_new as boolean[]).filter(Boolean).length;
  await expect(page.locator('[data-testid^="dag-edge-"][data-new="true"]')).toHaveCount(fresh);
  await expect(page.getByTestId("dag-change-summary")).toContainText(`1 new neuron and ${fresh} new wire`);

  // Checkpoint 9 holds a different champion: neurons 13 and 17 are new, neuron 16 is not in it.
  await page.getByTestId("timeline-slider").fill(String(units.indexOf(9)));
  await expect(page.getByTestId("replay-banner")).toHaveAttribute("data-unit", "9");
  await expect(page.getByTestId("dag-change-legend")).toHaveAttribute("data-new-nodes", "2");
  await expect(page.getByTestId("dag-node-16")).toHaveCount(0);

  // The first checkpoint has nothing to compare with: the lines show the weights.
  await page.getByTestId("timeline-slider").fill("0");
  await expect(page.getByTestId("replay-banner")).toHaveAttribute("data-unit", String(units[0]));
  await expect(page.getByTestId("show-change")).toBeDisabled();
  await expect(page.getByTestId("dag-legend")).toBeVisible();
  await expect(page.getByTestId("dag-diagram")).toHaveAttribute("data-columns", "2");
});

test("the DAG diagram draws the what-if's values and wires; the rail keeps the real car", async ({ page }) => {
  // Limitation LV.3 (ADR-153), as ghost.spec.ts checks it for a layered network.
  const answers = whatIfAnswers(page);
  const { runId, units } = await neatRun(page);
  await openAt(page, runId, units, 9);
  await page.getByTestId("show-flow").click();
  await expect(page.getByTestId("dag-flow-legend")).toBeVisible();
  await page.getByTestId("inspect-steer").click();
  const drawn = async () => ({
    circles: await readAll(page, "dag-node-", "data-value"),
    inputs: await readAll(page, "dag-input-", "data-value"),
    outputs: await readAll(page, "dag-output-", "data-value"),
    lines: await readAll(page, "dag-edge-", "data-carries"),
  });
  const before = await drawn();
  expect(Object.keys(before.circles)).toHaveLength(11);
  await page.getByTestId("whatif-1").fill("0.2");
  await expect(page.getByTestId("whatif-note")).toBeVisible();
  const { values } = answers[0]!.dag_trace!;
  // The server lists the inputs' values first and its wires in the order of the network message;
  // the page names circles by node id and wires by their ends, so compare them as sorted lists.
  const sorted = (all: number[]) => all.map((v) => v + 0).sort((a, b) => a - b); // + 0: −0 counts as 0
  await expect.poll(async () => sorted(Object.values((await drawn()).lines))).toEqual(sorted(answers[0]!.dag_explain!.contributions));
  const now = await drawn();
  expect(sorted(Object.values(now.circles))).toEqual(sorted(values));
  expect(Object.values(now.inputs)).toEqual(values.slice(0, 7));
  expect(now.outputs).toEqual({ "0": now.circles["7"], "1": now.circles["8"] });
  const row = page.getByTestId("whatif-out-0");
  await expect(row).toHaveAttribute("data-tried", String(now.outputs["0"]));
  expect(now.outputs).not.toEqual(before.outputs);
  expect(await readAll(page, "dag-real-in-", "data-value")).toEqual({ "1": before.inputs["1"] });
  expect((await readAll(page, "dag-real-out-", "data-value"))["0"]).toBe(before.outputs["0"]);
  await expect(page.getByTestId("inspect-steer")).toHaveAttribute("data-value", String(before.outputs["0"]));

  await page.getByTestId("whatif-reset").click();
  await expect(page.getByTestId("whatif-note")).toBeHidden();
  await expect.poll(drawn).toEqual(before);
});

test("a narrow Network view shows the compact DAG summary", async ({ page }) => {
  const { runId, units } = await neatRun(page);
  await openAt(page, runId, units, 9);
  await expect(page.getByTestId("dag-diagram")).toBeVisible();
  await page.setViewportSize({ width: 1280, height: 900 }); // the All layout's views drop under 560 px
  await expect(page.getByTestId("dag-compact")).toBeVisible();
  await expect(page.getByTestId("network-narrow-note")).toBeVisible();
  await page.getByTestId("dag-cnet-cell-17").click();
  await expect(page.getByTestId("dag-cnet-cell-17")).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByTestId("dag-compact-readout")).toContainText("Neuron 17: z = ");
  await page.setViewportSize({ width: 1920, height: 1080 }); // the same neuron is selected in the diagram
  await expect(page.getByTestId("dag-node-17")).toHaveAttribute("data-selected", "true");
});

test("the Timeline shows a NEAT run's population, generation by generation", async ({ page }) => {
  // Limitation L9.6 (ADR-132): the GA's fitness chart and heat map for every genome of a NEAT run.
  const { runId, units } = await neatRun(page);
  await openAt(page, runId, units, 9);
  const charts = page.getByTestId("population-charts");
  await expect(charts).toHaveAttribute("data-generations", "9", { timeout: 15_000 });
  await expect(charts).toHaveAttribute("data-population", "50");
  await expect(charts.getByTestId("evolution-fitness")).toBeVisible();
});
