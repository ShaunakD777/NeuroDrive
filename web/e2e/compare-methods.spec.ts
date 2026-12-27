import { expect, test, type Page } from "@playwright/test";

import { formatShare, formatSpent } from "../src/views/experiment/compareMethods";

// "Compare methods" in the Experiment view (task 8.1, ADR-069). global-setup.ts trains a 3-unit
// random search and a 2-generation GA run, both tagged "e2e" and examined at every checkpoint; the
// newest of each is used here. The baselines in runs/ (`nd baseline`) are ticked on opening. The
// GA run is also validated (`nd validate`, limitation L5.2); the random search is not.

interface RunSummary {
  run_id: string;
  method: string;
}

async function newest(page: Page, suffix: string): Promise<string> {
  const { runs } = (await (await page.request.get("/api/runs")).json()) as { runs: RunSummary[] };
  const run = runs.find((r) => r.run_id.endsWith(suffix)); // newest first
  expect(run, `a run ending in ${suffix}`).toBeTruthy();
  return run!.run_id;
}

async function openMethods(page: Page) {
  await page.goto("/#/experiment");
  await page.getByTestId("experiment-tab-methods").click();
  await expect(page.getByTestId("compare-methods")).toBeVisible();
  await expect(page.getByTestId("runlist-group").first()).toBeVisible({ timeout: 15_000 });
}

async function tick(page: Page, runId: string) {
  await page.locator(`[data-testid="runlist-group"][data-group-id="${runId}"] input`).first().check();
}

test("compare methods: a GA run and a random search beside the baselines, on the exam", async ({ page }) => {
  const ga = await newest(page, "-ga-e2e");
  const rs = await newest(page, "-random_search-e2e");
  await openMethods(page);

  // The newest baselines are ticked for us: they show as rows and as dashed reference lines.
  const baselineRows = page.locator('[data-testid="method-row"][data-baseline="true"]');
  await expect(baselineRows.first()).toBeVisible({ timeout: 15_000 });
  const nBaselines = await baselineRows.count();
  await expect(page.getByTestId("method-reference")).toHaveCount(nBaselines);

  await tick(page, ga);
  await expect(page.locator(`[data-testid="method-row"][data-group-id="${ga}"]`)).toBeVisible();
  await tick(page, rs);
  const rsRow = page.locator(`[data-testid="method-row"][data-group-id="${rs}"]`);
  await expect(rsRow).toBeVisible();
  await expect(page.getByTestId("method-loading")).toHaveCount(0);

  // One step line and band per learner; the baselines are lines, not series.
  await expect(page.getByTestId("method-median")).toHaveCount(2 + 2); // exam chart + one per native panel
  await expect(page.getByTestId("method-chart").getByTestId("method-band")).toHaveCount(2);
  // Each method's own objective in its own panel: the GA's and random search's fitness apart.
  await expect(page.getByTestId("method-native-panel")).toHaveCount(2);
  await expect(page.getByTestId("method-native-panel").first().getByTestId("objective")).toHaveAttribute(
    "data-kind",
    "fitness",
  );

  // The table shows the server's numbers.
  const ids = await page.locator('[data-testid="method-row"]').evaluateAll((rows) =>
    rows.map((r) => r.getAttribute("data-group-id")!),
  );
  expect(ids).toContain(ga);
  const answer = await (
    await page.request.post("/api/compare", { data: { run_ids: [ga, rs], metric: "heldout_progress" } })
  ).json();
  const rsGroup = answer.groups.find((g: { group_id: string }) => g.group_id === rs);
  await expect(rsRow.locator('[data-metric="heldout_progress"]')).toContainText(
    formatShare(rsGroup.table.heldout_progress.median),
  );
  await expect(rsRow.getByTestId("method-units")).toHaveText(String(rsGroup.units[0]));

  // The exam strip: one row per group of the table, one dot per seed (a single run: one dot).
  await expect(page.getByTestId("exam-strip-row")).toHaveCount(ids.length);
  const rsStrip = page.locator(`[data-testid="exam-strip-row"][data-group-id="${rs}"]`);
  await expect(rsStrip.getByTestId("exam-strip-dot")).toHaveCount(1);
});

test("compare methods: another currency, another checkpoint rule", async ({ page }) => {
  const ga = await newest(page, "-ga-e2e");
  await openMethods(page);
  await expect(page.locator('[data-testid="method-row"][data-baseline="true"]').first()).toBeVisible({
    timeout: 15_000,
  });
  await tick(page, ga);
  const row = page.locator(`[data-testid="method-row"][data-group-id="${ga}"]`);
  await expect(row).toBeVisible();

  // The GA spends no demonstration frames: one point at 0 and a note saying why.
  await page.getByTestId("method-budget").selectOption("demo_frames");
  await expect(page.getByTestId("method-curve-notes")).toContainText("spends no demonstration frames");
  await expect(page.getByTestId("method-chart")).toContainText("against demonstration frames");

  // The checkpoint chosen on the training track is the server's choice.
  await page.getByTestId("method-selection-training").click();
  await expect(page.getByTestId("method-table")).toContainText("chosen on the training track");
  const answer = await (
    await page.request.post("/api/compare", { data: { run_ids: [ga], selection: "training" } })
  ).json();
  await expect(row.getByTestId("method-units")).toHaveText(String(answer.groups[0].units[0]));

  // Hovering the chart reads a group's median and IQR at the pointer.
  await page.getByTestId("method-budget").selectOption("env_steps");
  await expect(page.getByTestId("method-chart")).toContainText("against environment steps");
  await expect(page.getByTestId("method-loading")).toHaveCount(0); // the layout has settled
  const hit = page.getByTestId("method-chart").locator("rect.toy-hit");
  const box = (await hit.boundingBox())!;
  await hit.hover({ position: { x: box.width * 0.6, y: box.height / 2 } }); // scrolls it into view
  await expect(page.getByTestId("method-chart-hover")).toContainText("median [Q1, Q3]");
});

test("compare methods: the budget table and the selection steps (task 8.2)", async ({ page }) => {
  const ga = await newest(page, "-ga-e2e");
  await openMethods(page);
  await expect(page.locator('[data-testid="budget-row"][data-baseline="true"]').first()).toBeVisible({
    timeout: 15_000,
  });
  await tick(page, ga);
  const row = page.locator(`[data-testid="budget-row"][data-group-id="${ga}"]`);
  await expect(row).toBeVisible();
  await expect(page.getByTestId("method-loading")).toHaveCount(0);
  const table = page.getByTestId("budget-table");

  // Last checkpoint: the whole run's spending, "none" for what the GA never spends, no selection.
  const last = await (await page.request.post("/api/compare", { data: { run_ids: [ga] } })).json();
  const spent = last.groups[0].budget.run;
  await expect(row.locator('[data-currency="env_steps"]')).toContainText(formatSpent(spent.env_steps.median, "env_steps"));
  await expect(row.locator('[data-currency="demo_frames"]')).toHaveText("none");
  await expect(row.locator('[data-currency="teacher_queries"]')).toHaveText("none");
  await expect(row.locator('[data-currency="unit"]')).toContainText(String(spent.unit.median));
  await expect(table.locator('[data-currency="selection_steps"]')).toHaveCount(0);

  // Chosen on the training track: the column of selection steps, the server's number; a baseline
  // has nothing to choose from.
  await page.getByTestId("method-selection-training").click();
  await expect(table).toContainText("Selection steps");
  const chosen = await (
    await page.request.post("/api/compare", { data: { run_ids: [ga], selection: "training" } })
  ).json();
  const steps = chosen.groups[0].budget.selection_steps.median;
  expect(steps).toBeGreaterThan(0);
  await expect(row.locator('[data-currency="selection_steps"]')).toContainText(formatSpent(steps, "env_steps"));
  const baseline = page.locator('[data-testid="budget-row"][data-baseline="true"]').first();
  await expect(baseline.locator('[data-currency="selection_steps"]')).toHaveText("—");
});

test("compare methods: the checkpoint chosen on validation roads (limitation L5.2)", async ({ page }) => {
  const ga = await newest(page, "-ga-e2e");
  const rs = await newest(page, "-random_search-e2e");
  await openMethods(page);
  await expect(page.locator('[data-testid="method-row"][data-baseline="true"]').first()).toBeVisible({
    timeout: 15_000,
  });
  await tick(page, ga);
  const row = page.locator(`[data-testid="method-row"][data-group-id="${ga}"]`);
  await expect(row).toBeVisible();

  // The validated GA run: the server's pick, named in the caption, with its selection steps.
  await page.getByTestId("method-selection-validation").click();
  await expect(page.getByTestId("method-table")).toContainText("chosen on the validation roads");
  const answer = await (
    await page.request.post("/api/compare", { data: { run_ids: [ga], selection: "validation" } })
  ).json();
  await expect(row.getByTestId("method-units")).toHaveText(String(answer.groups[0].units[0]));
  await expect(page.getByTestId("budget-table")).toContainText("validation-road drives");
  const steps = answer.groups[0].budget.selection_steps.median;
  expect(steps).toBeGreaterThan(0);
  const budgetRow = page.locator(`[data-testid="budget-row"][data-group-id="${ga}"]`);
  await expect(budgetRow.locator('[data-currency="selection_steps"]')).toContainText(
    formatSpent(steps, "env_steps"),
  );

  // A run nobody validated: the server refuses and the page says which command makes the drives.
  await tick(page, rs);
  await expect(page.getByText(`nd validate --run ${rs}`)).toBeVisible({ timeout: 15_000 });
});

test("compare methods: the same chances for every method (limitation L8.2)", async ({ page }) => {
  const ga = await newest(page, "-ga-e2e");
  await openMethods(page);
  await tick(page, ga);
  const row = page.locator(`[data-testid="method-row"][data-group-id="${ga}"]`);
  await expect(row).toBeVisible();
  await page.getByTestId("method-selection-training").click();
  const every = await (
    await page.request.post("/api/compare", { data: { run_ids: [ga], selection: "training" } })
  ).json();
  await expect(row.getByTestId("method-chances")).toHaveText(`${every.groups[0].chances[0]} chances`);

  // The equal schedule leaves unit 0 out: one chance fewer for this 2-generation run.
  await page.getByTestId("method-schedule-equal").click();
  await expect(page.getByTestId("method-table")).toContainText("the same 10 chances for every method");
  const equal = await (
    await page.request.post("/api/compare", { data: { run_ids: [ga], selection: "training", schedule: "equal" } })
  ).json();
  expect(equal.groups[0].chances[0]).toBe(every.groups[0].chances[0] - 1);
  await expect(row.getByTestId("method-chances")).toHaveText(`${equal.groups[0].chances[0]} chances`);
  await expect(row.getByTestId("method-units")).toHaveText(String(equal.groups[0].units[0]));
});

test("compare methods: a study by arm, with intervals and differences (limitation L8.3)", async ({ page }) => {
  // global-setup.ts makes study E2E: two random-search arms (e2estudya, e2estudyb), seeds 0-1.
  await openMethods(page);
  const answer = page.waitForResponse(
    (r) => r.url().endsWith("/api/compare") && r.request().postDataJSON()?.group_by === "arm",
  );
  await page.getByTestId("method-study").selectOption("E2E");
  const data = await (await answer).json();
  expect(data.group_by).toBe("arm");
  const ids = data.groups.map((g: { group_id: string }) => g.group_id).sort();
  expect(ids).toEqual(["E2E/random_search/e2estudya", "E2E/random_search/e2estudyb"]);
  await expect(page.getByTestId("method-group-arm")).toHaveAttribute("aria-pressed", "true");

  const rows = page.locator('[data-testid="method-row"]');
  await expect(rows).toHaveCount(2); // the study's runs replace the ticked baselines
  for (const g of data.groups) {
    const row = page.locator(`[data-testid="method-row"][data-group-id="${g.group_id}"]`);
    const ci = g.ci[data.metric];
    await expect(row.getByTestId("method-ci")).toHaveText(`95 % [${formatShare(ci.low)}, ${formatShare(ci.high)}]`);
  }
  const reference = page.locator(`[data-testid="method-row"][data-group-id="${data.reference}"]`);
  await expect(reference.getByTestId("method-difference")).toHaveAttribute("data-reference", "true");
  const [d] = data.differences;
  const other = page.locator(`[data-testid="method-row"][data-group-id="${d.group_id}"]`);
  await expect(other.getByTestId("method-difference")).toContainText(d.clear ? "clear" : "not clear");

  // Choosing the other arm as the reference flips the sign of the difference.
  const flipped = page.waitForResponse(
    (r) => r.url().endsWith("/api/compare") && r.request().postDataJSON()?.reference === d.group_id,
  );
  await page.getByTestId("method-difference-reference").selectOption(d.group_id);
  const again = await (await flipped).json();
  expect(again.reference).toBe(d.group_id);
  expect(again.differences[0].estimate).toBeCloseTo(-d.estimate, 12);
  await expect(other.getByTestId("method-difference")).toHaveAttribute("data-reference", "true");
});

test("compare methods: a hybrid counts its first stage (limitation L11.5)", async ({ page }) => {
  // global-setup.ts fine-tunes the "e2e" clone with 3 PPO updates (tag "e2efine").
  const hybrid = await newest(page, "-ppo-e2efine");
  await openMethods(page);
  await tick(page, hybrid);
  const row = page.locator(`[data-testid="budget-row"][data-group-id="${hybrid}"]`);
  const first = page.locator(`[data-testid="budget-first-stage-row"][data-group-id="${hybrid}"]`);
  await expect(row).toBeVisible({ timeout: 15_000 });
  await expect(page.getByTestId("method-loading")).toHaveCount(0);

  // Both stages by default: the clone's frames are in the PPO run's budget, and on their own line.
  const both = await (await page.request.post("/api/compare", { data: { run_ids: [hybrid] } })).json();
  expect(both.stages).toBe("both");
  const cost = both.groups[0].budget.first_stage;
  expect(cost.runs).toBe(1);
  expect(cost.demo_frames.median).toBeGreaterThan(0);
  expect(both.groups[0].budget.run.demo_frames.median).toBe(cost.demo_frames.median);
  await expect(row.locator('[data-currency="demo_frames"]')).toContainText(formatSpent(cost.demo_frames.median, "demo_frames"));
  await expect(first).toContainText("first stage, included above");
  await expect(first.locator('[data-currency="demo_frames"]')).toContainText(formatSpent(cost.demo_frames.median, "demo_frames"));
  await expect(first.locator('[data-currency="wall_clock"]')).toHaveText("not recorded");
  await expect(page.getByTestId("budget-table")).toContainText("a hybrid counts both stages");

  // Second stage only: PPO read no frames; the first stage's line stays, not included.
  await page.getByTestId("method-stages-second").click();
  await expect(first).toContainText("first stage, not included");
  await expect(row.locator('[data-currency="demo_frames"]')).toHaveText("none");
  await expect(page.getByTestId("budget-table")).toContainText("a hybrid shows its second stage only");
});
