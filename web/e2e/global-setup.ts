import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

// Before the browser tests: make sure the toy lab has runs to show (task 3.8). Two small toy runs
// tagged "e2e" are trained with `nd train` (task 4.6b) into the repository's runs/ folder
// (git-ignored) unless completed ones are already there; training is seeded, so an existing run
// holds exactly the same numbers.

const repoRoot = fileURLToPath(new URL("../../", import.meta.url));
const runsDir = join(repoRoot, "runs");

export const E2E_RUNS = [
  { task: "sine", args: ["--epochs", "300"] },
  { task: "xor", args: ["--epochs", "1000"] },
];

function hasCompletedRun(task: string): boolean {
  if (!existsSync(runsDir)) return false;
  return readdirSync(runsDir)
    .filter((name) => name.endsWith(`-toy_${task}-e2e`))
    .some((name) => {
      const meta = join(runsDir, name, "meta.json");
      return existsSync(meta) && JSON.parse(readFileSync(meta, "utf8")).status === "completed";
    });
}

// Two 5-seed sweeps for the "Compare runs" tab (task 4.7b): sine for 100 epochs (tag "e2esweep"),
// and the validation example config for 50 epochs (tag "e2eval"), whose runs have a validation loss.
export const E2E_SWEEPS = [
  { config: "configs/toy_sine.yaml", tag: "e2esweep", seeds: 5, epochs: 100 },
  { config: "configs/toy_sine_val.yaml", tag: "e2eval", seeds: 5, epochs: 50 },
];

function hasCompletedSweep(tag: string, seeds: number): boolean {
  if (!existsSync(runsDir)) return false;
  const counts = new Map<string, number>();
  for (const name of readdirSync(runsDir)) {
    if (!new RegExp(`-toy_sine-${tag}-s\\d+$`).test(name)) continue;
    const meta = join(runsDir, name, "meta.json");
    if (!existsSync(meta)) continue;
    const m = JSON.parse(readFileSync(meta, "utf8"));
    if (m.status === "completed" && m.sweep) counts.set(m.sweep, (counts.get(m.sweep) ?? 0) + 1);
  }
  return [...counts.values()].some((n) => n === seeds);
}

// A small random-search run for the run timeline (task 5.9): 3 units, exams on, so it has several
// examined checkpoints (0, 1, 2, 3 and any unit with a new best).
export const E2E_SEARCH_TAG = "e2e";

function hasCompletedSearch(): boolean {
  if (!existsSync(runsDir)) return false;
  return readdirSync(runsDir)
    .filter((name) => name.endsWith(`-random_search-${E2E_SEARCH_TAG}`))
    .some((name) => {
      const meta = join(runsDir, name, "meta.json");
      return existsSync(meta) && JSON.parse(readFileSync(meta, "utf8")).status === "completed";
    });
}

// A 2-generation GA run of the shipped config for population mode (task 7.6): its generations are
// saved (extra/generations/), so generation 2 can race with generation 1's champion as the ghost.
export const E2E_GA_TAG = "e2e";

function hasCompletedGA(): boolean {
  if (!existsSync(runsDir)) return false;
  return readdirSync(runsDir)
    .filter((name) => name.endsWith(`-ga-${E2E_GA_TAG}`))
    .some((name) => {
      const meta = join(runsDir, name, "meta.json");
      const saved = join(runsDir, name, "extra", "generations", "unit_2.npz");
      // since the 7.7 follow-up (ADR-059) each generation also holds every drive from every start
      // (an .npz is an uncompressed zip, so its array names are plain text in the file)
      const perStart = existsSync(saved) && readFileSync(saved).includes("start_fitness.npy");
      // since task 7.8 (ADR-060) every generation's lineage too
      const lineage = existsSync(join(runsDir, name, "extra", "lineage.jsonl"));
      return existsSync(meta) && perStart && lineage && JSON.parse(readFileSync(meta, "utf8")).status === "completed";
    });
}

// A 1-generation GA run of configs/ga_roads.yaml (the 10 training roads) for racing a generation
// trained on several roads (limitation L5.1d, about 40 s): start k drives road k mod 10.
export const E2E_ROADS_GA_TAG = "e2eroads";

function hasCompletedRoadsGA(): boolean {
  if (!existsSync(runsDir)) return false;
  return readdirSync(runsDir)
    .filter((name) => name.endsWith(`-ga-${E2E_ROADS_GA_TAG}`))
    .some((name) => {
      const meta = join(runsDir, name, "meta.json");
      const saved = join(runsDir, name, "extra", "generations", "unit_1.npz");
      return existsSync(meta) && existsSync(saved) && JSON.parse(readFileSync(meta, "utf8")).status === "completed";
    });
}

// A 9-generation NEAT run of the shipped config, seed 1, for the Network view of DAG networks
// (task 9B.5, about 1.5 min): its checkpoint 8 is the first champion with a hidden neuron (16) and
// checkpoint 9 has two (13 and 17), so the view has columns, skip wires and grown structure to show.
export const E2E_NEAT_TAG = "e2e";

function hasCompletedNeat(): boolean {
  if (!existsSync(runsDir)) return false;
  return readdirSync(runsDir)
    .filter((name) => name.endsWith(`-neat-${E2E_NEAT_TAG}`))
    .some((name) => {
      const meta = join(runsDir, name, "meta.json");
      const last = join(runsDir, name, "checkpoints", "unit_9.npz");
      return existsSync(meta) && existsSync(last) && JSON.parse(readFileSync(meta, "utf8")).status === "completed";
    });
}

// A 3-update PPO run of the shipped config for the RL views (task 10.8, about 30 s): its metrics hold
// σ per update and each update saves its critic (extra/critic/). Since limitation L10.1b every
// examined checkpoint also has a noisy card (noisy_exams/), so an older e2e run is trained again.
export const E2E_PPO_TAG = "e2e";

function hasCompletedPPO(): boolean {
  if (!existsSync(runsDir)) return false;
  return readdirSync(runsDir)
    .filter((name) => name.endsWith(`-ppo-${E2E_PPO_TAG}`))
    .some((name) => {
      const meta = join(runsDir, name, "meta.json");
      const critic = join(runsDir, name, "extra", "critic", "unit_3.npz");
      const noisy = join(runsDir, name, "noisy_exams", "unit_3.json");
      return (
        existsSync(meta) &&
        existsSync(critic) &&
        existsSync(noisy) &&
        JSON.parse(readFileSync(meta, "utf8")).status === "completed"
      );
    });
}

// An expert demonstration dataset for the dataset inspector (task 6.2): the exam's 10 starts on
// the training loop, no random starts (tag "e2e"), recorded into data/demos/ (git-ignored) with
// `nd demo-record` unless one is there. The expert is deterministic, so it is always the same.
// A second one for the comparator (6.2 follow-up): the same 10 starts plus 2 seeded random starts
// (tag "e2ecmp"), so the two datasets share the track and most of their bins.
// A third on the 10 training roads (tag "e2eroads", limitation L5.1b): the exam's 10 starts, one
// per road, a dataset v2 for the road picker.
export const E2E_DATASET_TAG = "e2e";
export const E2E_COMPARE_TAG = "e2ecmp";
export const E2E_ROADS_TAG = "e2eroads";
const demosDir = join(repoRoot, "data", "demos");

function hasDataset(tag: string): boolean {
  if (!existsSync(demosDir)) return false;
  return readdirSync(demosDir).some((name) => name.endsWith(`-expert-${tag}`) && existsSync(join(demosDir, name, "meta.json")));
}

// A clone and a DAgger run for the tour's stops 7 and 8 and the replay test (limitation L6.9, about
// a minute together): 3 epochs of configs/imitation.yaml and 2 rounds of configs/dagger.yaml,
// both learning from the "e2e" expert dataset above. DAgger saves the frames it collected as a
// dataset of its own (tag "e2e").
export const E2E_TEACHER_RUNS = [
  { method: "imitation", length: ["--epochs", "3"], lastUnit: 3 },
  { method: "dagger", length: ["--units", "2"], lastUnit: 2 },
];
export const E2E_TEACHER_TAG = "e2e";
const configsDir = join(repoRoot, "web", "node_modules", ".e2e-configs"); // git-ignored

function hasCompletedTeacherRun(method: string, lastUnit: number): boolean {
  if (!existsSync(runsDir)) return false;
  return readdirSync(runsDir)
    .filter((name) => name.endsWith(`-${method}-${E2E_TEACHER_TAG}`))
    .some((name) => {
      const meta = join(runsDir, name, "meta.json");
      const last = join(runsDir, name, "exams", `unit_${lastUnit}.json`);
      return existsSync(meta) && existsSync(last) && JSON.parse(readFileSync(meta, "utf8")).status === "completed";
    });
}

/**
 * A copy of a shipped config that learns from the "e2e" dataset: `nd train` has no option for the
 * dataset, and a file of its own in configs/ would be offered in the Training tab.
 */
function configOnTestDataset(method: string): string {
  const shipped = readFileSync(join(repoRoot, "configs", `${method}.yaml`), "utf8");
  const line = /^( *dataset:) \S+/m;
  if (!line.test(shipped)) throw new Error(`configs/${method}.yaml names no dataset`);
  mkdirSync(configsDir, { recursive: true });
  const path = join(configsDir, `${method}.yaml`);
  writeFileSync(path, shipped.replace(line, `$1 expert-${E2E_DATASET_TAG}`));
  return path;
}

// A hybrid for Compare methods' first stage (limitation L11.5, about 20 s): 3 PPO updates of
// configs/ppo_finetune.yaml from the "e2e" clone above, so its meta.json holds the clone's cost.
export const E2E_FINETUNE_TAG = "e2efine";

function hasCompletedFinetune(): boolean {
  if (!existsSync(runsDir)) return false;
  return readdirSync(runsDir)
    .filter((name) => name.endsWith(`-ppo-${E2E_FINETUNE_TAG}`))
    .some((name) => {
      const meta = join(runsDir, name, "meta.json");
      if (!existsSync(meta)) return false;
      const m = JSON.parse(readFileSync(meta, "utf8"));
      return m.status === "completed" && m.pretrained?.method === "imitation";
    });
}

// A tiny study for Compare methods' study grouping (limitation L8.3): two random-search arms,
// tags e2estudya and e2estudyb, seeds 0-1, 2 units each, all four runs tagged with study E2E.
export const E2E_STUDY = "E2E";
export const E2E_STUDY_TAGS = ["e2estudya", "e2estudyb"] as const;

function hasCompletedStudyArm(tag: string): boolean {
  if (!existsSync(runsDir)) return false;
  const done = readdirSync(runsDir)
    .filter((name) => /-random_search-e2estudy[ab]-s[01]$/.test(name) && name.includes(`-${tag}-s`))
    .filter((name) => {
      const meta = join(runsDir, name, "meta.json");
      if (!existsSync(meta)) return false;
      const m = JSON.parse(readFileSync(meta, "utf8"));
      return m.status === "completed" && m.study === E2E_STUDY;
    });
  return new Set(done.map((name) => name.slice(-3))).size === 2;
}

export default function globalSetup(): void {
  for (const [tag, randomStarts, roads] of [
    [E2E_DATASET_TAG, "0", []],
    [E2E_COMPARE_TAG, "2", []],
    [E2E_ROADS_TAG, "0", ["--tracks", "training"]],
  ] as const) {
    if (hasDataset(tag)) continue;
    execFileSync(
      "uv",
      ["run", "python", "-m", "neurodrive", "demo-record", "--teacher", "expert", ...roads, "--random-starts", randomStarts, "--seed", "1", "--tag", tag],
      { cwd: repoRoot, stdio: "inherit" },
    );
  }
  if (!hasCompletedSearch()) {
    execFileSync(
      "uv",
      ["run", "python", "-m", "neurodrive", "train", "--config", "configs/random_search.yaml", "--units", "3", "--tag", E2E_SEARCH_TAG],
      { cwd: repoRoot, stdio: "inherit" },
    );
  }
  if (!hasCompletedGA()) {
    execFileSync(
      "uv",
      ["run", "python", "-m", "neurodrive", "train", "--config", "configs/ga.yaml", "--units", "2", "--tag", E2E_GA_TAG],
      { cwd: repoRoot, stdio: "inherit" },
    );
  }
  if (!hasCompletedRoadsGA()) {
    execFileSync(
      "uv",
      ["run", "python", "-m", "neurodrive", "train", "--config", "configs/ga_roads.yaml", "--units", "1", "--tag", E2E_ROADS_GA_TAG],
      { cwd: repoRoot, stdio: "inherit" },
    );
  }
  // The validation rule in Compare methods (limitation L5.2) needs the GA run's validation drives:
  // `nd validate` drives its examined checkpoints on the 8 validation roads (about 20 s the first
  // time; units already done are skipped). The random-search run is left unvalidated on purpose.
  const gaRuns = readdirSync(runsDir).filter((name) => name.endsWith(`-ga-${E2E_GA_TAG}`)).sort();
  execFileSync("uv", ["run", "python", "-m", "neurodrive", "validate", "--run", join(runsDir, gaRuns[gaRuns.length - 1])], {
    cwd: repoRoot,
    stdio: "inherit",
  });
  if (!hasCompletedNeat()) {
    execFileSync(
      "uv",
      ["run", "python", "-m", "neurodrive", "train", "--config", "configs/neat.yaml", "--units", "9", "--seed", "1", "--tag", E2E_NEAT_TAG],
      { cwd: repoRoot, stdio: "inherit" },
    );
  }
  if (!hasCompletedPPO()) {
    execFileSync(
      "uv",
      ["run", "python", "-m", "neurodrive", "train", "--config", "configs/ppo.yaml", "--units", "3", "--tag", E2E_PPO_TAG],
      { cwd: repoRoot, stdio: "inherit" },
    );
  }
  for (const tag of E2E_STUDY_TAGS) {
    if (hasCompletedStudyArm(tag)) continue;
    execFileSync(
      "uv",
      ["run", "python", "-m", "neurodrive", "sweep", "--config", "configs/random_search.yaml", "--seeds", "0-1", "--units", "2", "--tag", tag, "--study", E2E_STUDY],
      { cwd: repoRoot, stdio: "inherit" },
    );
  }
  for (const { method, length, lastUnit } of E2E_TEACHER_RUNS) {
    if (hasCompletedTeacherRun(method, lastUnit)) continue;
    execFileSync(
      "uv",
      ["run", "python", "-m", "neurodrive", "train", "--config", configOnTestDataset(method), ...length, "--tag", E2E_TEACHER_TAG],
      { cwd: repoRoot, stdio: "inherit" },
    );
  }
  if (!hasCompletedFinetune()) {
    execFileSync(
      "uv",
      [
        "run", "python", "-m", "neurodrive", "train", "--config", "configs/ppo_finetune.yaml",
        "--pretrained", `imitation-${E2E_TEACHER_TAG}`, "--units", "3", "--tag", E2E_FINETUNE_TAG,
      ],
      { cwd: repoRoot, stdio: "inherit" },
    );
  }
  for (const { task, args } of E2E_RUNS) {
    if (hasCompletedRun(task)) continue;
    execFileSync(
      "uv",
      ["run", "python", "-m", "neurodrive", "train", "--config", `configs/toy_${task}.yaml`, "--tag", "e2e", ...args],
      { cwd: repoRoot, stdio: "inherit" },
    );
  }
  for (const { config, tag, seeds, epochs } of E2E_SWEEPS) {
    if (hasCompletedSweep(tag, seeds)) continue;
    execFileSync(
      "uv",
      ["run", "python", "-m", "neurodrive", "sweep", "--config", config, "--seeds", `0-${seeds - 1}`, "--tag", tag, "--epochs", String(epochs)],
      { cwd: repoRoot, stdio: "inherit" },
    );
  }
}
