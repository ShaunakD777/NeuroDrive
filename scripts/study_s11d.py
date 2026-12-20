"""Study S11d: do smoothness and steering reversals tell the same story?

Run from the repository root:

    uv run python scripts/study_s11d.py --drive --workers 11       # the exams again, then analyse
    uv run python scripts/study_s11d.py                             # only analyse
    uv run --with matplotlib python scripts/study_s11d.py --only-figures

Design and predictions: the L5.4 Brief and docs/studies/S11d.md, written before any S11d drive
(ADR-113). Nothing is trained. S11's 130 networks (13 methods x seeds 20-29), each at the
checkpoint S11b's validation rule picked, take the Driving Exam again; so do the three scripted
experts, for reference. Every card must equal the stored one, so the new number describes the
same drives.

**Two numbers per drive.** Smoothness (exam v1): the mean of |s_t - s_(t-1)|, s_t the steering of
step t. Reversal rate r (``metrics.reversal_rates``): how often per second the steering came back
by at least the gap g = 0.05 from its furthest point. A network's value is the median of its 10
drives on the training loop; the 40 held-out drives are pooled beside it, without a verdict.

**Tied**: two networks whose smoothness differs by at most 5 % of the larger. **Differ on
reversals**: the higher rate is at least twice the lower and at least 0.5 per second above it.
Example: smoothness 0.0100 and 0.0097 tie (3 %); rates 0.4 and 1.1 differ (2.75 times, +0.7);
rates 0.4 and 0.8 do not (+0.4 only).

Numbers go to docs/studies/S11d_results.json (the same bytes on every analysis of the same
drives), the picture to docs/studies/figures/S11d_reversals.png.
"""

import os

# One thread per process: the drives go side by side, one per core. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from datetime import datetime  # noqa: E402
from functools import cache  # noqa: E402
from itertools import combinations  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.core.nn.dag import DagNetwork  # noqa: E402
from neurodrive.env.experts import EXPERTS, make_expert  # noqa: E402
from neurodrive.env.policies import network_policy  # noqa: E402
from neurodrive.env.sensors import OBSERVATION_NAMES  # noqa: E402
from neurodrive.env.track import Track  # noqa: E402
from neurodrive.experiment.exam import (  # noqa: E402
    DEFAULT_TRACKS_DIR,
    EXAM_V1,
    TRAINING_TRACK,
    exam_track,
    run_exam,
)
from neurodrive.experiment.metrics import (  # noqa: E402
    REVERSAL_GAP,
    reversal_rates,
    reversal_steps,
)
from neurodrive.experiment.store import RunStore  # noqa: E402
from neurodrive.explain.dag import dag_sensitivity  # noqa: E402
from neurodrive.explain.sensitivity import sensitivity  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S11d_results.json"
S11B_RESULTS = ROOT / "docs" / "studies" / "S11b_results.json"
DATASETS_DIR = ROOT / "data" / "demos"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
CACHE = Path(".s11d_drives") / "drives.json"  # under the runs folder

STUDY = "S11d"
GAPS = (0.02, REVERSAL_GAP, 0.1)  # the gap, and one below and above it
TIE = 0.05
RATIO, APART = 2.0, 0.5  # rates differ: at least twice, and at least this much per second
J1_SHARE = 0.10
J2_RHO = (0.3, 0.9)
JUMP = 0.2  # post hoc: a ray reading that changes by more than this in a step (10 m, as S2c)
QUICK = 3  # post hoc: a reversal at most this many steps after the one before
WINDOW = (300, 600)  # the steps drawn of the inspected case: seconds 10 to 20


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once (S11b's Spearman, and through it
    S11's arms and S7's intervals)."""
    if name != "study_s11b":
        return script("study_s11b").script(name)
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def s11() -> ModuleType:
    return script("study_s11")


# ── the drives ──────────────────────────────────────────────────────────────────────────────


def networks() -> list[dict[str, Any]]:
    """S11's 130 networks as S11b's validation rule picked them, in S11b's order."""
    stored = json.loads(S11B_RESULTS.read_text(encoding="utf-8"))["per_run"]
    return [
        {k: r[k] for k in ("arm", "seed", "run_id")} | {"unit": r["valid"]["unit"]} for r in stored
    ]


def key_of(gap: float) -> str:
    return f"{gap:g}"


def examine(policy_for: Any, stored: dict[str, Any] | None, name: str) -> dict[str, Any]:
    """The exam taken again: per track every drive's status, smoothness and reversal rates.
    Refused if the new card differs from the ``stored`` one in any number."""
    rates: dict[str, dict[str, list[float]]] = {}

    def keep(part: Any, recording: Any) -> None:
        rates[part.track] = {key_of(g): reversal_rates(recording, g).tolist() for g in GAPS}

    card = run_exam(policy_for, on_track=keep).to_dict()
    if stored is not None:
        for part in ("spec", "tracks", "training", "heldout", "env_steps"):
            if json.loads(json.dumps(card[part])) != stored[part]:
                raise SystemExit(f"{name}: the exam driven again differs from the card ({part})")
    return {
        t["track"]: {
            "status": [e["status"] for e in t["episodes"]],
            "smoothness": [e["smoothness"] for e in t["episodes"]],
            "rates": rates[t["track"]],
        }
        for t in card["tracks"]
    }


def _network_job(job: tuple[str, str, int]) -> dict[str, Any]:
    runs_dir, run_id, unit = job
    store = RunStore.open(Path(runs_dir) / run_id)
    card = json.loads((store.path / "exams" / f"unit_{unit}.json").read_text(encoding="utf-8"))
    network = store.load_checkpoint(unit)
    return examine(lambda world: network_policy(network), card, f"{run_id} unit {unit}")


def _expert_job(kind: str) -> dict[str, Any]:
    return examine(lambda world: make_expert(world, EXPERTS[kind]), None, kind)


def drive(runs_dir: Path, workers: int) -> None:
    """Every network's and expert's exam again, several processes side by side, into one file."""
    nets = networks()
    print(f"{datetime.now():%H:%M:%S} {len(nets)} networks and {len(EXPERTS)} experts", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        experts = [pool.submit(_expert_job, kind) for kind in EXPERTS]
        jobs = [pool.submit(_network_job, (str(runs_dir), n["run_id"], n["unit"])) for n in nets]
        made = {
            "networks": [n | {"exam": j.result()} for n, j in zip(nets, jobs, strict=True)],
            "experts": {kind: j.result() for kind, j in zip(EXPERTS, experts, strict=True)},
        }
    path = runs_dir / CACHE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(made, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{datetime.now():%H:%M:%S} done; every card equals the stored one", flush=True)


# ── the numbers ─────────────────────────────────────────────────────────────────────────────


def summary_of(exam: dict[str, Any]) -> dict[str, Any]:
    """One driver's medians: its 10 drives on the training loop, its 40 held-out drives pooled."""
    out = {}
    held = [t for t in EXAM_V1.tracks if t != TRAINING_TRACK]
    for part, tracks in (("loop", [TRAINING_TRACK]), ("heldout", held)):
        drives = [exam[t] for t in tracks]
        out[part] = {
            "finished": sum(s == "finished" for d in drives for s in d["status"]),
            "smoothness": float(np.median([x for d in drives for x in d["smoothness"]])),
            "r": {
                key_of(g): float(np.median([x for d in drives for x in d["rates"][key_of(g)]]))
                for g in GAPS
            },
        }
    return out


def tied(a: float, b: float) -> bool:
    """Whether two smoothness numbers differ by at most 5 % of the larger."""
    return abs(a - b) <= TIE * max(a, b)


def differ(a: float, b: float) -> bool:
    """Whether the higher reversal rate is at least twice the lower and 0.5 per second above."""
    low, high = sorted((a, b))
    return high >= RATIO * low and high - low >= APART


def pair_counts(smooth: list[float], rates: list[float]) -> dict[str, Any]:
    """Of all pairs of networks: how many tie on smoothness, and how many of those differ."""
    pairs = [(i, j) for i, j in combinations(range(len(smooth)), 2) if tied(smooth[i], smooth[j])]
    apart = [(i, j) for i, j in pairs if differ(rates[i], rates[j])]
    return {
        "pairs": len(smooth) * (len(smooth) - 1) // 2,
        "tied": len(pairs),
        "tied_and_differ": len(apart),
        "share": len(apart) / len(pairs) if pairs else 0.0,
    }


def method_pairs(values: dict[str, dict[str, list[float]]]) -> dict[str, Any]:
    """Every pair of methods, judged on each number: the difference of the medians over the seeds
    is clear when its bootstrap interval excludes 0 (the protocol's rule)."""
    s7 = script("study_s7")
    kinds: dict[str, list[list[str]]] = {
        k: [] for k in ("same_order", "opposite_order", "only_smoothness", "only_reversals", "none")
    }
    for a, b in combinations(values, 2):
        sign = {}
        for what in ("smoothness", "r"):
            d = s7.unpaired(values[a][what], values[b][what], s11().BOOTSTRAP_SEED)
            sign[what] = int(np.sign(d["estimate"])) if d["excludes_zero"] else 0
        s, r = sign["smoothness"], sign["r"]
        if s and r:
            kind = "same_order" if s == r else "opposite_order"
        else:
            kind = "only_smoothness" if s else "only_reversals" if r else "none"
        kinds[kind].append([a, b])
    return {"counts": {k: len(v) for k, v in kinds.items()}, "pairs": kinds}


def judge(rows: list[dict[str, Any]], gap: float = REVERSAL_GAP) -> dict[str, Any]:
    """J1-J4 of the Brief, on the training loop, with the reversals counted at ``gap``."""
    s7, g = script("study_s7"), key_of(gap)
    smooth = [r["loop"]["smoothness"] for r in rows]
    rates = [r["loop"]["r"][g] for r in rows]
    of = {
        arm: {
            "smoothness": [x for r, x in zip(rows, smooth, strict=True) if r["arm"] == arm],
            "r": [x for r, x in zip(rows, rates, strict=True) if r["arm"] == arm],
        }
        for arm in dict.fromkeys(r["arm"] for r in rows)
    }
    j1 = pair_counts(smooth, rates)
    rho = script("study_s11b").spearman(smooth, rates)
    ppo_ga = {
        what: s7.unpaired(of["ppo"][what], of["ga"][what], s11().BOOTSTRAP_SEED)
        for what in ("smoothness", "r")
    }
    medians = {arm: float(np.median(of[arm]["r"])) for arm in s11().SCRATCH}
    return {
        "J1": {"holds": j1["share"] >= J1_SHARE, **j1},
        "J2": {"holds": rho is not None and J2_RHO[0] <= rho <= J2_RHO[1], "rho": rho},
        "J3": {
            "holds": ppo_ga["smoothness"]["estimate"] > 0 and ppo_ga["r"]["estimate"] < 0,
            "ppo_minus_ga": ppo_ga,
        },
        "J4": {
            "holds": all(medians["dagger"] < m for a, m in medians.items() if a != "dagger"),
            "median_r": medians,
        },
    }


# ── the inspected case ──────────────────────────────────────────────────────────────────────


def pick_case(rows: list[dict[str, Any]]) -> tuple[int, int] | None:
    """The rule written before the drives: of all tied pairs whose networks both finish all 10
    drives on the loop, the one whose rates differ most (ties: the earliest pair in S11b's
    order). Returned as (the calmer, the busier)."""
    g = key_of(REVERSAL_GAP)
    best, at = -1.0, None
    for i, j in combinations(range(len(rows)), 2):
        a, b = rows[i]["loop"], rows[j]["loop"]
        if a["finished"] < 10 or b["finished"] < 10 or not tied(a["smoothness"], b["smoothness"]):
            continue
        gap = abs(a["r"][g] - b["r"][g])
        if gap > best:
            best, at = gap, (i, j) if a["r"][g] <= b["r"][g] else (j, i)
    return at


def loop_drives(runs_dir: Path, run_id: str, unit: int) -> tuple[Any, Any, Any]:
    """One network, its exam part on the training loop and the recording."""
    network = RunStore.open(runs_dir / run_id).load_checkpoint(unit)
    track = Track.from_json(DEFAULT_TRACKS_DIR / f"{TRAINING_TRACK}.json")
    return network, *exam_track(track, lambda world: network_policy(network))


def inspect(runs_dir: Path, row: dict[str, Any]) -> dict[str, Any]:
    """One network's drive from the exam's first start on the loop: its steering in seconds 10 to
    20, and how strongly its steering reacts to each input, the mean of |d steer / d input| over
    every state it drove through (the Network view's sensitivity)."""
    network, part, rec = loop_drives(runs_dir, row["run_id"], row["unit"])
    n = part.episodes[0]["steps"]
    slope = dag_sensitivity if isinstance(network, DagNetwork) else sensitivity
    table = np.array([slope(network, o)[0] for o in rec.observation[:n, 0]])
    steer = rec.action[:n, 0, 0]
    return {
        **{k: row[k] for k in ("arm", "seed", "run_id", "unit")},
        "loop": row["loop"],
        "first_start": {
            "time_s": part.episodes[0]["time_s"],
            "best_lap_s": part.episodes[0]["best_lap_s"],
            "smoothness": part.episodes[0]["smoothness"],
            "r": float(reversal_rates(rec)[0]),
            "reversals_in_window": sum(
                WINDOW[0] <= t < WINDOW[1] for t in reversal_steps(rec.action[:n, 0, 0])
            ),
            "steer_min_max": [round(float(steer.min()), 3), round(float(steer.max()), 3)],
            "share_at_full_lock": round(float(np.mean(np.abs(steer) > 0.95)), 3),
            "biggest_change": round(float(np.abs(np.diff(steer)).max()), 3),
        },
        "steer_sensitivity": {
            name: round(float(x), 3)
            for name, x in zip(OBSERVATION_NAMES, np.abs(table).mean(axis=0), strict=True)
        },
        "steer_window": [round(float(x), 4) for x in steer[slice(*WINDOW)]],
    }


# ── post hoc (chosen after seeing the results; no verdict) ──────────────────────────────────


def jump_counts(steer: np.ndarray, rays: np.ndarray) -> dict[str, int]:
    """One drive's reversals and what came with them. ``rays``: the five ray readings (0 to 1) the
    network saw at each step. A step has a *ray jump* when some reading differs from the step
    before by more than 0.2 (10 m of the 50 m range). Counted: reversals, those at a step with a
    jump, those at most 3 steps after the previous reversal, all steps, all steps with a jump."""
    jump = np.zeros(len(steer), dtype=bool)
    jump[1:] = np.abs(np.diff(rays, axis=0)).max(axis=1) > JUMP
    at = reversal_steps(steer)
    return {
        "reversals": len(at),
        "at_jump": int(jump[at].sum()),
        "quick": int(np.sum(np.diff(at) <= QUICK)),
        "steps": len(steer),
        "steps_with_jump": int(jump.sum()),
    }


def _jump_job(job: tuple[str, str, int]) -> dict[str, int]:
    """A network's 10 drives on the loop, counted together."""
    _, part, rec = loop_drives(Path(job[0]), job[1], job[2])
    drives = [
        jump_counts(rec.action[:n, car, 0], rec.observation[:n, car, :5])
        for car, n in enumerate(e["steps"] for e in part.episodes)
    ]
    return {k: sum(d[k] for d in drives) for k in drives[0]}


def shares(counts: list[dict[str, int]]) -> dict[str, Any]:
    """Counts of several networks added up, and the three shares read from them."""
    c = {k: sum(x[k] for x in counts) for k in counts[0]}
    return c | {
        "share_at_jump": c["at_jump"] / max(c["reversals"], 1),
        "share_quick": c["quick"] / max(c["reversals"], 1),
        "share_of_steps_with_jump": c["steps_with_jump"] / c["steps"],
    }


def _rate_job(job: tuple[str, str, int]) -> float:
    return float(np.median(reversal_rates(loop_drives(Path(job[0]), job[1], job[2])[2])))


def post_hoc(runs_dir: Path, rows: list[dict[str, Any]], workers: int) -> dict[str, Any]:
    """Three questions the results raised. Do the verdicts hold among the networks that finish
    every drive on the loop? Do reversals come with ray jumps? Do the GA's students reverse as
    often as the GA networks that taught them?"""
    g = key_of(REVERSAL_GAP)
    finishers = [r for r in rows if r["loop"]["finished"] == 10]
    students = [r for r in rows if r["arm"] == "ga_student"]
    teachers = []
    for r in students:
        dataset = RunStore.open(runs_dir / r["run_id"]).read_config()["data"]["dataset"]
        meta = json.loads((DATASETS_DIR / dataset / "meta.json").read_text(encoding="utf-8"))
        teachers.append((meta["teacher"]["params"]["run"], meta["teacher"]["params"]["unit"]))
    with ProcessPoolExecutor(workers) as pool:
        counts = list(pool.map(_jump_job, [(str(runs_dir), r["run_id"], r["unit"]) for r in rows]))
        taught = list(pool.map(_rate_job, [(str(runs_dir), run, unit) for run, unit in teachers]))
    arms = dict.fromkeys(r["arm"] for r in rows)
    return {
        "finishers": {
            "networks": len(finishers),
            "by_arm": {a: sum(r["arm"] == a for r in finishers) for a in arms},
            "judged": judge(finishers),
        },
        "ray_jumps": {
            "all": shares(counts),
            "arms": {
                a: shares([c for c, r in zip(counts, rows, strict=True) if r["arm"] == a])
                for a in arms
            },
        },
        "students": {
            "rho": script("study_s11b").spearman(taught, [r["loop"]["r"][g] for r in students]),
            "pairs": [
                {
                    "seed": r["seed"],
                    "teacher_run": run,
                    "teacher_unit": unit,
                    "teacher_r": rate,
                    "student_r": r["loop"]["r"][g],
                }
                for r, (run, unit), rate in zip(students, teachers, taught, strict=True)
            ],
        },
    }


# ── the analysis ────────────────────────────────────────────────────────────────────────────


def analyse(runs_dir: Path, workers: int) -> dict[str, Any]:
    """Score the saved drives, give the verdicts, inspect the case, write the file."""
    path = runs_dir / CACHE
    if not path.is_file():
        raise SystemExit("no S11d drives; run --drive first")
    saved = json.loads(path.read_text(encoding="utf-8"))
    rows = [
        {k: n[k] for k in ("arm", "seed", "run_id", "unit")} | summary_of(n["exam"])
        for n in saved["networks"]
    ]
    if [{k: r[k] for k in ("arm", "seed", "run_id", "unit")} for r in rows] != networks():
        raise SystemExit("the saved drives are not of S11b's picks; run --drive again")
    band, g = s11().band, key_of(REVERSAL_GAP)
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    values = {
        a: {
            "smoothness": [r["loop"]["smoothness"] for r in rows if r["arm"] == a],
            "r": [r["loop"]["r"][g] for r in rows if r["arm"] == a],
        }
        for a in arms
    }
    case = pick_case(rows)
    made = {
        "study": STUDY,
        "design": {
            "gaps": list(GAPS),
            "gap": REVERSAL_GAP,
            "tie": TIE,
            "differ": {"ratio": RATIO, "per_second": APART},
            "networks": len(rows),
            "bootstrap": {"resamples": s11().RESAMPLES, "seed": s11().BOOTSTRAP_SEED},
        },
        "guards": {"cards_equal_stored": len(rows)},
        "predictions": judge(rows),
        "other_gaps": {key_of(x): judge(rows, x) for x in GAPS if x != REVERSAL_GAP},
        "method_pairs": method_pairs(values),
        "arms": {
            a: {
                part: {
                    "finished": sum(r[part]["finished"] for r in rows if r["arm"] == a),
                    "smoothness": band([r[part]["smoothness"] for r in rows if r["arm"] == a]),
                    "r": {
                        key_of(x): band([r[part]["r"][key_of(x)] for r in rows if r["arm"] == a])
                        for x in GAPS
                    },
                }
                for part in ("loop", "heldout")
            }
            for a in arms
        },
        "experts": {kind: summary_of(exam) for kind, exam in saved["experts"].items()},
        "case": None
        if case is None
        else dict(zip(("calm", "busy"), (inspect(runs_dir, rows[i]) for i in case), strict=True)),
        "post_hoc": post_hoc(runs_dir, rows, workers),
        "per_network": rows,
    }
    text = json.dumps(made, indent=1, sort_keys=True, allow_nan=False)
    RESULTS_FILE.write_text(text + "\n", encoding="utf-8")
    print_results(made)
    return made


def print_results(made: dict[str, Any]) -> None:
    print(f"S11d: written to {RESULTS_FILE.relative_to(ROOT).as_posix()}; {made['guards']}")
    for name, p in made["predictions"].items():
        shown = {k: v for k, v in p.items() if k != "holds"}
        print(f"  {name}: {'HOLDS' if p['holds'] else 'does not hold'}  {shown}")
    for gap, j in made["other_gaps"].items():
        held = ", ".join(f"{k} {'holds' if p['holds'] else 'fails'}" for k, p in j.items())
        print(f"  gap {gap}: {held}; J1 {j['J1']['share']:.2f}, rho {j['J2']['rho']:.2f}")
    print(f"  method pairs: {made['method_pairs']['counts']}")
    g = key_of(made["design"]["gap"])
    for arm, a in made["arms"].items():
        s, r, h = a["loop"]["smoothness"], a["loop"]["r"][g], a["heldout"]
        print(
            f"  {arm:14s} finished {a['loop']['finished']:3d}/100  smooth {s['median']:.4f}"
            f" [{s['q1']:.4f}, {s['q3']:.4f}]  r {r['median']:.2f} [{r['q1']:.2f}, {r['q3']:.2f}]"
            f"  held-out {h['smoothness']['median']:.4f} / {h['r'][g]['median']:.2f}"
        )
    for kind, e in made["experts"].items():
        print(f"  {kind:18s} smooth {e['loop']['smoothness']:.4f}  r {e['loop']['r'][g]:.2f}")
    for side, c in (made["case"] or {}).items():
        print(f"  {side}: {c['arm']} seed {c['seed']} u{c['unit']} {c['loop']} {c['first_start']}")
        print(f"     steer sensitivity {c['steer_sensitivity']}")
    p = made["post_hoc"]
    f = p["finishers"]
    print(f"  post hoc, the {f['networks']} finishers {f['by_arm']}: {f['judged']}")
    for arm, c in {"all": p["ray_jumps"]["all"], **p["ray_jumps"]["arms"]}.items():
        print(
            f"  {arm:14s} reversals {c['reversals']:6d}  at a ray jump {c['share_at_jump']:.2f}"
            f"  quick {c['share_quick']:.2f}  steps with a jump {c['share_of_steps_with_jump']:.3f}"
        )
    rates = [(round(x["teacher_r"], 2), round(x["student_r"], 2)) for x in p["students"]["pairs"]]
    print(f"  GA teacher, student: {rates}  rho {p['students']['rho']:.2f}")


# ── the figure ──────────────────────────────────────────────────────────────────────────────


def draw_figure(made: dict[str, Any], out: Path = FIGURES_DIR) -> None:
    """Left: every network by its two numbers, coloured by the feedback its method learns from.
    Right: ten seconds of the inspected pair's steering, one above the other."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    f, g = script("study_s11_figures"), key_of(made["design"]["gap"])
    fig = plt.figure(figsize=(12.0, 5.4))
    grid = fig.add_gridspec(2, 2, width_ratios=(1.0, 1.15), hspace=0.45, wspace=0.18)
    ax = fig.add_subplot(grid[:, 0])
    for kind, (colour, arms) in f.KINDS.items():
        loops = [r["loop"] for r in made["per_network"] if r["arm"] in arms]
        ax.scatter([x["smoothness"] for x in loops], [x["r"][g] for x in loops], s=38, zorder=3,
                   color=colour, edgecolor="white", linewidth=0.9, label=kind)  # fmt: skip
    e = made["experts"]["expert"]["loop"]
    ax.scatter([e["smoothness"]], [e["r"][g]], marker="D", s=46, color=f.INK, zorder=5,
               label="scripted expert")  # fmt: skip
    case = made["case"]
    for name, c in zip("AB", case.values(), strict=True):
        at = (c["loop"]["smoothness"], c["loop"]["r"][g])
        ax.scatter(*at, s=190, facecolor="none", edgecolor=f.INK, linewidth=1.6, zorder=6)
        ax.annotate(name, at, xytext=(11, 5 if name == "B" else -17),
                    textcoords="offset points", color=f.INK, fontweight="bold")  # fmt: skip
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([0.001, 0.003, 0.01, 0.03, 0.1], ["0.001", "0.003", "0.01", "0.03", "0.1"])
    ax.set_yticks([0.1, 0.3, 1, 3], ["0.1", "0.3", "1", "3"])
    ax.minorticks_off()
    ax.set_xlabel("smoothness: average steering change per step (log scale)")
    ax.set_ylabel("steering reversals per second (log scale)")
    ax.set_title("130 networks on the training loop", loc="left", fontsize=11, color=f.INK)
    ax.grid(color=f.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    t = np.arange(*WINDOW) / 30
    shared = None
    for row, (name, c) in enumerate(zip("AB", case.values(), strict=True)):
        sub = fig.add_subplot(grid[row, 1], sharex=shared, sharey=shared)
        shared = shared or sub
        sub.plot(t[: len(c["steer_window"])], c["steer_window"], color=f.COLOUR[c["arm"]], lw=2)
        sub.axhline(0, color=f.INK_2, linewidth=0.8)
        sub.set_title(
            f"{name}: {f.NAMES[c['arm']]}, seed {c['seed']}: smoothness"
            f" {c['loop']['smoothness']:.4f}, {c['loop']['r'][g]:.2f} reversals/s",
            loc="left", fontsize=10.5, color=f.INK,
        )  # fmt: skip
        sub.set_ylabel("steering")
        sub.grid(axis="y", color=f.GRID, linewidth=0.8)
    sub.set_xlabel("seconds into the drive")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "S11d_reversals.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("figure: S11d_reversals.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--drive", action="store_true", help="take every exam again")
    parser.add_argument("--workers", type=int, default=11, help="processes at once")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    parser.add_argument("--figures", action="store_true", help="draw the figure (matplotlib)")
    parser.add_argument(
        "--only-figures", action="store_true", help="redraw it from the results file"
    )
    args = parser.parse_args()
    if args.only_figures:
        draw_figure(json.loads(RESULTS_FILE.read_text(encoding="utf-8")))
        return
    if args.drive:
        drive(Path(args.runs_dir), args.workers)
    made = analyse(Path(args.runs_dir), args.workers)
    if args.figures:
        draw_figure(made)


if __name__ == "__main__":
    main()
