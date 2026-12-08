"""Study S7, follow-up for the write-up (task 8.4): the failures, DAgger round by round, and
whether the training track can tell good generalisers from bad ones.

Run from the repository root, after ``scripts/study_s7.py`` (task 8.3) made its runs and
``docs/studies/S7_results.json``:

    uv run python scripts/study_s7_followup.py                     # numbers only
    uv run --with matplotlib python scripts/study_s7_followup.py --figures

**Everything here is post hoc**: it was chosen after the pre-registered results were known
(ADR-072). It explains those results and suggests what to test next; it is not evidence for any
hypothesis. It reads run folders and the pre-registered results only, trains nothing, and leaves
``S7_results.json`` untouched. The numbers go to docs/studies/S7_followup.json (sorted keys: the
same runs give the same bytes); with --figures, docs/studies/figures/S7_failure.png and
S7_imitation_epochs.png.

1. **Failure 1, the teacher side.** The rule checkpoint with the highest held-out progress P
   (ties: higher completion C, then the arm order imitation, DAgger, GA, random search, then the
   lowest seed), and its ``hairpins_01`` drive with the lowest progress (ties: the earliest
   start). That track was chosen because no S7 network finishes it.
2. **Failure 2, the evolution side.** The runs that never lapped the training loop (X_lap
   infinite): their fitness history and their rule checkpoint's worst training-loop drive.
3. Each failure is driven again exactly as the exam drives it (the track's 10 starts as one
   batch) and read at 1 s, 0.5 s and 1 step before it ended: what the network saw and did,
   what the expert would do in the same state, how many hidden neurons were saturated, and the
   three largest contributions to the steering output (``explain.neuron_contributions``) and
   its sensitivity to each input (``explain.sensitivity``): the numbers the views draw.
4. **Coverage.** How often the S7 dataset's teacher steered as hard as the failure needed, and
   how often the expert needs it on the hairpin track itself.
5. **DAgger round by round**: the training completion T and held-out P of every round; and
   whether its round-1 network is imitation's epoch-30 network (the same cloning).
6. **Can the training track tell?** Spearman's rank correlation between held-out P and the
   training-track lap time, smoothness and mean speed at the rule checkpoints.
7. **Imitation epoch by epoch**: held-out P and the seeds lapping at every examined epoch; its
   validation loss at the rule checkpoint and the last.
8. **The cost of finding the first lap**: X_lap plus the exam drives up to that checkpoint.
9. **Where the hairpin drives end**, and which held-out tracks any examined checkpoint finished.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from neurodrive.core.nn.forward import forward
from neurodrive.core.nn.network import Network
from neurodrive.env.experts import ScriptedExpert
from neurodrive.env.policies import MLPPolicy
from neurodrive.env.track import Track
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR, EXAM_V1, exam_track
from neurodrive.experiment.racing_line import bends
from neurodrive.experiment.store import RunStore
from neurodrive.explain.contributions import neuron_contributions
from neurodrive.explain.sensitivity import sensitivity
from neurodrive.learn.supervised.dagger import ExpertLabelled
from neurodrive.learn.supervised.demos import (
    DEFAULT_DATASETS_DIR,
    DemoDataset,
    driven_steps,
    find_dataset,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S7_results.json"
OUT_FILE = ROOT / "docs" / "studies" / "S7_followup.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"

ARM_ORDER = ("imitation", "dagger", "ga", "random_search")
TEACHER_ARMS = ("imitation", "dagger")
TRAINING_TRACK = "train_loop_01"
FAILURE_TRACK = "hairpins_01"
SATURATED = 0.95  # |a| above this: a tanh neuron at its limit (GLOSSARY: saturation)
HARD_STEER = 0.5  # half lock or more
FPS = 30  # physics steps per second (ARCHITECTURE 6.1: dt = 1/30 s)
MOMENTS = (("one_second_before", FPS), ("half_second_before", FPS // 2), ("last_step", 1))
DIGITS = 4


def _r(value: float, digits: int = DIGITS) -> float:
    return round(float(value), digits)


# ── small measures (worked examples in the task 8.4 Brief and the tests) ────────────────────


def average_ranks(values: ArrayLike) -> np.ndarray:
    """Ranks 1..n (1 = smallest); tied values share the mean of the ranks they cover.
    Example: (10, 20, 20, 40) -> (1, 2.5, 2.5, 4)."""
    v = np.asarray(values, dtype=np.float64)
    order = np.argsort(v, kind="stable")
    ranks = np.empty(len(v))
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1  # positions i..j hold ranks i+1..j+1
        i = j + 1
    return ranks


def rank_correlation(x: ArrayLike, y: ArrayLike) -> float | None:
    """Spearman's rho: the correlation of the average ranks of x and of y (-1 reversed order,
    0 no relation, +1 the same order). None when either list is constant or has < 3 values.
    Example: x = (1, 2, 3, 4), y = (10, 30, 20, 40) -> 0.8."""
    rx, ry = average_ranks(x), average_ranks(y)
    if len(rx) != len(ry):
        raise ValueError(f"need one y per x, got {len(rx)} and {len(ry)}")
    if len(rx) < 3 or np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def steer_coverage(steer: ArrayLike, size: float) -> float:
    """The share of labels whose |steer| is at least ``size``.
    Example: (-0.7, 0.1, 0.65, -0.2) with size 0.6 -> 2 of 4 = 0.5."""
    s = np.abs(np.asarray(steer, dtype=np.float64))
    return float(np.mean(s >= size)) if s.size else 0.0


# ── picking the failures (rules fixed before the drives were looked at) ─────────────────────


def best_generaliser(per_seed: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """The rule checkpoint with the highest held-out P; ties: higher C, then ARM_ORDER, then
    the lowest seed."""
    rows = [
        ((-r["rule"]["P"], -r["rule"]["C"], ARM_ORDER.index(arm), r["seed"]), arm, r)
        for arm in ARM_ORDER
        for r in per_seed[arm]
    ]
    _, arm, r = min(rows, key=lambda row: row[0])
    return {"arm": arm, "seed": r["seed"], "run_id": r["run_id"], "unit": r["rule"]["unit"]}


def worst_episode(card: dict[str, Any], track: str) -> dict[str, Any]:
    """The episode of ``track`` on an exam card with the lowest progress (ties: the earliest
    start)."""
    part = next(t for t in card["tracks"] if t["track"] == track)
    return min(part["episodes"], key=lambda e: (e["progress_frac"], e["start_index"]))


# ── replaying a drive and reading it the way the Network view does ──────────────────────────


def network_reading(network: Network, observation: ArrayLike) -> dict[str, Any]:
    """What the Network view shows for one observation: the outputs, each hidden layer's share
    of saturated neurons (|a| > SATURATED), and the steering output's receipt (its three
    largest contributions c_j = w_j a_j from the last hidden layer, its bias and z), and its
    sensitivity to each input, d steer / d o_k (the numbers on the Environment view's rays)."""
    trace = forward(network, observation)
    hidden = trace.activations[1:-1]
    steer = neuron_contributions(network, trace, network.spec.n_layers - 1, 0)
    return {
        "output": [_r(v) for v in trace.output],
        "saturated_share": [_r(np.mean(np.abs(a) > SATURATED)) for a in hidden],
        "steer_receipt": {
            "z": _r(steer.z),
            "bias": _r(steer.bias),
            "top": [
                {
                    "hidden_neuron": i,
                    "value": _r(steer.inputs[i]),
                    "weight": _r(steer.weights[i]),
                    "contribution": _r(steer.contributions[i]),
                }
                for i in steer.ranked()[:3]
            ],
        },
        "steer_sensitivity": [_r(v, 3) for v in sensitivity(network, observation)[0]],
    }


def where_on_track(track: Track, s_m: float) -> dict[str, Any]:
    """The bend the arc length ``s_m`` lies in, or the next bend ahead (radius under 50 m)."""
    found = bends(track)
    if not found:
        return {"bend": None}
    s = s_m % track.length
    inside = [b for b in found if b.start_s <= s <= b.end_s]
    ahead = sorted(found, key=lambda b: (b.start_s - s) % track.length)
    b = inside[0] if inside else ahead[0]
    return {
        "in_bend": bool(inside),
        "bend_start_s_m": _r(b.start_s, 1),
        "bend_radius_m": _r(b.radius_m, 1),
        "bend_turns": "left" if b.sign > 0 else "right",
        "metres_to_bend": 0.0 if inside else _r((b.start_s - s) % track.length, 1),
    }


def replay(network: Network, track_name: str, car: int) -> dict[str, Any]:
    """Drive the exam's starts on ``track_name`` again exactly as the exam did, with the expert's
    label for every state recorded beside the network's action (the labels never steer), and
    return car ``car``'s drive: its steps, path and both steering series."""
    track = Track.from_json(DEFAULT_TRACKS_DIR / f"{track_name}.json")
    labelled: list[ExpertLabelled] = []

    def policy_for(world):
        labelled.append(ExpertLabelled(MLPPolicy(network), ScriptedExpert(world)))
        return labelled[0]

    part, recording = exam_track(track, policy_for, EXAM_V1)
    n = int(driven_steps(recording)[car])
    labels = np.array(labelled[0].labels).reshape(-1, recording.n_cars, 2)
    return {
        "track": track,
        "episode": part.episodes[car],
        "steps": n,
        "observation": recording.observation[:n, car],
        "action": recording.action[:n, car],
        "label": labels[:n, car],
        "x": recording.x[: n + 1, car],
        "y": recording.y[: n + 1, car],
        "v": recording.v[: n + 1, car],
        "progress_m": recording.progress[: n + 1, car],
    }


def expert_drive(track_name: str, car: int) -> dict[str, Any]:
    """The scripted expert driving the same exam starts: car ``car``'s path and steering; over
    all 10 drives' steps, the share that needs |steer| >= HARD_STEER, the largest |steer| and
    the share braking at half or more (throttle <= -0.5)."""
    track = Track.from_json(DEFAULT_TRACKS_DIR / f"{track_name}.json")
    part, recording = exam_track(track, ScriptedExpert, EXAM_V1)
    steps = driven_steps(recording)
    every = np.concatenate([recording.action[: steps[i], i] for i in range(recording.n_cars)])
    n = int(steps[car])
    return {
        "status": part.episodes[car]["status"],
        "hard_steer_share_all_starts": _r(steer_coverage(every[:, 0], HARD_STEER)),
        "max_abs_steer_all_starts": _r(np.max(np.abs(every[:, 0]))),
        "braking_share_all_starts": _r(np.mean(every[:, 1] <= -0.5)),
        "x": recording.x[: n + 1, car],
        "y": recording.y[: n + 1, car],
        "steer": recording.action[:n, car, 0],
    }


def inspect_failure(runs_dir: Path, run_id: str, unit: int, track: str) -> dict[str, Any]:
    """The worst ``track`` drive of checkpoint ``unit`` of ``run_id``, driven again and read at
    1 s, 0.5 s and 1 step before it ended (observation, speed, the network's action and the
    Network view's numbers, the expert's label for the same state)."""
    store = RunStore.open(runs_dir / run_id)
    card = json.loads((store.path / "exams" / f"unit_{unit}.json").read_text(encoding="utf-8"))
    worst = worst_episode(card, track)
    car = int(worst["start_index"])
    network = store.load_checkpoint(unit)
    drive = replay(network, track, car)
    n = drive["steps"]
    moments = {}
    for name, back in MOMENTS:
        t = max(0, n - back)
        obs = drive["observation"][t]
        moments[name] = {
            "step": t,
            "time_s": _r(t / FPS, 2),
            "rays_m": [_r(o * 50.0, 1) for o in obs[:5]],  # o1..o5 = distance / 50 m
            "speed_mps": _r(drive["v"][t], 2),
            "heading_error_deg": _r(obs[6] * 180.0, 1),  # o7 = heading error / pi
            "network_action": [_r(v) for v in drive["action"][t]],
            "expert_label": [_r(v) for v in drive["label"][t]],
            "network_view": network_reading(network, obs),
        }
    end_s = float(drive["episode"]["end_s_m"])
    return {
        "run_id": run_id,
        "unit": unit,
        "track": track,
        "start_index": car,
        "card": {k: worst[k] for k in ("status", "steps", "progress_frac", "end_s_m")},
        "replay": {k: drive["episode"][k] for k in ("status", "steps", "progress_frac")},
        "same_as_the_card": drive["episode"]["status"] == worst["status"]
        and drive["episode"]["steps"] == worst["steps"],
        "start_s0_m": _r(worst["start_s0_m"], 1),
        "start_lateral_m": _r(worst["start_lateral_m"], 1),
        "end": where_on_track(drive["track"], end_s),  # end_s_m is an arc position already
        "moments": moments,
        "series": {
            "network_steer": [_r(v) for v in drive["action"][:, 0]],
            "expert_steer": [_r(v) for v in drive["label"][:, 0]],
        },
        "_drive": drive,  # for the figure only; dropped before writing
    }


# ── the analyses ────────────────────────────────────────────────────────────────────────────


def coverage(failure: dict[str, Any], dataset: DemoDataset, track: str) -> dict[str, Any]:
    """How often the S7 dataset's teacher steered as hard as the expert would at the failure's
    moments, against how often the expert needs half lock on ``track`` itself; and the same for
    braking (throttle <= -0.5), which the expert asks for at the failure's moments."""
    steer, throttle = dataset.label[:, 0], dataset.label[:, 1]
    sizes = {name: abs(m["expert_label"][0]) for name, m in failure["moments"].items()}
    expert = expert_drive(track, failure["start_index"])
    return {
        "dataset_frames": int(dataset.n_frames),
        "dataset_track": dataset.meta.get("track"),
        "expert_steer_at_moment": {k: _r(v) for k, v in sizes.items()},
        "dataset_share_at_least_that": {k: _r(steer_coverage(steer, v)) for k, v in sizes.items()},
        "dataset_hard_steer_share": _r(steer_coverage(steer, HARD_STEER)),
        "dataset_max_abs_steer": _r(np.max(np.abs(steer))),
        "dataset_braking_share": _r(np.mean(throttle <= -0.5)),
        "expert_on_track_hard_steer_share": expert["hard_steer_share_all_starts"],
        "expert_on_track_max_abs_steer": expert["max_abs_steer_all_starts"],
        "expert_on_track_braking_share": expert["braking_share_all_starts"],
        "expert_same_start_status": expert["status"],
        "_expert": expert,
    }


def tightest_bends() -> dict[str, float]:
    """The smallest bend radius of every exam track."""
    names = list(EXAM_V1.tracks)
    out = {}
    for name in names:
        found = bends(Track.from_json(DEFAULT_TRACKS_DIR / f"{name}.json"))
        out[name] = _r(min(b.radius_m for b in found), 1) if found else None
    return out


def never_lapped(runs_dir: Path, per_seed: dict[str, list[dict[str, Any]]]) -> list[dict]:
    """Every S7 run whose X_lap is infinite: its fitness history (for the GA, the first
    generation in which any car finished any start) and its worst training-loop drive."""
    out = []
    for arm in ARM_ORDER:
        for r in per_seed[arm]:
            if r["x_lap"] is not None:
                continue
            store = RunStore.open(runs_dir / r["run_id"])
            metrics = store.read_metrics()
            population = store.read_extra_lines("population")
            first = next((p["unit"] for p in population if any(f > 0 for f in p["finished"])), None)
            best = [m.get("best_fitness") for m in metrics]
            failure = inspect_failure(runs_dir, r["run_id"], r["rule"]["unit"], TRAINING_TRACK)
            failure.pop("_drive")
            failure.pop("series")
            out.append(
                {
                    "arm": arm,
                    "seed": r["seed"],
                    "run_id": r["run_id"],
                    "units": len(metrics),
                    "env_steps": int(metrics[-1]["env_steps_total"]),
                    "best_fitness_at": {
                        str(u): _r(best[u - 1]) for u in (1, 10, 29, 50, len(metrics))
                    },
                    "best_unit": metrics[-1].get("best_unit"),
                    "max_finished_share": _r(max(m.get("finished_share", 0) for m in metrics)),
                    "first_generation_with_a_finish": first,
                    "rule_unit": r["rule"]["unit"],
                    "training_failure": failure,
                }
            )
    return out


def dagger_rounds(runs_dir: Path, per_seed: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Every DAgger round's training completion T and held-out P, per seed."""
    out = {}
    for r in per_seed["dagger"]:
        store = RunStore.open(runs_dir / r["run_id"])
        rows = []
        for unit in sorted(store.checkpoint_units()):
            path = store.path / "exams" / f"unit_{unit}.json"
            if not path.is_file():
                continue
            card = json.loads(path.read_text(encoding="utf-8"))
            rows.append(
                {
                    "round": unit,
                    "T": _r(card["training"]["completion_rate"]),
                    "P": _r(card["heldout"]["progress_frac_median"]),
                }
            )
        out[str(r["seed"])] = rows
    lapped = [x for rows in out.values() for x in rows if x["round"] >= 1]
    return {
        "per_seed": out,
        "rounds_with_T_1": sum(x["T"] >= 1 for x in lapped),
        "rounds": len(lapped),
        "seeds_whose_P_moves_by_0.5_or_more": sum(
            bool(np.ptp([x["P"] for x in rows if x["round"] >= 1]) >= 0.5) for rows in out.values()
        ),
    }


def lap_cost(runs_dir: Path, per_seed: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """X_lap plus the selection steps it took to find that checkpoint: the training-track exam
    car-steps of every examined checkpoint up to and including the first that laps (a method
    only knows a checkpoint laps after driving it). Per arm: the medians over the seeds that
    lap, and the ratio of each teacher arm's median to each evolution arm's."""
    out: dict[str, Any] = {}
    for arm in ARM_ORDER:
        rows = []
        for r in per_seed[arm]:
            if r["x_lap"] is None:
                continue
            folder = runs_dir / r["run_id"] / "exams"
            units = sorted(int(p.stem.split("_")[1]) for p in folder.glob("unit_*.json"))
            steps = 0
            for unit in units:
                card = json.loads((folder / f"unit_{unit}.json").read_text(encoding="utf-8"))
                steps += sum(
                    int(e["steps"])
                    for t in card["tracks"]
                    if t["split"] == "train"
                    for e in t["episodes"]
                )
                if card["training"]["completion_rate"] >= 1.0:
                    break
            rows.append((r["x_lap"], steps))
        x = [a for a, _ in rows]
        found = [b for _, b in rows]
        total = [a + b for a, b in rows]
        out[arm] = {
            "seeds": len(rows),
            "x_lap": _r(np.median(x), 0),
            "selection_steps_to_find_it": _r(np.median(found), 0),
            "x_lap_plus_finding": _r(np.median(total), 0),
        }
    for t in TEACHER_ARMS:
        for e in ("ga", "random_search"):
            out[f"ratio {t}/{e}"] = _r(out[t]["x_lap_plus_finding"] / out[e]["x_lap_plus_finding"])
    return out


def imitation_loss(runs_dir: Path, per_seed: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Imitation's validation loss (its own native measure, never compared across methods) at
    the rule checkpoint and at the last, beside held-out P at both: per seed and the medians."""
    rows = []
    for r in per_seed["imitation"]:
        loss = {
            m["unit"]: m["val_loss"] for m in RunStore.open(runs_dir / r["run_id"]).read_metrics()
        }
        rows.append(
            {
                "seed": r["seed"],
                "rule_unit": r["rule"]["unit"],
                "val_loss_rule": _r(loss[r["rule"]["unit"]], 5),
                "val_loss_last": _r(loss[r["last"]["unit"]], 5),
                "P_rule": _r(r["rule"]["P"]),
                "P_last": _r(r["last"]["P"]),
            }
        )
    return {
        "per_seed": rows,
        "median_val_loss_rule": _r(np.median([x["val_loss_rule"] for x in rows]), 5),
        "median_val_loss_last": _r(np.median([x["val_loss_last"] for x in rows]), 5),
        "seeds_with_lower_loss_and_lower_P_at_the_last": sum(
            x["val_loss_last"] < x["val_loss_rule"] and x["P_last"] < x["P_rule"] for x in rows
        ),
    }


def hairpin_ends(runs_dir: Path, per_seed: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Where the rule checkpoints' ``hairpins_01`` drives end: per arm, how many of its 100
    drives end inside one of the track's two tightest bends (radius under 15 m, the hairpins)
    or in the 30 m before one, and their outcomes."""
    track = Track.from_json(DEFAULT_TRACKS_DIR / f"{FAILURE_TRACK}.json")
    pins = [b for b in bends(track) if b.radius_m < 15.0]
    near = 30.0

    def at_a_hairpin(s_m: float) -> bool:
        """Inside a hairpin, or at most ``near`` metres before its start (round the lap)."""
        s = s_m % track.length
        return any(
            b.start_s <= s <= b.end_s or (b.start_s - s) % track.length <= near for b in pins
        )

    out: dict[str, Any] = {"hairpins": [_r(b.radius_m, 1) for b in pins], "metres_before": near}
    for arm in ARM_ORDER:
        drives = 0
        ends = 0
        statuses: dict[str, int] = {}
        at_pin: dict[str, int] = {}
        for r in per_seed[arm]:
            path = runs_dir / r["run_id"] / "exams" / f"unit_{r['rule']['unit']}.json"
            card = json.loads(path.read_text(encoding="utf-8"))
            for e in next(t for t in card["tracks"] if t["track"] == FAILURE_TRACK)["episodes"]:
                drives += 1
                pin = at_a_hairpin(float(e["end_s_m"]))
                ends += pin
                statuses[e["status"]] = statuses.get(e["status"], 0) + 1
                if pin:
                    at_pin[e["status"]] = at_pin.get(e["status"], 0) + 1
        out[arm] = {
            "drives": drives,
            "end_at_a_hairpin": ends,
            "status": dict(sorted(statuses.items())),
            "status_at_a_hairpin": dict(sorted(at_pin.items())),
        }
    return out


def imitation_by_epoch(runs_dir: Path, per_seed: dict[str, list[dict[str, Any]]]) -> dict:
    """Imitation's exam at every examined epoch (every run has the same schedule): the median
    and IQR of held-out P over the seeds and how many seeds lap the training loop (T = 1); per
    seed, its rule epoch and its (epoch, T, P) up to epoch 30. Also the epochs at which the
    median P is 1."""
    series = {}
    for r in per_seed["imitation"]:
        folder = runs_dir / r["run_id"] / "exams"
        rows = {}
        for path in folder.glob("unit_*.json"):
            card = json.loads(path.read_text(encoding="utf-8"))
            rows[int(path.stem.split("_")[1])] = (
                card["training"]["completion_rate"],
                card["heldout"]["progress_frac_median"],
            )
        series[r["seed"]] = (r["rule"]["unit"], rows)
    common = sorted(set.intersection(*(set(rows) for _, rows in series.values())))
    table = []
    for unit in common:
        p = [rows[unit][1] for _, rows in series.values()]
        table.append(
            {
                "epoch": unit,
                "P_median": _r(np.median(p)),
                "P_q1": _r(np.percentile(p, 25)),
                "P_q3": _r(np.percentile(p, 75)),
                "seeds_lapping": sum(rows[unit][0] >= 1.0 for _, rows in series.values()),
            }
        )
    return {
        "by_epoch": table,
        "epochs_with_median_P_1": [x["epoch"] for x in table if x["P_median"] >= 1.0],
        "per_seed": {
            str(seed): {
                "rule_epoch": rule,
                "early": [[u, _r(rows[u][0]), _r(rows[u][1])] for u in common if u <= 30],
            }
            for seed, (rule, rows) in sorted(series.items())
        },
    }


def dagger_round_one(runs_dir: Path, per_seed: dict[str, list[dict[str, Any]]]) -> dict:
    """Whether DAgger's round-1 network (30 epochs of cloning on the same dataset, same seed)
    is imitation's epoch-30 network, weight for weight, seed by seed."""
    imitation = {r["seed"]: r["run_id"] for r in per_seed["imitation"]}
    same = {}
    for r in per_seed["dagger"]:
        a = RunStore.open(runs_dir / r["run_id"]).load_checkpoint(1)
        b = RunStore.open(runs_dir / imitation[r["seed"]]).load_checkpoint(30)
        same[str(r["seed"])] = bool(a.equals(b))
    rule_round_1 = sum(r["rule"]["unit"] == 1 for r in per_seed["dagger"])
    return {"identical_weights": same, "seeds_whose_rule_checkpoint_is_round_1": rule_round_1}


def finishes_anywhere(runs_dir: Path, per_seed: dict[str, list[dict[str, Any]]]) -> dict:
    """Over every examined checkpoint of every run (not only the rule's): per arm, the cards
    read and the finished drives on each held-out track."""
    out = {}
    for arm in ARM_ORDER:
        cards = 0
        finished: dict[str, int] = {t: 0 for t in EXAM_V1.tracks[1:]}
        for r in per_seed[arm]:
            for path in sorted((runs_dir / r["run_id"] / "exams").glob("unit_*.json")):
                card = json.loads(path.read_text(encoding="utf-8"))
                cards += 1
                for t in card["tracks"]:
                    if t["track"] in finished:
                        finished[t["track"]] += sum(bool(e["completed"]) for e in t["episodes"])
        out[arm] = {"checkpoints": cards, "finished_drives": finished}
    return out


def training_track_numbers(card: dict[str, Any]) -> dict[str, float | None]:
    """The training-track exam numbers of a card: median best lap, median smoothness and the
    median of the episodes' mean speeds."""
    part = next(t for t in card["tracks"] if t["track"] == TRAINING_TRACK)
    speeds = [e["mean_speed"] for e in part["episodes"]]
    return {
        "lap_s": part["aggregate"]["median_best_lap_s"],
        "smoothness": part["aggregate"]["median_smoothness"],
        "mean_speed": float(np.median(speeds)),
    }


def can_training_tell(runs_dir: Path, per_seed: dict[str, list[dict[str, Any]]]) -> dict:
    """Spearman's rho between held-out P and each training-track number at the rule
    checkpoints that lap (T = 1): over all such networks and over the teacher methods'."""
    rows = []
    for arm in ARM_ORDER:
        for r in per_seed[arm]:
            if r["rule"]["T"] < 1:
                continue
            path = runs_dir / r["run_id"] / "exams" / f"unit_{r['rule']['unit']}.json"
            numbers = training_track_numbers(json.loads(path.read_text(encoding="utf-8")))
            rows.append({"arm": arm, "seed": r["seed"], "P": r["rule"]["P"], **numbers})
    out: dict[str, Any] = {}
    for group, arms in (("all", ARM_ORDER), ("teacher", TEACHER_ARMS)):
        sel = [x for x in rows if x["arm"] in arms]
        out[group] = {"networks": len(sel)}
        for key in ("lap_s", "smoothness", "mean_speed"):
            rho = rank_correlation([x[key] for x in sel], [x["P"] for x in sel])
            out[group][key] = None if rho is None else _r(rho, 3)
    return out


def teacher_tracks(per_seed: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """For each arm, how many seeds' rule checkpoints finish each held-out track at least once,
    and how many have P >= 0.5 (the upper cluster)."""
    out = {}
    for arm in ARM_ORDER:
        rows = per_seed[arm]
        tracks = sorted(rows[0]["rule"]["tracks"])
        out[arm] = {
            "seeds_finishing": {
                t: sum(r["rule"]["tracks"][t]["completion"] > 0 for r in rows) for t in tracks
            },
            "seeds_with_P_at_least_0.5": sum(r["rule"]["P"] >= 0.5 for r in rows),
            "seeds_finishing_beyond_the_mirror": sum(
                any(
                    v["completion"] > 0
                    for t, v in r["rule"]["tracks"].items()
                    if t != "train_loop_01_mirror"
                )
                for r in rows
            ),
            "best_hairpin_progress": _r(
                max(r["rule"]["tracks"][FAILURE_TRACK]["progress"] for r in rows)
            ),
        }
    return out


def analyse(runs_dir: Path, datasets_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    per_seed = results["per_seed"]
    pick = best_generaliser(per_seed)
    failure = inspect_failure(runs_dir, pick["run_id"], pick["unit"], FAILURE_TRACK)
    dataset = DemoDataset.load(find_dataset(datasets_dir, results["design"]["dataset"]))
    cover = coverage(failure, dataset, FAILURE_TRACK)
    drawing = {"failure": failure.pop("_drive"), "expert": cover.pop("_expert")}
    made = {
        "note": "post hoc (ADR-072): chosen after the pre-registered results; not evidence",
        "made_from": results["made_from"],
        "failure_teacher": {"picked": pick, **failure},
        "coverage": cover,
        "tightest_bend_radius_m": tightest_bends(),
        "never_lapped": never_lapped(runs_dir, per_seed),
        "dagger_rounds": dagger_rounds(runs_dir, per_seed),
        "lap_cost_with_finding": lap_cost(runs_dir, per_seed),
        "imitation_loss": imitation_loss(runs_dir, per_seed),
        "imitation_by_epoch": imitation_by_epoch(runs_dir, per_seed),
        "dagger_round_one": dagger_round_one(runs_dir, per_seed),
        "finishes_at_any_checkpoint": finishes_anywhere(runs_dir, per_seed),
        "hairpin_ends": hairpin_ends(runs_dir, per_seed),
        "can_the_training_track_tell": can_training_tell(runs_dir, per_seed),
        "tracks_finished": teacher_tracks(per_seed),
    }
    return made, drawing


# ── figure ──────────────────────────────────────────────────────────────────────────────────

NET, EXPERT = "#257de0", "#6b6b6b"  # palette slot 1 for the network; neutral for the reference
INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def draw_figure(made: dict[str, Any], drawing: dict[str, Any]) -> None:
    """S7_failure.png: left, the hairpin drive on the track map (network and expert from the
    same start, the crash marked); right, steering against time, the network's action and the
    expert's label for the same states."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    f, e = drawing["failure"], drawing["expert"]
    track: Track = f["track"]
    info = made["failure_teacher"]
    fig = plt.figure(figsize=(10, 4.8))
    grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.25), hspace=0.35)
    ax1 = fig.add_subplot(grid[:, 0])
    ax_steer = fig.add_subplot(grid[0, 1])
    ax_throttle = fig.add_subplot(grid[1, 1], sharex=ax_steer)

    for edge in (track.left, track.right):
        closed = np.vstack([edge, edge[:1]])
        ax1.plot(closed[:, 0], closed[:, 1], color=INK_2, linewidth=0.8)
    ax1.plot(e["x"], e["y"], color=EXPERT, linewidth=1.5, linestyle="--", label="expert")
    ax1.plot(f["x"], f["y"], color=NET, linewidth=2.5, label="network")
    ax1.plot(f["x"][-1], f["y"][-1], marker="X", color=INK, markersize=9, linestyle="none")
    ax1.annotate("crash", (f["x"][-1], f["y"][-1]), xytext=(8, 6), textcoords="offset points")
    pad = 30.0  # metres around the network's drive
    ax1.set_xlim(f["x"].min() - pad, f["x"].max() + pad)
    ax1.set_ylim(f["y"].min() - pad, f["y"].max() + pad)
    ax1.set_aspect("equal")
    ax1.set_xticks([])
    ax1.set_yticks([])
    for side in ("left", "bottom"):
        ax1.spines[side].set_visible(False)
    ax1.legend(frameon=False, loc="lower left")
    end = info["end"]
    ax1.set_title(
        f"{FAILURE_TRACK}, start {info['start_index'] + 1}: "
        f"a {end['bend_radius_m']:.1f} m {end['bend_turns']} hairpin",
        loc="left",
        color=INK,
    )

    t = np.arange(f["steps"]) / FPS
    for ax, col, title, ylabel in (
        (ax_steer, 0, "steering", "steer (−1 left, +1 right)"),
        (ax_throttle, 1, "throttle", "throttle (−1 brake, +1 accelerate)"),
    ):
        ax.axhline(0, color=GRID, linewidth=1)
        ax.plot(t, f["label"][:, col], color=EXPERT, linewidth=1.5, linestyle="--")
        ax.plot(t, f["action"][:, col], color=NET, linewidth=2)
        ax.set_ylim(-1.1, 1.1)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_title(
            f"{title}: the network and the expert's label for the same state",
            loc="left",
            color=INK,
            fontsize=9,
        )
    ax_throttle.set_xlabel("time since the start (s)")
    ax_steer.tick_params(labelbottom=False)
    pick = info["picked"]
    fig.text(
        0.01,
        0.015,
        f"{pick['arm']} seed {pick['seed']}, checkpoint {pick['unit']}: S7's best generaliser "
        f"(held-out progress 1.0). Its teacher never steered harder than "
        f"{made['coverage']['dataset_max_abs_steer']:.2f}.\n"
        "Solid: the network. Dashed: the scripted expert (map: its own drive from the same "
        "start; right: its label for the network's states).",
        color=INK_2,
        fontsize=7.5,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.17, wspace=0.18)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "S7_failure.png", dpi=150)
    plt.close(fig)
    print(f"figure: {(FIGURES_DIR / 'S7_failure.png').relative_to(ROOT)}")


def draw_imitation_epochs(made: dict[str, Any]) -> None:
    """S7_imitation_epochs.png: imitation's held-out P (median and IQR over the seeds) and the
    seeds lapping the training loop at every examined epoch, with each seed's rule epoch."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    info = made["imitation_by_epoch"]
    rows = [x for x in info["by_epoch"] if x["epoch"] >= 1]  # a log axis has no epoch 0
    epoch = np.array([x["epoch"] for x in rows])
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9, 4.8), sharex=True, gridspec_kw={"height_ratios": (2.2, 1)}
    )
    ax1.fill_between(
        epoch,
        [x["P_q1"] for x in rows],
        [x["P_q3"] for x in rows],
        step="post",
        color=NET,
        alpha=0.18,
        linewidth=0,
    )
    ax1.step(epoch, [x["P_median"] for x in rows], where="post", color=NET, linewidth=2)
    rule = [s["rule_epoch"] for s in info["per_seed"].values()]
    for e in sorted(set(rule)):
        ax1.plot([e], [1.06], marker="v", color=INK, markersize=4 + 2 * rule.count(e))
    ax1.text(1.0, 1.13, "▼ the rule's epoch (marker size = seeds)", color=INK_2, fontsize=8)
    ax1.set_ylim(0, 1.2)
    ax1.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_ylabel("held-out progress P")
    ax1.grid(axis="y", color=GRID, linewidth=0.6)
    ax1.set_title(
        "Imitation, seeds 10-19: held-out progress at every examined epoch", loc="left", color=INK
    )
    ax2.step(epoch, [x["seeds_lapping"] for x in rows], where="post", color=INK_2, linewidth=1.5)
    ax2.set_ylim(0, 10.5)
    ax2.set_yticks([0, 5, 10])
    ax2.set_ylabel("seeds with T = 1", fontsize=8)
    ax2.set_xscale("log")
    ax2.set_xlim(0.9, 320)
    ax2.set_xlabel("epoch (log scale)")
    ax2.grid(axis="y", color=GRID, linewidth=0.6)
    for ax in (ax1, ax2):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.text(
        0.01,
        0.01,
        "Line: median over the 10 seeds; band: IQR. Post hoc: drawn after the pre-registered "
        "results were known.",
        color=INK_2,
        fontsize=7.5,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURES_DIR / "S7_imitation_epochs.png", dpi=150)
    plt.close(fig)
    print(f"figure: {(FIGURES_DIR / 'S7_imitation_epochs.png').relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    parser.add_argument("--datasets-dir", default=str(DEFAULT_DATASETS_DIR))
    parser.add_argument("--figures", action="store_true", help="draw the figures (matplotlib)")
    args = parser.parse_args()
    made, drawing = analyse(Path(args.runs_dir), Path(args.datasets_dir))
    OUT_FILE.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT_FILE.relative_to(ROOT)}")
    f = made["failure_teacher"]
    print(
        f"failure 1: {f['picked']['arm']} s{f['picked']['seed']} unit {f['unit']}, {f['track']} "
        f"start {f['start_index']}: {f['replay']['status']} after {f['replay']['steps']} steps, "
        f"same as the card: {f['same_as_the_card']}"
    )
    for g in made["never_lapped"]:
        print(
            f"never lapped: {g['arm']} s{g['seed']}, first finish in generation "
            f"{g['first_generation_with_a_finish']}, max finished share {g['max_finished_share']}"
        )
    print(f"can the training track tell: {made['can_the_training_track_tell']}")
    if args.figures:
        draw_figure(made, drawing)
        draw_imitation_epochs(made)


if __name__ == "__main__":
    main()
