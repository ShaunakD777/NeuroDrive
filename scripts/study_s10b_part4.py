"""Study S10b part 4: is the expert hard to copy because it sees more, or because its pedal is
sharper? (limitation L11.4).

Run from the repository root:

    uv run python scripts/study_s10b_part4.py --datasets               # the 21 labellings
    uv run python scripts/study_s10b_part4.py --train --workers 11     # the 40 clones (~30 min)
    uv run python scripts/study_s10b_part4.py                          # only analyse

Design and predictions: limitation L11.4's Brief and docs/studies/S10b.md part 4, written before
any run.

**The states** are those of the expert dataset S10's imitation learned from (39,338 frames, 20
drives of ``train_loop_01``). They are labelled four ways, so that no difference can come from
other drives:

* ``expert``: the stored labels (the scripted expert, which sees its place on the road and the
  bends ahead: more than the 7 sensor numbers);
* ``expert_soft``: the same expert with its speed gain lowered until its throttle reaches +-1 no
  more often than the GA networks' does on these states (a soft pedal);
* ``ga``: S10's GA network of seed k (the one S10's GA -> student copied), which sees only the 7
  numbers;
* ``ga_sharp``: that network's steering, and its throttle stretched around its own median,
  clip(c + g (a - c), -1, 1), with g set so that the throttle reaches +-1 as often as the
  expert's does (a sharp pedal).

Each labelling of seed k is cloned with S10's imitation config of seed k (100 epochs, examined
every 5th), so the four clones of one seed start from the same network, see the frames in the
same order and hold back the same 4 drives. The **unexplained share** U of each action is the
clone's mean squared error on the held-back frames divided by the labels' variance there. The
**floor** answers each held-back frame with the mean label of its 5 nearest training frames on
standardised inputs: what any function of the 7 numbers could at best do, estimated without
training. Results go to docs/studies/S10b_results.json under ``part4``.
"""

import os

# One thread per process: the runs go side by side, one per core. Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from dataclasses import replace  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from types import ModuleType  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from neurodrive.core.nn.forward import predict  # noqa: E402
from neurodrive.env.experts import DEFAULT_EXPERT  # noqa: E402
from neurodrive.env.track import Track  # noqa: E402
from neurodrive.experiment.config import resolved  # noqa: E402
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR, TRAINING_TRACK  # noqa: E402
from neurodrive.experiment.runner import learner_from_config, resume  # noqa: E402
from neurodrive.experiment.store import RunStore, _git_info  # noqa: E402
from neurodrive.experiment.teachers import network_teacher  # noqa: E402
from neurodrive.learn.supervised.demos import (  # noqa: E402
    DEFAULT_DATASETS_DIR,
    RELABELLED_TEACHER,
    DemoDataset,
    find_dataset,
    relabel_dataset,
    save_dataset,
    straight_share,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S10b_results.json"
S10_RESULTS = ROOT / "docs" / "studies" / "S10_results.json"
STUDY = "S10b"
PART = "part4"
SEEDS = tuple(range(20, 30))  # S10's
LABELS = ("expert", "expert_soft", "ga", "ga_sharp")
PART4_TAGS = ("s10b-clone_",)
EPOCHS = 100
EVERY = 5  # a checkpoint and an exam every 5th epoch
SAT = 0.99  # a label at or beyond +-0.99 counts as "at full pedal" (tanh never reaches 1)
PROBE_GAIN = 1e-3  # a gain so small that no throttle is clipped: throttle / gain = the speed error
NEAR = 5  # the floor's neighbours
ACTIONS = ("steer", "throttle")
ALLOWED = frozenset({"tag", "training.epochs", "checkpoint_every", "data.dataset", "data.sha256"})


@cache
def script(name: str) -> ModuleType:
    """Another study script of this folder, loaded by path, once (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def s7() -> ModuleType:
    return script("study_s7")


def s10() -> ModuleType:
    return script("study_s10")


def s10b() -> ModuleType:
    return script("study_s10b")


def s13() -> ModuleType:
    return script("study_s13")


def tag_of(label: str, seed: int) -> str:
    return f"s10b-clone_{label}-s{seed}"


def dataset_tag(label: str, seed: int) -> str | None:
    """The tag of a labelling's dataset; None for the stored expert dataset."""
    return {
        "expert": None,
        "expert_soft": "s10b4-soft",
        "ga": f"s10b4-ga-s{seed}",
        "ga_sharp": f"s10b4-gasharp-s{seed}",
    }[label]


def source() -> DemoDataset:
    return DemoDataset.load(find_dataset(DEFAULT_DATASETS_DIR, s10().DATASET))


def training_track() -> Track:
    return Track.from_json(DEFAULT_TRACKS_DIR / f"{TRAINING_TRACK}.json")


def full_share(throttle: np.ndarray) -> float:
    """The share of throttle labels at full pedal, |a| >= 0.99."""
    return float(np.mean(np.abs(throttle) >= SAT))


# ── the labellings ──────────────────────────────────────────────────────────────────────────


def ga_teachers(runs_dir: Path) -> dict[int, Any]:
    """S10's GA network of each seed: S8a's run at S10's lap-rule checkpoint within 10 M, which
    S10's GA -> student copied (checked against S10's stored unit)."""
    runs = s10().find_runs(runs_dir)["arms"]["ga"]
    stored = {r["seed"]: r for r in json.loads(S10_RESULTS.read_text("utf-8"))["per_seed"]["ga"]}
    out = {}
    for k in SEEDS:
        unit = s10().pick(s10().read_points(RunStore.open(runs[k])), "lap")["unit"]
        if unit != stored[k]["lap"]["unit"]:
            raise SystemExit(f"seed {k}: the GA checkpoint {unit} is not S10's")
        out[k] = network_teacher(runs[k], unit)
    return out


def soft_gain(data: DemoDataset, track: Track, target: float) -> tuple[float, dict[str, Any]]:
    """The largest speed gain (to 3 significant figures, rounded down) at which the expert's
    throttle reaches full pedal on at most ``target`` of the frames.

    The expert's throttle is clip(g * e, -1, 1) with e = v_ref - v its speed error. With a probe
    gain of 0.001 nothing is clipped, so e = throttle / 0.001. Allowing m = floor(target * F)
    frames at full pedal needs g * |e|_(m+1) < 0.99, |e|_(m+1) the (m+1)-th largest |e|."""
    probe = relabel_dataset(track, data, replace(DEFAULT_EXPERT, speed_gain=PROBE_GAIN))
    error = np.sort(np.abs(probe.label[:, 1] / PROBE_GAIN))[::-1]
    if not np.all(np.abs(probe.label[:, 1]) < 1.0):
        raise SystemExit("the probe gain clipped a throttle label")
    m = math.floor(target * data.n_frames)
    limit = SAT / error[m]
    digits = 2 - math.floor(math.log10(limit))  # 3 significant figures
    gain = math.floor(limit * 10**digits) / 10**digits
    if gain >= limit:  # exactly on the limit: one step of the last figure lower
        gain = (math.floor(limit * 10**digits) - 1) / 10**digits
    return gain, {"max_speed_error": float(error[0]), "allowed_frames": m, "limit": limit}


def sharp_gain(throttle: np.ndarray, target: float) -> tuple[float, float]:
    """g of clip(c + g (a - c), -1, 1), c the median of a, at which the share at full pedal first
    reaches ``target`` (bisection on g in [1, 10^6], 100 halvings; the share only grows with g)."""
    c = float(np.median(throttle))
    lo, hi = 1.0, 1e6
    for _ in range(100):
        mid = math.sqrt(lo * hi)
        if full_share(np.clip(c + mid * (throttle - c), -1.0, 1.0)) >= target:
            hi = mid
        else:
            lo = mid
    return hi, c


def relabelled(data: DemoDataset, label: np.ndarray, teacher: dict[str, Any]) -> DemoDataset:
    """``data``'s states with new labels, as ``relabel_dataset`` writes them (ADR-121)."""
    meta = {k: v for k, v in data.meta.items() if k not in folder_keys()}
    meta.update(
        {
            "teacher": {"kind": RELABELLED_TEACHER, **teacher, "driver": data.meta["teacher"]},
            "relabelled_from": data.meta["dataset_id"],
            "teacher_queries": data.n_frames,
            "straight_share": straight_share(label),
        }
    )
    return replace(data, meta=meta, label=label)


def folder_keys() -> tuple[str, ...]:
    """What ``save_dataset`` writes about one folder (a relabelled copy must not inherit it)."""
    from neurodrive.learn.supervised import demos

    return demos._OF_ONE_FOLDER


def existing(tag: str) -> Path | None:
    try:
        return find_dataset(DEFAULT_DATASETS_DIR, f"{RELABELLED_TEACHER}-{tag}")
    except FileNotFoundError:
        return None


def make_datasets(runs_dir: Path) -> dict[str, Any]:
    """The 21 labelled datasets (made once; a second call finds them), and the numbers that set
    the two gains."""
    data, track = source(), training_track()
    same = relabel_dataset(track, data, DEFAULT_EXPERT)
    if not np.array_equal(same.label, data.label):
        raise SystemExit("the expert relabelling its own states does not give the stored labels")
    teachers = ga_teachers(runs_dir)
    ga = {k: np.clip(predict(t.network, data.observation), -1.0, 1.0) for k, t in teachers.items()}
    expert_share = full_share(data.label[:, 1])
    ga_shares = {k: full_share(a[:, 1]) for k, a in ga.items()}
    target = float(np.median(list(ga_shares.values())))
    gain, why = soft_gain(data, track, target)
    out: dict[str, Any] = {
        "expert_relabels_itself": True,
        "expert_full_share": expert_share,
        "ga_full_share": ga_shares,
        "soft": {"target": target, "speed_gain": gain, **why},
        "sharp": {},
        "datasets": {},
    }
    provenance = _git_info()
    if existing("s10b4-soft") is None:
        soft = relabel_dataset(track, data, replace(DEFAULT_EXPERT, speed_gain=gain))
        save_dataset(soft, DEFAULT_DATASETS_DIR, "s10b4-soft", provenance)
    soft = DemoDataset.load(existing("s10b4-soft"))  # type: ignore[arg-type]
    out["soft"]["full_share"] = full_share(soft.label[:, 1])
    if out["soft"]["full_share"] > target:
        raise SystemExit("the soft expert reaches full pedal more often than allowed")
    for k in SEEDS:
        g, c = sharp_gain(ga[k][:, 1], expert_share)
        sharp = ga[k].copy()
        sharp[:, 1] = np.clip(c + g * (ga[k][:, 1] - c), -1.0, 1.0)
        out["sharp"][str(k)] = {"gain": g, "centre": c, "full_share": full_share(sharp[:, 1])}
        if abs(out["sharp"][str(k)]["full_share"] - expert_share) > 0.001:
            raise SystemExit(f"seed {k}: the sharp pedal misses the expert's share")
        source_params = teachers[k].source
        made = {
            "ga": (ga[k], {"labeller": "network", "network": source_params}),
            "ga_sharp": (
                sharp,
                {
                    "labeller": "network",
                    "network": source_params,
                    "sharpened": {"gain": g, "centre": c},
                },
            ),
        }
        for label, (y, teacher) in made.items():
            tag = dataset_tag(label, k)
            assert tag is not None
            if existing(tag) is None:
                save_dataset(relabelled(data, y, teacher), DEFAULT_DATASETS_DIR, tag, provenance)
    for label in LABELS:
        for k in SEEDS:
            out["datasets"][f"{label}-s{k}"] = dataset_id(label, k)
    print(
        f"expert full pedal {expert_share:.3f}; GA median {target:.4f}; soft gain {gain} "
        f"({out['soft']['full_share']:.4f}); sharp gains "
        + ", ".join(f"{v['gain']:.1f}" for v in out["sharp"].values())
    )
    return out


def dataset_id(label: str, seed: int) -> str:
    tag = dataset_tag(label, seed)
    if tag is None:
        return s10().DATASET
    path = existing(tag)
    if path is None:
        raise SystemExit(f"dataset {tag} is missing; --datasets")
    return path.name


# ── the clones ──────────────────────────────────────────────────────────────────────────────


def clone_config(label: str, seed: int) -> dict[str, Any]:
    """S10's imitation config of seed k with 100 epochs, an exam every 5th, the labelling's
    dataset and the tag (checked)."""
    twin = resolved(s10().study_config("imitation", seed))
    data = json.loads(json.dumps(twin))
    data["tag"] = tag_of(label, seed)
    data["training"]["epochs"] = EPOCHS
    data["checkpoint_every"] = EVERY
    data["data"]["dataset"] = dataset_id(label, seed)
    data["data"]["sha256"] = None
    extra = s13().changed_keys(twin, data) - ALLOWED
    if extra:
        raise ValueError(f"a clone's config changes more than it may: {sorted(extra)}")
    return data


def _train_job(job: tuple[str, str, str, dict[str, Any]]) -> str:
    """Train one clone, or finish its killed run (``nd resume``). A function of this script, so
    the worker pool can find it."""
    tag, sweep_id, folder, data = job
    runs_dir = Path(folder)
    unfinished = [p for s, p in s10b().study_runs(runs_dir).get(tag, []) if s != "completed"]
    if unfinished:
        store = RunStore.open(unfinished[0])
        learner = learner_from_config(store.read_config(), runs_dir=runs_dir, run=store.path)
        resume(learner, store)
    else:
        store = s13().train_from(data, runs_dir, {"sweep": sweep_id, "study": STUDY})
    last = store.read_metrics()[-1]
    return f"{tag}: {store.path.name}, val loss {last['val_loss']:.5f}"


def train(runs_dir: Path, workers: int) -> None:
    found, when = s10b().study_runs(runs_dir), f"{datetime.now(UTC):%Y%m%d-%H%M%S}"
    jobs = [
        (tag_of(label, k), f"{when}-s10b-part4", str(runs_dir), clone_config(label, k))
        for label in LABELS
        for k in SEEDS
        if s10b().done(found, tag_of(label, k)) is None
    ]
    print(f"{datetime.now():%H:%M:%S} {len(jobs)} runs, {workers} workers", flush=True)
    failed = 0
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_train_job, job): job[0] for job in jobs}
        for future in as_completed(futures):
            if (error := future.exception()) is not None:
                failed += 1
                print(f"FAILED {futures[future]}: {error!r}", flush=True)
            else:
                print(f"{datetime.now():%H:%M:%S} {future.result()}", flush=True)
    if failed:
        raise SystemExit(f"{failed} runs failed; run the same command again to finish them")


def find_main(runs_dir: Path) -> dict[str, dict[int, Path]]:
    found = s10b().study_runs(runs_dir)
    out: dict[str, dict[int, Path]] = {label: {} for label in LABELS}
    for label in LABELS:
        for k in SEEDS:
            path = s10b().done(found, tag_of(label, k))
            if path is None:
                raise SystemExit(f"missing or unfinished: {tag_of(label, k)}; --train")
            out[label][k] = path
    return out


# ── the measures ────────────────────────────────────────────────────────────────────────────


def unexplained(error: np.ndarray, label: np.ndarray) -> list[float]:
    """U per action: the sum of squared errors over the sum of squared deviations from the
    labels' mean (both over the same frames)."""
    sse = np.sum(error**2, axis=0)
    sst = np.sum((label - label.mean(axis=0)) ** 2, axis=0)
    return [float(v) for v in sse / sst]


def floor(data: DemoDataset, held: list[int]) -> dict[str, Any]:
    """The floor on the held-back frames: each answered with the mean label of its 5 nearest
    training frames (inputs standardised by their spread over all frames)."""
    scale = data.observation.std(axis=0)
    z = data.observation / scale
    is_val = np.isin(data.episode, held)
    train_z, train_y = z[~is_val], data.label[~is_val]
    val_z, val_y = z[is_val], data.label[is_val]
    guess = np.empty_like(val_y)
    norms = np.sum(train_z**2, axis=1)
    for start in range(0, len(val_z), 200):  # 200 x 31,000 distances at a time, 50 MB
        block = val_z[start : start + 200]
        d2 = norms[None, :] - 2.0 * block @ train_z.T + np.sum(block**2, axis=1)[:, None]
        nearest = np.argpartition(d2, NEAR, axis=1)[:, :NEAR]
        guess[start : start + len(block)] = train_y[nearest].mean(axis=1)
    return {
        "U": unexplained(val_y - guess, val_y),
        "mse": [float(v) for v in np.mean((val_y - guess) ** 2, axis=0)],
        "frames": int(is_val.sum()),
    }


def read_clone(path: Path, data: DemoDataset, check: bool) -> dict[str, Any]:
    """U of both actions at the last epoch from the run's own metrics, the floor on the same
    frames, and the exam's T and L at the last checkpoint. ``check``: recompute U from the
    checkpoint once and require the run's numbers."""
    store = RunStore.open(path)
    meta = store.read_meta()
    held = meta["dataset"]["val_episodes"]
    if meta["dataset"]["id"] != data.meta["dataset_id"]:
        raise SystemExit(f"{path.name} learned from {meta['dataset']['id']}")
    last = store.read_metrics()[-1]
    if last["unit"] != EPOCHS:
        raise SystemExit(f"{path.name} ended at epoch {last['unit']}")
    is_val = np.isin(data.episode, held)
    y = data.label[is_val]
    var = np.mean((y - y.mean(axis=0)) ** 2, axis=0)
    u = [last[f"val_loss_{a}"] / float(var[i]) for i, a in enumerate(ACTIONS)]
    if check:
        answer = predict(store.load_checkpoint(EPOCHS), data.observation[is_val])
        again = unexplained(answer - y, y)
        if not np.allclose(again, u, rtol=1e-9, atol=0.0):
            raise SystemExit(f"{path.name}: U from the checkpoint {again} differs from {u}")
    exam = store.load_exam(EPOCHS).training
    return {
        "run_id": path.name,
        "val_episodes": held,
        "U": u,
        "label_variance": [float(v) for v in var],
        "floor": floor(data, held),
        "T": exam["completion_rate"],
        "L": exam["median_best_lap_s"],
    }


def per_action(rows: dict[str, list[dict[str, Any]]], key: str) -> dict[str, dict[str, list]]:
    """{label: {action: [value per seed]}} of U (``key`` "U") or the floor's U ("floor")."""
    out: dict[str, dict[str, list[float]]] = {}
    for label in LABELS:
        out[label] = {}
        for i, a in enumerate(ACTIONS):
            pick = (lambda r, i=i: r["U"][i]) if key == "U" else (lambda r, i=i: r["floor"]["U"][i])
            out[label][a] = [pick(r) for r in rows[label]]
    return out


def judge(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """I1-I3 by the rules of S10b.md part 4, and each cause's part of the throttle gap."""
    seed = s10b().s11().BOOTSTRAP_SEED
    u, f = per_action(rows, "U"), per_action(rows, "floor")
    paired = s7().paired
    i1 = {a: paired(f["expert"][a], f["ga"][a], seed) for a in ACTIONS}
    i1["holds"] = all(i1[a]["ci"][0] > 0.0 for a in ACTIONS)
    sharp = paired(u["ga_sharp"]["throttle"], u["ga"]["throttle"], seed)
    soft = paired(u["expert_soft"]["throttle"], u["expert"]["throttle"], seed)
    i2 = {
        "holds": sharp["ci"][0] > 0.0 and soft["ci"][1] < 0.0,
        "ga_sharp_minus_ga": sharp,
        "expert_soft_minus_expert": soft,
    }
    i3 = {
        "throttle_soft_expert_minus_ga": paired(
            u["expert_soft"]["throttle"], u["ga"]["throttle"], seed
        ),
        "steer_expert_minus_ga": paired(u["expert"]["steer"], u["ga"]["steer"], seed),
    }
    i3["holds"] = all(v["ci"][0] > 0.0 for v in i3.values())
    gap = paired(u["expert"]["throttle"], u["ga"]["throttle"], seed)
    parts = {
        "gap_expert_minus_ga": gap,
        "pedal_expert_minus_soft": paired(
            u["expert"]["throttle"], u["expert_soft"]["throttle"], seed
        ),
        "rest_soft_minus_ga": i3["throttle_soft_expert_minus_ga"],
        "floor_gap_expert_minus_ga": i1["throttle"],
    }
    return {"I1": i1, "I2": i2, "I3": i3, "throttle_parts": parts}


def failure(rows: dict[str, list[dict[str, Any]]], data: DemoDataset, runs_dir: Path) -> dict:
    """The expert clone with the highest throttle U (ties: the lowest seed); on its held-back
    frames, the one-second window (30 frames of one drive) with the largest summed squared
    throttle error: speed, the expert's throttle, the clone's and the floor's answers there."""
    i, r = max(enumerate(rows["expert"]), key=lambda c: (c[1]["U"][1], -c[0]))
    store = RunStore.open(runs_dir / r["run_id"])
    is_val = np.isin(data.episode, r["val_episodes"])
    idx = np.flatnonzero(is_val)
    answer = predict(store.load_checkpoint(EPOCHS), data.observation[idx])
    sq = (answer[:, 1] - data.label[idx, 1]) ** 2
    best, where = -1.0, 0
    for j in range(len(idx) - 29):
        if data.episode[idx[j]] != data.episode[idx[j + 29]]:
            continue
        total = float(sq[j : j + 30].sum())
        if total > best:
            best, where = total, j
    w = idx[where : where + 30]
    a = answer[where : where + 30]
    return {
        "seed": SEEDS[i],
        "run_id": r["run_id"],
        "U_throttle": r["U"][1],
        "episode": int(data.episode[w[0]]),
        "first_step": int(data.step[w[0]]),
        "speed_mps": [round(float(data.v[w].min()), 2), round(float(data.v[w].max()), 2)],
        "expert_throttle": [round(float(x), 3) for x in data.label[w, 1][::5]],
        "clone_throttle": [round(float(x), 3) for x in a[::5, 1]],
        "window_sse": best,
    }


def summary(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    band = s7().band
    out = {}
    for label in LABELS:
        rs = rows[label]
        out[label] = {
            **{f"U_{a}": band([r["U"][i] for r in rs]) for i, a in enumerate(ACTIONS)},
            **{f"floor_{a}": band([r["floor"]["U"][i] for r in rs]) for i, a in enumerate(ACTIONS)},
            "T": band([r["T"] for r in rs]),
            "finish_all": sum(r["T"] >= 1.0 for r in rs),
            "L": band([r["L"] for r in rs if r["L"] is not None])
            if any(r["L"] is not None for r in rs)
            else None,
        }
    return out


def analyse(runs_dir: Path, labelling: dict[str, Any] | None) -> dict[str, Any]:
    found = find_main(runs_dir)
    datasets = {
        (label, k): DemoDataset.load(find_dataset(DEFAULT_DATASETS_DIR, dataset_id(label, k)))
        for label in LABELS
        for k in SEEDS
    }
    rows = {
        label: [
            read_clone(found[label][k], datasets[(label, k)], check=k == SEEDS[0]) for k in SEEDS
        ]
        for label in LABELS
    }
    for k_i, k in enumerate(SEEDS):  # one seed's four clones hold back the same drives
        held = {tuple(rows[label][k_i]["val_episodes"]) for label in LABELS}
        if len(held) != 1:
            raise SystemExit(f"seed {k}: the clones held back different drives")
    old = json.loads(RESULTS_FILE.read_text(encoding="utf-8")) if RESULTS_FILE.is_file() else {}
    made = {
        "design": {
            "seeds": list(SEEDS),
            "labels": list(LABELS),
            "dataset": s10().DATASET,
            "epochs": EPOCHS,
            "checkpoint_every": EVERY,
            "full_pedal": SAT,
            "neighbours": NEAR,
            "bootstrap": {"resamples": 10_000, "seed": s10b().s11().BOOTSTRAP_SEED},
        },
        "labelling": labelling if labelling is not None else (old.get(PART) or {}).get("labelling"),
        "checks": {
            "configs_only_allowed_keys": len(LABELS) * len(SEEDS),
            "same_held_back_drives": len(SEEDS),
            "U_recomputed_from_checkpoint": len(LABELS),
        },
        "database": s10b().database_check(runs_dir, PART4_TAGS),
        "per_seed": {
            label: [{"seed": k, **r} for k, r in zip(SEEDS, rows[label], strict=True)]
            for label in LABELS
        },
        "labels": summary(rows),
        "predictions": judge(rows),
        "failure": failure(rows, datasets[("expert", SEEDS[0])], runs_dir),
    }
    for label in LABELS:  # every stored config is the one the script makes
        for k in SEEDS:
            stored = RunStore.open(found[label][k]).read_config()
            if s13().changed_keys(clone_config(label, k), stored) - {"data.sha256"}:
                raise SystemExit(f"{tag_of(label, k)}: its config is not the script's")
    data = {**old, "study": STUDY, PART: made}
    text = json.dumps(data, indent=1, sort_keys=True, allow_nan=False)
    RESULTS_FILE.write_text(text + "\n", encoding="utf-8")
    print_results(made)
    return made


def print_results(made: dict[str, Any]) -> None:
    for label, s in made["labels"].items():
        print(
            f"{label}: U steer {s['U_steer']['median']:.4f}, throttle "
            f"{s['U_throttle']['median']:.4f}; floor steer {s['floor_steer']['median']:.4f}, "
            f"throttle {s['floor_throttle']['median']:.4f}; finish all {s['finish_all']}/10"
        )
    for name in ("I1", "I2", "I3"):
        print(f"{name}: {'holds' if made['predictions'][name]['holds'] else 'does not hold'}")


def save_labelling(labelling: dict[str, Any]) -> None:
    old = json.loads(RESULTS_FILE.read_text(encoding="utf-8")) if RESULTS_FILE.is_file() else {}
    data = {**old, "study": STUDY, PART: {**(old.get(PART) or {}), "labelling": labelling}}
    text = json.dumps(data, indent=1, sort_keys=True, allow_nan=False)
    RESULTS_FILE.write_text(text + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", action="store_true", help="make the labelled datasets")
    parser.add_argument("--train", action="store_true", help="make the missing clones")
    parser.add_argument("--skip-analysis", action="store_true", help="stop after the steps asked")
    parser.add_argument("--workers", type=int, default=11, help="processes at once")
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    labelling = make_datasets(runs_dir) if args.datasets else None
    if args.train:
        train(runs_dir, args.workers)
    if args.skip_analysis:
        if labelling is not None:
            save_labelling(labelling)
        return
    analyse(runs_dir, labelling)


if __name__ == "__main__":
    main()
