"""Study S1c: the hand-wired Phase 1 driver with its stuck knobs freed, one part per limitation.

S1c is shared by the Phase 1 limitation tasks (ADR-100): each task adds a part, with its own
predictions written into ``docs/studies/S1c.md`` before its runs, and never changes an earlier
part. Every part's numbers go under their own key of ``docs/studies/S1c_results.json``.

**Part 1, braking (limitation L1.1).** Can a hand-wired driver finish half-size Monza once it can
brake? Beside the S1 steering neuron, steer = tanh(-12 · d_left + 12 · d_right), a second neuron
sets the throttle from the centre ray c (distance ahead / 50 m) and the speed v (speed / 30 m/s):

    throttle = tanh(w_c · c + w_v · v + b)

Together they are a 7 → 2 network (``experiment/baselines.two_neurons_network``). The throttle is
zero at the *aim speed* 30 · (w_c · c + b) / (-w_v) m/s: below it the car accelerates, above it
it brakes, and it falls with the free road ahead.

**Part 2, the stretched sigmoid (limitation L1.2).** S1's steering neuron with its sigmoid output
stretched from 0…1 to −1…1, steer = 2σ(z) − 1, which equals tanh(z / 2). ``--sigmoid`` drives it
beside the plain sigmoid and beside tanh with half its weights, on the loop and on Monza, and
takes four Driving Exams (about 4 minutes).

**Part 3, steering inputs (limitation L1.3).** S1's steering neuron with one more number at a
time (a bias, or a weight on the centre ray, the speed, the ±30° rays or the heading error), at a
fixed throttle: ``--inputs`` finds each one's fastest safe throttle on ``monza_cw`` (about 10 min).

**Part 4, sensor noise (limitation L1.4).** The old neuron and the two-neuron driver behind the
noisy distance sensors of task 12.2 (``env/disturb.NoisySensors``), sigma 0.25 to 8 m, ten seeds a
level, on both training tracks: ``--noise`` (about 15 min) first reproduces S12's numbers.

**Part 5, physics values (limitation L1.5).** Four conclusions of Phase 1 and S1c driven again with
the car's grip, drag or brakes changed one at a time (``env/disturb.changed_car``): ``--physics``
(about 25 min) first reproduces the known numbers and S12's changed-car numbers.

**Part 6, starting speed (limitation L1.6).** The old neuron and the braking driver started at 0 to
30 m/s instead of from rest: ``--speeds`` (about 3 min).

**Part 7, the driven radius (limitation L1.7).** For every crash of S1b's baseline on Monza, the
radius of the path the car really drove beside S1b's centre-line radius, and the braking driver's
path through the same places: ``--radius`` (about 2 min).

Run from the repository root:

    uv run python scripts/study_s1c.py --drive          # part 1's drives, about 3 minutes
    uv run python scripts/study_s1c.py --baselines      # its two baseline runs and exam cards
    uv run python scripts/study_s1c.py --analyse        # post-hoc analysis, one replay
    uv run --with matplotlib python scripts/study_s1c.py --figures

``--drive`` (1) checks that the old neuron's S1, S1b and exam numbers come back exactly, (2)
drives a grid of 180 throttle neurons from the ten exam-like starts of ``train_loop_01`` and
``monza_cw`` (the training tracks; nothing held out is driven), (3) chooses one by the rule of
:func:`choose`, (4) confirms it in a batch of 10 cars as the exam drives, (5) drives it from ten
seeded random starts and from the start line, (6) drives the controls, and writes
``configs/baselines/two_neurons.yaml`` when it does not exist yet (and refuses to go on when it
exists with other numbers). ``--baselines`` makes the baselines ``two_neurons`` and
``hand_neuron`` with study tag S1c in ``--runs-dir`` (each with its Driving Exam card), judges
the hypotheses and replays the new driver's first failed exam drive with the Network view's
numbers. Without options the script prints what the results file holds. Everything is
deterministic: the same code gives the same numbers.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from study_s1 import STATUS_NAMES, load_baseline, summarise
from study_s1b import (
    bend_radius,
    crash_report,
    exam_run,
    experiment_baseline,
    load,
    place_of,
    rules,
    sections,
    single_run,
)

from neurodrive.core.activations import sigmoid
from neurodrive.core.nn.forward import forward
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.population import Population
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import child_rng, make_rng
from neurodrive.env.car import DEFAULT_PARAMS, CarParams
from neurodrive.env.disturb import NoisySensors, changed_car
from neurodrive.env.episode import run_episode
from neurodrive.env.policies import MLPPolicy, NeuronPolicy, PopulationPolicy
from neurodrive.env.sensors import OBSERVATION_SIZE, build_observation, edge_grid
from neurodrive.env.world import Status, World, WorldConfig
from neurodrive.experiment.baselines import (
    TWO_NEURONS_FILE,
    hand_neuron_network,
    load_hand_neuron,
    load_two_neurons,
    make_baseline_run,
    two_neurons_network,
)
from neurodrive.experiment.exam import exam_starts, run_exam
from neurodrive.learn.evolution.random_search import RandomSearchSettings, evaluate

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S1c_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"
S1_RESULTS = ROOT / "docs" / "studies" / "S1_results.json"
S1B_RESULTS = ROOT / "docs" / "studies" / "S1b_results.json"
S7_RESULTS = ROOT / "docs" / "studies" / "S7_results.json"
STUDY = "S1c"
PART = "part1_braking"

TRAINING_TRACKS = ("train_loop_01", "monza_cw")  # the only tracks used for choosing
LOOP, MONZA = TRAINING_TRACKS
STEER = {"w_left": -12.0, "w_right": 12.0, "bias": 0.0, "activation": "tanh"}  # S1's neuron
OLD_THROTTLE = 0.24
W_CENTRE = (2.0, 4.0, 6.0, 8.0, 12.0, 16.0)
W_SPEED = (-2.0, -4.0, -6.0, -8.0, -12.0, -16.0)
BIASES = (-2.0, -1.0, 0.0, 1.0, 2.0)
V_MAX = 30.0  # m/s; the speed reading is v / V_MAX
OLD_FASTEST_SAFE_PROGRESS = 0.924  # S1b: throttle 0.19 on monza_cw, median of 10 exam-like starts
OLD_BEST_LAP_S = 38.2  # the old neuron's median best lap on train_loop_01 (exam card)
SEEDS = tuple(range(10))
APPROACH_M = 100.0  # "before the chicane": the last 100 m of road before T1-T2 starts
SPEC = NetworkSpec(layer_sizes=(7, 2), hidden_activation="tanh", output_activation="tanh")


# ── the maths of the throttle neuron ────────────────────────────────────────────────────────


def throttle_output(w_centre: float, w_speed: float, bias: float, c: float, v: float) -> float:
    """tanh(w_c · c + w_v · v + b), the throttle neuron's output for readings c and v."""
    return math.tanh(w_centre * c + w_speed * v + bias)


def aim_speed(w_centre: float, w_speed: float, bias: float, c: float) -> float:
    """The speed in m/s at which the throttle is zero for centre-ray reading c.

    z = w_c · c + w_v · v + b = 0 at v = -(w_c · c + b) / w_v, a speed reading, so in m/s it is
    30 · (w_c · c + b) / (-w_v). Example: w_c = 4, w_v = -4, b = 0 gives 30 · c, so 12 m/s with
    a wall 20 m ahead (c = 0.4). Needs w_v < 0 (a neuron that slows down as it speeds up).
    """
    if w_speed >= 0:
        raise ValueError("an aim speed needs a negative speed weight")
    return V_MAX * (w_centre * c + bias) / -w_speed


def grid_settings() -> list[dict[str, float]]:
    """Every throttle neuron of the grid: w_c, then w_v, then b (180 settings)."""
    return [
        {"w_centre": wc, "w_speed": wv, "bias": b}
        for wc in W_CENTRE
        for wv in W_SPEED
        for b in BIASES
    ]


def network(throttle_neuron: dict[str, float]) -> Network:
    return two_neurons_network(STEER, throttle_neuron)


def policy(throttle_neuron: dict[str, float]) -> MLPPolicy:
    return MLPPolicy(network(throttle_neuron))


def old_as_network() -> Network:
    """The old neuron as the two-neuron network: throttle weights 0, bias atanh(0.24)."""
    return network({"w_centre": 0.0, "w_speed": 0.0, "bias": float(np.arctanh(OLD_THROTTLE))})


# ── choosing ────────────────────────────────────────────────────────────────────────────────


def choose(rows: list[dict]) -> list[int]:
    """The grid rows ranked by the rule of the L1.1 Brief; the first is the choice.

    Each row holds, per training track, ``finished`` (of 10), ``median_finish_time_s`` (None
    when nothing finished) and ``progress_frac_median``. Rows that finish all 10 starts on both
    tracks come first, fastest median finish time on ``monza_cw`` first, ties broken by the
    loop's time. The others follow: most finishes over both tracks, then the highest median
    progress on ``monza_cw``. Remaining ties keep the grid order.
    """

    def key(i: int) -> tuple:
        row = rows[i]
        loop, monza = row[LOOP], row[MONZA]
        if loop["finished"] == 10 and monza["finished"] == 10:
            return (0, monza["median_finish_time_s"], loop["median_finish_time_s"], i)
        total = loop["finished"] + monza["finished"]
        return (1, -total, -monza["progress_frac_median"], i)

    return sorted(range(len(rows)), key=key)


# ── part 1: the drives ──────────────────────────────────────────────────────────────────────


def as_json(value):
    """The value as it reads back from a JSON file (tuples become lists, and so on)."""
    return json.loads(json.dumps(value))


def reproduce() -> dict:
    """Step 1: the old neuron's numbers from S1, S1b and S7's exam card must come back exactly.

    Also drives the old neuron written as the two-neuron network (throttle weights 0, bias
    atanh(0.24)) and checks it gives the same summaries. Raises ``SystemExit`` on any difference.
    """
    s1 = json.loads(S1_RESULTS.read_text(encoding="utf-8"))
    s1b = json.loads(S1B_RESULTS.read_text(encoding="utf-8"))
    s7 = json.loads(S7_RESULTS.read_text(encoding="utf-8"))
    old, as_net = load_baseline(), MLPPolicy(old_as_network())
    loop = load(LOOP)
    checks = {}

    stored = s1["controls"]["baseline_tanh_-12_+12"]
    exam90, _, _ = exam_run(loop, old, 90.0)
    line90, _, _ = single_run(loop, old, 90.0)
    checks["S1 loop, 90 s limit"] = (as_json(exam90), stored["exam_like"])
    checks["S1 loop from the start line"] = (as_json(line90), stored["from_start_line"])
    recheck = next(r for r in s1b["s1_recheck"]["rows"] if r["throttle"] == OLD_THROTTLE)
    exam92, _, _ = exam_run(loop, old)
    checks["S1b loop, 92 s limit"] = (as_json({"throttle": OLD_THROTTLE, **exam92}), recheck)
    net92, _, _ = exam_run(loop, as_net)
    checks["network form, loop"] = (as_json(net92), as_json(exam92))
    for name in ("monza_cw", "monza_ccw"):
        track = load(name)
        checks[f"S1b {name} baseline"] = (
            as_json(experiment_baseline(track)),
            s1b[name]["baseline"],
        )
        old_exam, _, _ = exam_run(track, old)
        net_exam, _, _ = exam_run(track, as_net)
        checks[f"network form, {name}"] = (as_json(net_exam), as_json(old_exam))

    card = run_exam(lambda world: MLPPolicy(hand_neuron_network(load_hand_neuron())))
    stored_card = s7["baselines"]["hand_neuron"]
    got_card = {
        "C": card.heldout["completion_rate"],
        "P": card.heldout["progress_frac_median"],
        "T": card.training["completion_rate"],
    }
    same_card = all(abs(got_card[k] - stored_card[k]) < 1e-9 for k in stored_card)

    report = {name: got == want for name, (got, want) in checks.items()}
    report["exam card as in S7 (T, C, P)"] = same_card
    differing = [name for name, ok in report.items() if not ok]
    for name, ok in report.items():
        print(f"  reproduce  {'same' if ok else 'DIFFERS'}  {name}")
    if differing:
        raise SystemExit(f"the old numbers did not come back: {', '.join(differing)}")
    return {"all_same": True, "checks": report, "exam_card": got_card}


def track_row(status: np.ndarray, progress: np.ndarray, finish_time: np.ndarray) -> dict:
    """One setting's ten starts on one track, as counts and medians."""
    names = [STATUS_NAMES[int(s)] for s in status]
    done = finish_time[~np.isnan(finish_time)]
    return {
        "finished": names.count("finished"),
        "crashed": names.count("crashed"),
        "stalled": names.count("stalled"),
        "timeout": names.count("timeout"),
        "progress_frac_median": round(float(np.median(progress)), 4),
        "median_finish_time_s": round(float(np.median(done)), 2) if len(done) else None,
        "outcomes": names,
    }


def grid() -> list[dict]:
    """Step 3: every grid setting from the ten exam-like starts of both training tracks.

    One world per track holds all 180 × 10 cars (``random_search.evaluate``, the code that scores
    every evolution method); car j is setting j // 10 on start j % 10.
    """
    settings = grid_settings()
    networks = [network(s) for s in settings]
    rows = [dict(s) for s in settings]
    search = RandomSearchSettings(spec=SPEC)
    for name in TRAINING_TRACKS:
        result = evaluate(networks, load(name), search)
        for i, row in enumerate(rows):
            row[name] = track_row(result.status[i], result.progress_frac[i], result.finish_time[i])
        finished = sum(r[name]["finished"] == 10 for r in rows)
        print(f"  grid  {name}: {finished} of {len(rows)} settings finish all 10 starts")
    return rows


def confirm(throttle_neuron: dict[str, float], row: dict) -> tuple[bool, dict]:
    """Step 5: drive one setting in a batch of exactly 10 cars, as the exam does, on both
    training tracks; it is confirmed when the counts and the median finish time match the grid's."""
    out, same = {}, True
    for name in TRAINING_TRACKS:
        summary, _, _ = exam_run(load(name), policy(throttle_neuron))
        out[name] = summary
        same &= all(
            summary[k] == row[name][k]
            for k in ("finished", "crashed", "stalled", "timeout", "median_finish_time_s")
        )
    return same, out


def seeded_starts(throttle_neuron: dict[str, float]) -> dict:
    """Step 5: the chosen setting from ten seeded random starts on each training track (as
    S1b's E7: anywhere on the lap, up to 1.5 m sideways and 0.1 rad turned)."""
    out = {}
    for name in TRAINING_TRACKS:
        track, outcomes, times = load(name), [], []
        for seed in SEEDS:
            world = World(track, rules(track))
            world.reset(rng=make_rng(seed), random_s0=True, lateral_jitter=1.5, heading_jitter=0.1)
            rec = run_episode(world, policy(throttle_neuron), seed=seed)
            summary = summarise(track, world, rec)
            outcomes.append(STATUS_NAMES[int(rec.status[0])])
            times.append(summary["median_finish_time_s"])
        done = [t for t in times if t is not None]
        out[name] = {
            "seeds": list(SEEDS),
            "outcomes": outcomes,
            "finished": outcomes.count("finished"),
            "median_finish_time_s": round(float(np.median(done)), 2) if done else None,
        }
    return out


def start_line_drive(throttle_neuron: dict[str, float]) -> dict:
    """Step 5: one car from the start line of ``monza_cw``: how it drives into T1-T2.

    Returns its outcome, the lowest throttle in the last ``APPROACH_M`` m before the T1-T2
    chicane starts (lap 1) and inside it, its speed where the chicane starts, its lowest speed
    inside, and the chicane's grip speed, sqrt(9 · r) for its tightest radius r.
    """
    track = load(MONZA)
    summary, rec, world = single_run(track, policy(throttle_neuron))
    t1_start, t1_length = sections(track)["T1-T2 chicane"]
    progress = rec.progress[: rec.n_steps, 0]  # metres driven at the frame before each action
    throttle = rec.action[:, 0, 1]
    approach = (progress >= t1_start - APPROACH_M) & (progress < t1_start)
    inside = (progress >= t1_start) & (progress < t1_start + t1_length)
    entry = int(np.flatnonzero(progress >= t1_start)[0]) if inside.any() else None
    radius = bend_radius(track, t1_start + t1_length, before=t1_length, after=0.0)
    return {
        **summary,
        "end": crash_report(track, rec, world),
        "t1_start_m": t1_start,
        "t1_length_m": t1_length,
        "min_throttle_approach": round(float(throttle[approach].min()), 3),
        "min_throttle_inside": round(float(throttle[inside].min()), 3) if inside.any() else None,
        "speed_at_entry_m_s": round(float(rec.v[entry, 0]), 1) if entry is not None else None,
        "min_speed_inside_m_s": round(float(rec.v[: rec.n_steps, 0][inside].min()), 1)
        if inside.any()
        else None,
        "t1_tightest_radius_m": radius,
        "t1_grip_speed_m_s": round(float(np.sqrt(9.0 * radius)), 1),
    }


def controls(throttle_neuron: dict[str, float]) -> dict:
    """Step 6 on ``monza_cw``, ten exam-like starts: the chosen setting with both throttle signs
    flipped, and the old neuron as the network (throttle weights 0, bias atanh(0.24))."""
    track = load(MONZA)
    flipped = {
        "w_centre": -throttle_neuron["w_centre"],
        "w_speed": -throttle_neuron["w_speed"],
        "bias": throttle_neuron["bias"],
    }
    flipped_summary, _, _ = exam_run(track, policy(flipped))
    old_summary, _, _ = exam_run(track, MLPPolicy(old_as_network()))
    return {
        "flipped_signs": {"throttle_neuron": flipped, **flipped_summary},
        "old_neuron_as_network": old_summary,
    }


def yaml_text(throttle_neuron: dict[str, float]) -> str:
    """The text of ``configs/baselines/two_neurons.yaml`` for the chosen throttle neuron."""
    wc, wv, b = throttle_neuron["w_centre"], throttle_neuron["w_speed"], throttle_neuron["bias"]
    clear, wall = aim_speed(wc, wv, b, 1.0), aim_speed(wc, wv, b, 0.3)
    return f"""# Two hand-wired neurons: the braking driver of S1c part 1 (L1.1, ADR-100).
#
# The steering neuron is the one of hand_neuron.yaml. With d_left and d_right the far-left
# (+60 degrees) and far-right (-60 degrees) rays (observation entries 0 and 4):
#     steer = tanh(w_left * d_left + w_right * d_right + bias)      (positive steers right)
# The throttle neuron reads the centre ray c (distance ahead / 50 m, entry 2) and the speed
# v (speed / 30 m/s, entry 5):
#     throttle = tanh(w_centre * c + w_speed * v + bias)           (negative brakes)
# It is zero at the aim speed 30 * (w_centre * c + bias) / (-w_speed) m/s: here {clear:.1f} m/s
# on a clear road (c = 1) and {wall:.1f} m/s with a wall 15 m ahead (c = 0.3).
#
# Chosen by scripts/study_s1c.py on the training tracks train_loop_01 and monza_cw only (the
# fastest of a 180-setting grid that finishes all 10 exam-like starts on both; see
# docs/studies/S1c.md). Read and checked by experiment/baselines.py; `nd baseline --name
# two_neurons` examines it. It is not one of the default baselines.
name: two_neurons
policy: two_neurons
inputs: [far_left_ray, far_right_ray]
neuron:
  w_left: {STEER["w_left"]}
  w_right: {STEER["w_right"]}
  bias: {STEER["bias"]}
  activation: tanh
throttle_inputs: [centre_ray, speed]
throttle_neuron:
  w_centre: {wc}
  w_speed: {wv}
  bias: {b}
"""


def write_or_check_yaml(throttle_neuron: dict[str, float]) -> str:
    """Write the baseline file for the chosen setting, or check the one that exists."""
    if TWO_NEURONS_FILE.exists():
        stored = load_two_neurons(TWO_NEURONS_FILE)
        if stored["throttle_neuron"] != throttle_neuron or stored["neuron"] != STEER:
            raise SystemExit(f"{TWO_NEURONS_FILE.name} holds another driver than the one chosen")
        return "checked"
    TWO_NEURONS_FILE.write_text(yaml_text(throttle_neuron), encoding="utf-8", newline="\n")
    assert load_two_neurons(TWO_NEURONS_FILE)["throttle_neuron"] == throttle_neuron
    return "written"


def drive_part1() -> dict:
    print("Step 1: the old numbers")
    out = {"reproduce": reproduce()}
    print("Step 3: the grid")
    rows = grid()
    ranking = choose(rows)
    out["grid"] = {"w_centre": W_CENTRE, "w_speed": W_SPEED, "bias": BIASES, "rows": rows}
    print("Step 4-5: choose and confirm")
    attempts = []
    for index in ranking[:5]:
        candidate = {k: rows[index][k] for k in ("w_centre", "w_speed", "bias")}
        same, summaries = confirm(candidate, rows[index])
        attempts.append({"grid_index": index, **candidate, "confirmed": same, **summaries})
        print(f"  candidate {candidate}: {'confirmed' if same else 'differs in a batch of 10'}")
        if same:
            break
    else:
        raise SystemExit("none of the first five candidates was confirmed in a batch of 10")
    chosen = {k: attempts[-1][k] for k in ("w_centre", "w_speed", "bias")}
    out["choice"] = {
        "rule": "all 10 finished on both training tracks, fastest median finish on monza_cw, "
        "then on the loop; else most finishes, then highest median progress on monza_cw",
        "ranking_top10": ranking[:10],
        "attempts": attempts,
        "chosen": chosen,
        "aim_speed_clear_road_m_s": round(aim_speed(**chosen, c=1.0), 2),
        "aim_speed_wall_15m_m_s": round(aim_speed(**chosen, c=0.3), 2),
    }
    print("Step 5: seeded starts and the start line")
    out["seeds"] = seeded_starts(chosen)
    out["start_line"] = start_line_drive(chosen)
    out["old_start_line"] = start_line_drive_old()
    print("Step 6: controls")
    out["controls"] = controls(chosen)
    out["config_file"] = write_or_check_yaml(chosen)
    return out


def start_line_drive_old() -> dict:
    """The old neuron from the start line of ``monza_cw``, for the figure: speed along the road."""
    track = load(MONZA)
    _, rec, world = single_run(track, load_baseline())
    return {"end": crash_report(track, rec, world)}


# ── part 1: baselines, exam cards, hypotheses, the failure ──────────────────────────────────


def exam_summary(card: dict) -> dict:
    """The numbers of one exam card that S1c reports: each track and the two splits."""
    tracks = {}
    for t in card["tracks"]:
        a = t["aggregate"]
        tracks[t["track"]] = {
            "split": t["split"],
            "finished": sum(e["completed"] for e in t["episodes"]),
            "crashed": sum(e["crashed"] for e in t["episodes"]),
            "completion_rate": a["completion_rate"],
            "progress_frac_median": round(a["progress_frac_median"], 4),
            "median_best_lap_s": round(a["median_best_lap_s"], 2)
            if a.get("median_best_lap_s") is not None
            else None,
        }
    return {
        "tracks": tracks,
        "training_completion": card["training"]["completion_rate"],
        "heldout_completion": card["heldout"]["completion_rate"],
        "heldout_progress_median": round(card["heldout"]["progress_frac_median"], 4),
    }


def first_failure(card: dict) -> tuple[str, int] | None:
    """The first exam drive that did not finish, as (track, start index), in the card's order."""
    for t in card["tracks"]:
        for e in t["episodes"]:
            if not e["completed"]:
                return t["track"], e["start_index"]
    return None


def inspect_failure(net: Network, track_name: str, start: int) -> dict:
    """Replay one exam drive (the track's 10 starts as one batch, as the exam drives them) and
    read, at the last step the car was alive, what the Network view shows for it: the inputs,
    each neuron's weighted sum z and output, and the aim speed for the centre ray it saw."""
    track = load(track_name)
    world = World(track, rules(track))
    s0, lateral = exam_starts(track.length)
    world.reset(s0=s0, lateral=lateral)
    rec = run_episode(world, MLPPolicy(net))
    report = crash_report(track, rec, world, start)
    last = int(np.flatnonzero(rec.alive[:, start])[-1])  # the last frame it was still driving
    obs = rec.observation[last, start]
    trace = forward(net, obs)
    weights = net.weights[0]
    wc, wv = float(weights[1, 2]), float(weights[1, 5])
    b = float(net.biases[0][1])
    window = slice(max(0, last - 90), last + 1)  # the last 3 s
    return {
        "track": track_name,
        "start_index": start,
        "step": last,
        "time_s": round(last * world.dt, 2),
        **report,
        "place": place_of(track, report["lap_position_m"])
        if track_name.startswith("monza")
        else None,
        "inputs": {
            "far_left_ray": round(float(obs[0]), 3),
            "centre_ray": round(float(obs[2]), 3),
            "far_right_ray": round(float(obs[4]), 3),
            "speed": round(float(obs[5]), 3),
        },
        "steer_z": round(float(trace.weighted_sums[0][0]), 3),
        "steer": round(float(trace.output[0]), 3),
        "throttle_z": round(float(trace.weighted_sums[0][1]), 3),
        "throttle": round(float(trace.output[1]), 3),
        "aim_speed_m_s": round(aim_speed(wc, wv, b, float(obs[2])), 1) if wv < 0 else None,
        "speed_m_s": round(float(rec.v[last, start]), 1),
        "last_3s": {
            "min_throttle": round(float(rec.action[window, start, 1].min()), 3),
            "min_steer": round(float(rec.action[window, start, 0].min()), 3),
            "max_steer": round(float(rec.action[window, start, 0].max()), 3),
            "speed_from_to_m_s": [
                round(float(rec.v[window.start, start]), 1),
                round(float(rec.v[last, start]), 1),
            ],
        },
    }


def judge(drive: dict, new: dict, old: dict) -> dict:
    """The hypotheses of part 1 against the numbers (rules written in S1c.md before the runs)."""
    rows = drive["grid"]["rows"]
    chosen = drive["choice"]["chosen"]
    both = [r for r in rows if r[LOOP]["finished"] == 10 and r[MONZA]["finished"] == 10]
    line = drive["start_line"]
    flipped = drive["controls"]["flipped_signs"]
    old_net = drive["controls"]["old_neuron_as_network"]
    new_loop_lap = new["tracks"][LOOP]["median_best_lap_s"]
    return {
        "H1": {
            "settings_finishing_both": len(both),
            "chosen_monza_cw_finished": drive["choice"]["attempts"][-1][MONZA]["finished"],
            "supported": len(both) > 0,
        },
        "H2": {
            "aim_speed_clear_road_m_s": drive["choice"]["aim_speed_clear_road_m_s"],
            "aim_speed_wall_15m_m_s": drive["choice"]["aim_speed_wall_15m_m_s"],
            "min_throttle_before_t1": line["min_throttle_approach"],
            "supported": drive["choice"]["aim_speed_clear_road_m_s"] > 19.0
            and drive["choice"]["aim_speed_wall_15m_m_s"] < 13.0
            and line["min_throttle_approach"] < 0.0,
        },
        "H3": {
            "loop_finished": new["tracks"][LOOP]["finished"],
            "median_best_lap_s": new_loop_lap,
            "old_median_best_lap_s": old["tracks"][LOOP]["median_best_lap_s"],
            "supported": new["tracks"][LOOP]["finished"] == 10
            and new_loop_lap is not None
            and new_loop_lap < old["tracks"][LOOP]["median_best_lap_s"],
        },
        "H4": {
            "heldout_completion": new["heldout_completion"],
            "old_heldout_completion": old["heldout_completion"],
            "monza_ccw_finished": new["tracks"]["monza_ccw"]["finished"],
            "supported": new["heldout_completion"] > old["heldout_completion"]
            and new["tracks"]["monza_ccw"]["finished"] >= 5,
        },
        "H5": {
            "flipped_finished": flipped["finished"],
            "old_as_network_same_as_s1b": drive["reproduce"]["checks"]["network form, monza_cw"],
            "old_as_network_finished": old_net["finished"],
            "supported": flipped["finished"] == 0
            and drive["reproduce"]["all_same"]
            and old_net["finished"] == 0,
        },
        "chosen": chosen,
    }


def baselines_part1(drive: dict, runs_dir: str) -> dict:
    """Step 7-8: the two baseline runs with study tag S1c, their cards, the hypotheses, and the
    new driver's first failed exam drive replayed."""
    made = {
        name: make_baseline_run(name, runs_dir, study=STUDY)
        for name in ("two_neurons", "hand_neuron")
    }
    for name, run in made.items():
        print(f"  baseline {name}: {run.store.path.name}")
    cards = {name: exam_summary(run.card.to_dict()) for name, run in made.items()}
    new_net = made["two_neurons"].store.load_checkpoint(0)
    failure = first_failure(made["two_neurons"].card.to_dict())
    if failure is not None:
        inspected = inspect_failure(new_net, *failure)
    else:  # nothing failed: inspect the flipped-sign control on monza_cw instead
        chosen = drive["choice"]["chosen"]
        flipped = {
            "w_centre": -chosen["w_centre"],
            "w_speed": -chosen["w_speed"],
            "bias": chosen["bias"],
        }
        inspected = {"note": "no exam drive failed; this is the flipped-sign control"}
        inspected.update(inspect_failure(network(flipped), MONZA, 0))
    return {
        "runs": {name: run.store.path.name for name, run in made.items()},
        "exam": cards,
        "failure": inspected,
        "hypotheses": judge(drive, cards["two_neurons"], cards["hand_neuron"]),
    }


AIM_BANDS = (6.0, 10.0, 14.0, 18.0)  # m/s: bands of the aim speed with a wall 15 m ahead


def outcomes_by_aim_speed(rows: list[dict], track: str = MONZA) -> list[dict]:
    """Every grid drive on ``track`` counted by its setting's aim speed at c = 0.3 (a wall 15 m
    ahead), in the bands of ``AIM_BANDS``: does the aim speed alone sort finishers from the rest?"""
    edges = (-math.inf, *AIM_BANDS, math.inf)
    out = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        counts = {"finished": 0, "crashed": 0, "timeout": 0, "stalled": 0}
        n = 0
        for row in rows:
            if low <= aim_speed(row["w_centre"], row["w_speed"], row["bias"], 0.3) < high:
                n += 1
                for outcome in row[track]["outcomes"]:
                    counts[outcome] += 1
        out.append({"aim_from_m_s": low, "aim_below_m_s": high, "settings": n, **counts})
    return out


def crashing_neighbour(rows: list[dict], ranking: list[int]) -> int | None:
    """Post hoc (chosen after the grid was seen): the first of the ten best-ranked settings whose
    neighbour with the bias one step higher (same w_c and w_v) crashes every ``monza_cw`` start;
    returns that neighbour's row index. The smallest change that turns a finisher into a crasher."""
    for i in ranking[:10]:
        row = rows[i]
        for j, other in enumerate(rows):
            if (
                other["w_centre"] == row["w_centre"]
                and other["w_speed"] == row["w_speed"]
                and other["bias"] == row["bias"] + 1.0
                and other[MONZA]["crashed"] == 10
            ):
                return j
    return None


def analyse_part1(drive: dict) -> dict:
    """Post-hoc analysis of part 1 from its stored grid, plus one replay: outcomes by aim speed,
    the crashing neighbour of a finisher replayed with the Network view's numbers, and how much of
    a lap of ``monza_cw`` the chosen driver spends at the top speed of 30 m/s."""
    rows = drive["grid"]["rows"]
    out = {"note": "post hoc: rules chosen after the grid was seen", "by_aim_speed": {}}
    for name in TRAINING_TRACKS:
        out["by_aim_speed"][name] = outcomes_by_aim_speed(rows, name)
    j = crashing_neighbour(rows, drive["choice"]["ranking_top10"])
    if j is not None:
        neighbour = {k: rows[j][k] for k in ("w_centre", "w_speed", "bias")}
        start = rows[j][MONZA]["outcomes"].index("crashed")
        out["crashing_neighbour"] = {
            "throttle_neuron": neighbour,
            "aim_speed_wall_15m_m_s": round(aim_speed(**neighbour, c=0.3), 2),
            "finishing_twin_bias": neighbour["bias"] - 1.0,
            "replay": inspect_failure(network(neighbour), MONZA, start),
        }
    track = load(MONZA)
    _, rec, _ = single_run(track, policy(drive["choice"]["chosen"]))
    speeds = rec.v[: rec.n_steps, 0]
    out["chosen_share_of_time_at_top_speed"] = round(float(np.mean(speeds >= V_MAX - 0.05)), 3)
    out["chosen_mean_speed_m_s"] = round(float(speeds.mean()), 2)
    return out


# ── part 2: the stretched sigmoid (limitation L1.2) ─────────────────────────────────────────

PART2 = "part2_stretched_sigmoid"
S1_WEIGHTS = (1, 2, 4, 8, 12, 16, 24)  # S1's |w| on the loop (throttle 0.24)
S1B_WEIGHTS = (4, 8, 12, 24)  # S1b's |w| on Monza
S1B_THROTTLES = (0.17, 0.19)  # S1b's safe throttle and its fastest safe one on monza_cw
MONZAS = ("monza_cw", "monza_ccw")
COUNTS = ("finished", "crashed", "stalled", "timeout")


def stretched_sigmoid(z):
    """2 · σ(z) − 1, the sigmoid's output stretched from 0…1 to −1…1.

    σ(z) = 1 / (1 + e^-z). The stretch maps σ's middle 0.5 to 0 and its ends to −1 and +1, and
    equals tanh(z / 2) exactly (on paper; in floating point to about 1e-16). Example: z = −5.364
    gives σ = 0.0047 and 2 · 0.0047 − 1 = −0.991 = tanh(−2.682).
    """
    return 2.0 * sigmoid(z) - 1.0


class StretchedSigmoidPolicy(NeuronPolicy):
    """S1's steering neuron with a sigmoid, its steering stretched: steer = 2 · σ(z) − 1.

    z = w_left · d_left + w_right · d_right + b, as in ``NeuronPolicy``; the throttle is fixed
    and untouched. Only the steering column of the action changes.
    """

    def __init__(self, w: float, bias: float = 0.0, throttle: float = OLD_THROTTLE) -> None:
        super().__init__((-w, w), bias, "sigmoid", throttle)

    def act(self, observations):
        action = super().act(observations)
        action[:, 0] = 2.0 * action[:, 0] - 1.0
        return action


def plain(w: float, activation: str, throttle: float = OLD_THROTTLE, bias: float = 0.0):
    """S1's neuron with weights (−w, +w): plain sigmoid or tanh, at a fixed throttle."""
    return NeuronPolicy((-w, w), bias, activation, throttle)


def identity_check() -> dict:
    """Step 1: the largest gap between 2σ(z) − 1 and tanh(z / 2) for z from −30 to +30."""
    z = np.round(np.arange(-3000, 3001) * 0.01, 2)
    gap = np.abs(stretched_sigmoid(z) - np.tanh(z / 2.0))
    worked = -12.0 * 0.467 + 12.0 * 0.020
    return {
        "z_range": [-30.0, 30.0],
        "step": 0.01,
        "max_abs_gap": float(gap.max()),
        "worked_example": {
            "z": round(worked, 3),
            "sigmoid": round(float(sigmoid(worked)), 4),
            "stretched": round(float(stretched_sigmoid(worked)), 4),
            "tanh_half_z": round(math.tanh(worked / 2.0), 4),
        },
    }


def pair_row(track, w: float, throttle: float) -> dict:
    """The stretched sigmoid ±w beside tanh ±w/2 on the ten exam-like starts of ``track``."""
    stretched, _, _ = exam_run(track, StretchedSigmoidPolicy(w, throttle=throttle))
    tanh_half, _, _ = exam_run(track, plain(w / 2.0, "tanh", throttle))
    same_counts = all(stretched[k] == tanh_half[k] for k in COUNTS)
    a, b = stretched["median_finish_time_s"], tanh_half["median_finish_time_s"]
    same_time = (a is None and b is None) or (
        a is not None and b is not None and abs(a - b) <= 0.1 + 1e-9
    )
    return {
        "track": track.name,
        "throttle": throttle,
        "w": w,
        "stretched_sigmoid": stretched,
        "tanh_half_w": tanh_half,
        "same_counts": same_counts,
        "same_time_within_0_1_s": same_time,
    }


def sigmoid_crash_again() -> dict:
    """Step 7: S1's sigmoid crash (from the start line of the loop, step 121) with the stretch:
    the steering at that step, plain and stretched, and how each drive ends."""
    track = load(LOOP)
    out = {}
    for label, pol in (
        ("plain_sigmoid", plain(12.0, "sigmoid")),
        ("stretched_sigmoid", StretchedSigmoidPolicy(12.0)),
    ):
        summary, rec, world = single_run(track, pol)
        step = min(121, rec.n_steps - 1)
        obs = rec.observation[step, 0]
        out[label] = {
            "outcome": STATUS_NAMES[int(rec.status[0])],
            "progress_m": round(float(rec.progress[-1, 0]), 1),
            "median_finish_time_s": summary["median_finish_time_s"],
            "step_121": {
                "far_left_ray": round(float(obs[0]), 3),
                "far_right_ray": round(float(obs[4]), 3),
                "steer": round(float(rec.action[step, 0, 0]), 4),
            },
            "min_steer": summary["min_steer"],
        }
    return out


def drive_part2() -> dict:
    """Steps 1 and 3 to 7 of the L1.2 Brief: the maths check, E1 to E4 and the replay."""
    out = {"identity": identity_check()}
    print(f"  identity  largest gap {out['identity']['max_abs_gap']:.1e}")

    loop = load(LOOP)
    e1 = {}
    for label, pol in (
        ("plain_sigmoid_12", plain(12.0, "sigmoid")),
        ("stretched_sigmoid_12", StretchedSigmoidPolicy(12.0)),
        ("tanh_6", plain(6.0, "tanh")),
    ):
        e1[label], _, _ = exam_run(loop, pol)
        print(f"  E1  {label}: {e1[label]['finished']}/10, min steer {e1[label]['min_steer']}")
    out["e1_loop"] = e1

    out["e2_loop_sweep"] = [pair_row(loop, float(w), OLD_THROTTLE) for w in S1_WEIGHTS]
    out["e3_monza_sweep"] = [
        pair_row(load(name), float(w), throttle)
        for name in MONZAS
        for throttle in S1B_THROTTLES
        for w in S1B_WEIGHTS
    ]
    for row in out["e2_loop_sweep"] + out["e3_monza_sweep"]:
        s, t = row["stretched_sigmoid"], row["tanh_half_w"]
        print(
            f"  pair  {row['track']} {row['throttle']} |w| {row['w']:g}: "
            f"stretched {s['finished']}/10 ({s['median_finish_time_s']}), "
            f"tanh {t['finished']}/10 ({t['median_finish_time_s']})"
            + ("" if row["same_counts"] and row["same_time_within_0_1_s"] else "  DIFFERENT")
        )

    exams = {}
    for label, factory in (
        ("stretched_sigmoid_24", lambda: StretchedSigmoidPolicy(24.0)),
        ("tanh_12", lambda: plain(12.0, "tanh")),
        ("stretched_sigmoid_12", lambda: StretchedSigmoidPolicy(12.0)),
        ("tanh_6", lambda: plain(6.0, "tanh")),
    ):
        card = run_exam(lambda world, make=factory: make(), {"study": STUDY, "driver": label})
        exams[label] = exam_summary(card.to_dict())
        print(
            f"  E4  {label}: training {exams[label]['training_completion']}, "
            f"held-out {exams[label]['heldout_completion']}"
        )
    out["e4_exam"] = exams
    out["replay_s1_sigmoid_crash"] = sigmoid_crash_again()
    out["hypotheses"] = judge_part2(out)
    return out


def judge_part2(out: dict) -> dict:
    """The part 2 hypotheses of S1c.md, judged against the numbers."""
    e1 = out["e1_loop"]
    pairs = out["e2_loop_sweep"] + out["e3_monza_sweep"]
    monza_cw_finishes = [
        r["stretched_sigmoid"]["finished"] for r in out["e3_monza_sweep"] if r["track"] == MONZA
    ]
    exam = out["e4_exam"]

    def same_card(a: dict, b: dict) -> bool:
        keys = ("training_completion", "heldout_completion", "heldout_progress_median")
        return all(abs(a[k] - b[k]) <= 0.01 + 1e-9 for k in keys)

    return {
        "H1": {
            "stretched_finished": e1["stretched_sigmoid_12"]["finished"],
            "plain_finished": e1["plain_sigmoid_12"]["finished"],
            "supported": e1["stretched_sigmoid_12"]["finished"] == 10
            and e1["plain_sigmoid_12"]["finished"] == 0,
        },
        "H2": {
            "stretched_min_steer": e1["stretched_sigmoid_12"]["min_steer"],
            "plain_min_steer": e1["plain_sigmoid_12"]["min_steer"],
            "supported": e1["stretched_sigmoid_12"]["min_steer"] < -0.5
            and e1["plain_sigmoid_12"]["min_steer"] >= 0.0,
        },
        "H3": {
            "pairs": len(pairs),
            "pairs_same": sum(r["same_counts"] and r["same_time_within_0_1_s"] for r in pairs),
            "supported": all(r["same_counts"] and r["same_time_within_0_1_s"] for r in pairs),
        },
        "H4": {
            "monza_cw_finishes_per_setting": monza_cw_finishes,
            "supported": max(monza_cw_finishes) == 0,
        },
        "H5": {
            "stretched_24_vs_tanh_12": same_card(exam["stretched_sigmoid_24"], exam["tanh_12"]),
            "stretched_12_vs_tanh_6": same_card(exam["stretched_sigmoid_12"], exam["tanh_6"]),
            "supported": same_card(exam["stretched_sigmoid_24"], exam["tanh_12"])
            and same_card(exam["stretched_sigmoid_12"], exam["tanh_6"]),
        },
    }


def figure_part2(part: dict) -> None:
    """The three curves, and the steering on the loop from the start line, plain and stretched."""
    import matplotlib.pyplot as plt

    z = np.linspace(-8, 8, 400)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8))
    left.plot(z, sigmoid(z), label="sigmoid σ(z): 0 … 1", color="tab:purple")
    left.plot(z, stretched_sigmoid(z), label="stretched 2σ(z) − 1", color="tab:green", lw=3)
    left.plot(z, np.tanh(z / 2), "--", label="tanh(z / 2)", color="black")
    left.plot(z, np.tanh(z), ":", label="tanh(z)", color="tab:blue")
    left.axhline(0, color="grey", lw=0.5)
    left.set_xlabel("weighted sum z")
    left.set_ylabel("steering (negative: left)")
    left.legend(fontsize=8)
    left.set_title("the stretch lies exactly on tanh(z / 2)")

    track = load(LOOP)
    for label, pol, colour in (
        ("plain sigmoid ±12", plain(12.0, "sigmoid"), "tab:purple"),
        ("stretched sigmoid ±12", StretchedSigmoidPolicy(12.0), "tab:green"),
    ):
        _, rec, world = single_run(track, pol)
        t = np.arange(rec.n_steps) * world.dt
        right.plot(t, rec.action[:, 0, 0], label=label, color=colour, lw=0.8)
    right.axhline(0, color="grey", lw=0.5)
    right.set_xlim(0, 30)
    right.set_xlabel("time from the start line of train_loop_01 (s)")
    right.set_ylabel("steering command")
    right.legend(fontsize=8)
    right.set_title("plain crashes at 4 s; stretched steers both ways")
    fig.suptitle("S1c part 2: the stretched sigmoid")
    fig.savefig(FIGURES_DIR / "s1c_stretched_sigmoid.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def print_part2(part: dict) -> None:
    for h, v in part.get("hypotheses", {}).items():
        print(f"  part 2 {h}: {'supported' if v['supported'] else 'not supported'}")


# ── part 3: steering inputs, one at a time (limitation L1.3) ────────────────────────────────

PART3 = "part3_steering_inputs"
ADDITIONS = {  # one more number for the steering neuron, and the weights tried for it
    "bias": (-0.4, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2, 0.4),
    "centre_ray": (-8.0, -4.0, -2.0, -1.0, 1.0, 2.0, 4.0, 8.0),
    "speed": (-8.0, -4.0, -2.0, -1.0, 1.0, 2.0, 4.0, 8.0),
    "rays_30": (-16.0, -8.0, -4.0, -2.0, 2.0, 4.0, 8.0, 16.0),
    "heading_error": (-8.0, -4.0, -2.0, -1.0, 1.0, 2.0, 4.0, 8.0),
}
SIDELESS = ("bias", "centre_ray", "speed")  # the same reading whichever side the wall is on
SIDED = ("rays_30", "heading_error")
SWEEP_THROTTLES = tuple(round(0.180 + 0.0025 * i, 4) for i in range(21))  # 0.180 .. 0.230
S1B_FINE_THROTTLES = SWEEP_THROTTLES[:9]  # S1b's fine sweep, 0.180 .. 0.200
S1B_FASTEST_SAFE = {"monza_cw": 0.19, "monza_ccw": 0.1825}
NEEDED_THROTTLE = 0.205  # 0.19 * 392.1 / 363: about what finishes 2 laps of monza_cw in time
INPUT_OF = {"centre_ray": 2, "speed": 5, "heading_error": 6}  # observation entries


def steering_network(addition: str | None, weight: float, throttle: float) -> Network:
    """S1's steering neuron with one addition, at a fixed throttle, as a 7 → 2 tanh network.

    Row 0 (steer) = tanh(−12 · d1 + 12 · d5 + addition), where the addition is a bias b, w · d3
    (centre ray), w · v (speed), −w · d2 + w · d4 (the ±30° rays, the old rays' sign pattern) or
    w · h (heading error / π). Row 1 (throttle) is the constant tanh(atanh(t)) = t. ``addition``
    None is the reference, the old neuron at throttle t.
    """
    weights = np.zeros((2, 7))
    weights[0, 0], weights[0, 4] = STEER["w_left"], STEER["w_right"]
    biases = np.array([0.0, float(np.arctanh(throttle))])
    if addition == "bias":
        biases[0] = weight
    elif addition == "rays_30":
        weights[0, 1], weights[0, 3] = -weight, weight
    elif addition in INPUT_OF:
        weights[0, INPUT_OF[addition]] = weight
    elif addition is not None:
        raise ValueError(f"unknown addition {addition!r}")
    return Network(SPEC, [weights], [biases])


def fastest_safe_of(rows: list[dict]) -> float | None:
    """S1b's rule: the largest throttle at which none of the ten starts crashed or stalled."""
    safe = [r["throttle"] for r in rows if r["crashed"] == 0 and r["stalled"] == 0]
    return max(safe) if safe else None


def reproduce_part3() -> dict:
    """Step 1: S1b's fine sweep on monza_cw, driven as the network form of the old neuron."""
    stored = json.loads(S1B_RESULTS.read_text(encoding="utf-8"))[MONZA]["fine"]
    track, same = load(MONZA), {}
    for row in stored:
        t = row["throttle"]
        got, _, _ = exam_run(track, MLPPolicy(steering_network(None, 0.0, t)))
        keys = ("finished", "crashed", "stalled", "timeout", "progress_frac_median")
        same[str(t)] = all(got[k] == row[k] for k in keys)
        print(f"  reproduce  {'same' if same[str(t)] else 'DIFFERS'}  S1b fine sweep at {t}")
    if not all(same.values()):
        raise SystemExit("S1b's fine sweep did not come back: stop (L1.3 escalation)")
    return {"all_same": True, "rows": same, "fastest_safe": fastest_safe_of(stored)}


def sweep_rows(track_name: str, addition: str | None, weights: tuple) -> list[dict]:
    """Every (weight, throttle) of one addition from the ten exam-like starts, in one world."""
    settings = [(w, t) for w in weights for t in SWEEP_THROTTLES]
    networks = [steering_network(addition, w, t) for w, t in settings]
    result = evaluate(networks, load(track_name), RandomSearchSettings(spec=SPEC))
    return [
        {
            "weight": w,
            "throttle": t,
            **track_row(result.status[i], result.progress_frac[i], result.finish_time[i]),
        }
        for i, (w, t) in enumerate(settings)
    ]


def best_of(rows: list[dict]) -> dict:
    """Per weight its fastest safe throttle; the best weight has the highest one, ties going to
    the higher median progress at that throttle, then to the smaller |weight|."""
    per_weight = []
    for w in sorted({r["weight"] for r in rows}):
        mine = sorted((r for r in rows if r["weight"] == w), key=lambda r: r["throttle"])
        safe = fastest_safe_of(mine)
        at = next((r for r in mine if r["throttle"] == safe), None)
        per_weight.append(
            {
                "weight": w,
                "fastest_safe": safe,
                "progress_at_safe": at["progress_frac_median"] if at else None,
                "finished_at_safe": at["finished"] if at else None,
                "most_finished_any_throttle": max(r["finished"] for r in mine),
            }
        )
    ranked = sorted(
        per_weight,
        key=lambda p: (
            -(p["fastest_safe"] or 0.0),
            -(p["progress_at_safe"] or 0.0),
            abs(p["weight"]),
        ),
    )
    return {"per_weight": per_weight, "best": ranked[0]}


def confirm_part3(track_name: str, addition: str | None, weight: float, safe: float) -> dict:
    """Step 5: the best at its fastest safe throttle and one step above, in batches of 10."""
    track, out = load(track_name), {}
    above = round(safe + 0.0025, 4)
    for label, t in (("at_safe", safe), ("one_step_above", above)):
        if t > SWEEP_THROTTLES[-1]:
            continue
        got, _, _ = exam_run(track, MLPPolicy(steering_network(addition, weight, t)))
        out[label] = {"throttle": t, **{k: got[k] for k in (*COUNTS, "progress_frac_median")}}
    out["confirmed"] = out["at_safe"]["crashed"] == 0 and out["at_safe"]["stalled"] == 0
    if "one_step_above" in out:
        above_row = out["one_step_above"]
        out["confirmed"] &= above_row["crashed"] + above_row["stalled"] > 0
    return out


def replay_part3(addition: str, weight: float, throttle: float) -> dict:
    """Step 7: the first car that crashes at ``throttle``: where, and what the neuron saw."""
    track = load(MONZA)
    world = World(track, rules(track))
    s0, lateral = exam_starts(track.length)
    world.reset(s0=s0, lateral=lateral)
    net = steering_network(addition, weight, throttle)
    rec = run_episode(world, MLPPolicy(net))
    crashed = [i for i in range(10) if STATUS_NAMES[int(rec.status[i])] == "crashed"]
    if not crashed:
        return {"note": "no car crashed"}
    last_step = {i: int(np.flatnonzero(rec.alive[:, i])[-1]) for i in crashed}
    car = min(crashed, key=lambda i: last_step[i])
    last = last_step[car]
    report = crash_report(track, rec, world, car)
    obs = rec.observation[last, car]
    trace = forward(net, obs)
    return {
        "addition": addition,
        "weight": weight,
        "throttle": throttle,
        "start_index": car,
        "time_s": round(last * world.dt, 2),
        **report,
        "place": place_of(track, report["lap_position_m"]),
        "inputs": {name: round(float(obs[k]), 3) for k, name in enumerate(OBS_NAMES)},
        "steer_sum_z": round(float(trace.weighted_sums[0][0]), 3),
        "steer": round(float(trace.activations[-1][0]), 4),
    }


OBS_NAMES = ("d1_far_left", "d2_left_30", "d3_centre", "d4_right_30", "d5_far_right", "v", "h")


def drive_part3() -> dict:
    """Steps 1 and 3 to 7 of the L1.3 Brief."""
    out = {"reproduce": reproduce_part3()}
    sweeps, best, confirmations = {}, {}, {}
    sweeps["reference"] = sweep_rows(MONZA, None, (0.0,))
    best["reference"] = best_of(sweeps["reference"])["best"]
    for addition, weights in ADDITIONS.items():
        sweeps[addition] = sweep_rows(MONZA, addition, weights)
        summary = best_of(sweeps[addition])
        best[addition] = summary["best"]
        b = summary["best"]
        print(f"  sweep  {addition}: best weight {b['weight']:g}, fastest safe {b['fastest_safe']}")
    for name, b in best.items():
        addition = None if name == "reference" else name
        if b["fastest_safe"] is not None:
            confirmations[name] = confirm_part3(MONZA, addition, b["weight"], b["fastest_safe"])
            print(f"  confirm  {name}: {confirmations[name]['confirmed']}")
    out["sweeps"] = sweeps
    out["per_weight"] = {name: best_of(rows)["per_weight"] for name, rows in sweeps.items()}
    out["best"] = best
    out["confirmations"] = confirmations

    heldout, loop = {}, {}
    for name, b in best.items():
        addition = None if name == "reference" else name
        rows = sweep_rows("monza_ccw", addition, (b["weight"],))
        heldout[name] = {
            "weight": b["weight"],
            "fastest_safe": fastest_safe_of(rows),
            "most_finished": max(r["finished"] for r in rows),
        }
        got, _, _ = exam_run(
            load(LOOP), MLPPolicy(steering_network(addition, b["weight"], OLD_THROTTLE))
        )
        loop[name] = {k: got[k] for k in (*COUNTS, "median_finish_time_s")}
        print(
            f"  held out  {name}: monza_ccw fastest safe {heldout[name]['fastest_safe']}, "
            f"loop {loop[name]['finished']}/10"
        )
    out["heldout_monza_ccw"] = heldout
    out["loop_at_0_24"] = loop

    sided = max(SIDED, key=lambda a: best[a]["fastest_safe"] or 0.0)
    b = best[sided]
    if b["fastest_safe"] is not None and b["fastest_safe"] < SWEEP_THROTTLES[-1]:
        out["failure"] = replay_part3(sided, b["weight"], round(b["fastest_safe"] + 0.0025, 4))
    out["hypotheses"] = judge_part3(out)
    return out


def judge_part3(out: dict) -> dict:
    """The part 3 hypotheses of S1c.md, judged against the numbers."""
    best = out["best"]
    safe = {name: (b["fastest_safe"] or 0.0) for name, b in best.items()}
    any_full_finish = {
        name: any(r["finished"] == 10 for r in rows) for name, rows in out["sweeps"].items()
    }
    sided = max(SIDED, key=lambda a: safe[a])
    return {
        "H1": {
            "fastest_safe": {a: safe[a] for a in SIDELESS},
            "supported": max(safe[a] for a in SIDELESS) <= 0.1925 + 1e-9,
        },
        "H2": {
            "fastest_safe": {a: safe[a] for a in SIDED},
            "supported": max(safe[a] for a in SIDED) >= 0.195 - 1e-9,
        },
        "H3": {
            "full_finish_in_sweep": any_full_finish,
            "supported": not any(any_full_finish.values()),
        },
        "H4": {
            "loop_finished": {n: v["finished"] for n, v in out["loop_at_0_24"].items()},
            "supported": all(
                v["finished"] == 10 for n, v in out["loop_at_0_24"].items() if n != "reference"
            ),
        },
        "H5": {
            "addition": sided,
            "monza_ccw_fastest_safe": out["heldout_monza_ccw"][sided]["fastest_safe"],
            "supported": (out["heldout_monza_ccw"][sided]["fastest_safe"] or 0.0)
            >= S1B_FASTEST_SAFE["monza_ccw"] - 1e-9,
        },
    }


CEILING_THROTTLES = tuple(round(0.2325 + 0.0025 * i, 4) for i in range(68))  # 0.2325 .. 0.40


def extend_part3(part: dict) -> dict:
    """Post hoc, decided after the sweep: the additions whose fastest safe throttle reached the
    sweep's top (0.23) are swept on from 0.2325 to 0.40, so that their limit is measured and not
    only bounded. Every weight that was safe at 0.23 goes on, on ``monza_cw``; the best by the same
    rule is confirmed in batches of 10, swept on ``monza_ccw`` (reported only), driven on the loop
    at 0.24, and its first crash one step above its limit is replayed."""
    out = {"note": "post hoc: the first sweep's top throttle censored these additions"}
    top = SWEEP_THROTTLES[-1]
    for addition, b in part["best"].items():
        if addition == "reference" or b["fastest_safe"] != top:
            continue
        weights = tuple(
            p["weight"] for p in part["per_weight"][addition] if p["fastest_safe"] == top
        )
        first = [r for r in part["sweeps"][addition] if r["weight"] in weights]
        more = ceiling_rows(MONZA, addition, weights)
        summary = best_of(first + more)
        best = summary["best"]
        entry = {
            "weights": list(weights),
            "rows": more,
            "per_weight": summary["per_weight"],
            "best": best,
            "fastest_finish": min(
                (r for r in first + more if r["finished"] == 10),
                key=lambda r: r["median_finish_time_s"],
                default=None,
            ),
        }
        if best["fastest_safe"] < CEILING_THROTTLES[-1]:
            entry["confirmation"] = confirm_ceiling(addition, best["weight"], best["fastest_safe"])
            entry["failure"] = replay_part3(
                addition, best["weight"], round(best["fastest_safe"] + 0.0025, 4)
            )
        ccw_first = sweep_rows("monza_ccw", addition, (best["weight"],))
        ccw_more = ceiling_rows("monza_ccw", addition, (best["weight"],))
        entry["heldout_monza_ccw"] = {
            "weight": best["weight"],
            "fastest_safe": fastest_safe_of(ccw_first + ccw_more),
            "most_finished": max(r["finished"] for r in ccw_first + ccw_more),
            "fastest_finish_s": min(
                (r["median_finish_time_s"] for r in ccw_first + ccw_more if r["finished"] == 10),
                default=None,
            ),
        }
        got, _, _ = exam_run(
            load(LOOP), MLPPolicy(steering_network(addition, best["weight"], OLD_THROTTLE))
        )
        entry["loop_at_0_24"] = {k: got[k] for k in (*COUNTS, "median_finish_time_s")}
        print(
            f"  ceiling  {addition}: best weight {best['weight']:g}, fastest safe "
            f"{best['fastest_safe']}, monza_ccw {entry['heldout_monza_ccw']['fastest_safe']}"
        )
        out[addition] = entry
    return out


def ceiling_rows(track_name: str, addition: str, weights: tuple) -> list[dict]:
    """Like :func:`sweep_rows`, at the throttles above the first sweep's top."""
    settings = [(w, t) for w in weights for t in CEILING_THROTTLES]
    networks = [steering_network(addition, w, t) for w, t in settings]
    result = evaluate(networks, load(track_name), RandomSearchSettings(spec=SPEC))
    return [
        {
            "weight": w,
            "throttle": t,
            **track_row(result.status[i], result.progress_frac[i], result.finish_time[i]),
        }
        for i, (w, t) in enumerate(settings)
    ]


def confirm_ceiling(addition: str, weight: float, safe: float) -> dict:
    """The extension's best at its limit and one step above, in batches of 10 on monza_cw."""
    track, out = load(MONZA), {}
    for label, t in (("at_safe", safe), ("one_step_above", round(safe + 0.0025, 4))):
        got, _, _ = exam_run(track, MLPPolicy(steering_network(addition, weight, t)))
        out[label] = {
            "throttle": t,
            **{k: got[k] for k in (*COUNTS, "progress_frac_median", "median_finish_time_s")},
        }
    above = out["one_step_above"]
    out["confirmed"] = (
        out["at_safe"]["crashed"] + out["at_safe"]["stalled"] == 0
        and above["crashed"] + above["stalled"] > 0
    )
    return out


def figure_part3(part: dict) -> None:
    """Fastest safe throttle on monza_cw per weight, one panel per addition."""
    import matplotlib.pyplot as plt

    names = list(ADDITIONS)
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 3.4), sharey=True)
    for ax, name in zip(axes, names, strict=True):
        rows = part["per_weight"][name]
        if name in part.get("ceiling", {}):  # the extension measured the censored weights
            extended = {p["weight"]: p for p in part["ceiling"][name]["per_weight"]}
            rows = [extended.get(r["weight"], r) for r in rows]
        x = np.arange(len(rows))
        y = [r["fastest_safe"] if r["fastest_safe"] is not None else np.nan for r in rows]
        colours = [
            "tab:green" if r["most_finished_any_throttle"] == 10 else "tab:blue" for r in rows
        ]
        ax.bar(x, np.array(y) - 0.17, bottom=0.17, color=colours)
        ax.axhline(S1B_FASTEST_SAFE[MONZA], color="black", lw=1, label="S1b: 0.19")
        ax.axhline(NEEDED_THROTTLE, color="red", ls="--", lw=1, label="needed: about 0.205")
        ax.set_xticks(x, [f"{r['weight']:g}" for r in rows], fontsize=7)
        ax.set_title(name.replace("_", " "))
        ax.set_xlabel("weight")
        ax.set_ylim(0.17, 0.245)
    axes[0].set_ylabel("fastest safe throttle, monza_cw")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle(
        "S1c part 3: one more steering input at a time"
        " (green: some throttle finishes; no bar: crashes even at 0.18)",
        y=1.04,
    )
    fig.savefig(FIGURES_DIR / "s1c_steering_inputs.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def print_part3(part: dict) -> None:
    for name, b in part.get("best", {}).items():
        print(f"  part 3 {name}: weight {b['weight']:g}, fastest safe {b['fastest_safe']}")
    for h, v in part.get("hypotheses", {}).items():
        print(f"  part 3 {h}: {'supported' if v['supported'] else 'not supported'}")


# ── part 4: sensor noise (limitation L1.4) ──────────────────────────────────────────────────

PART4 = "part4_sensor_noise"
NOISE_LEVELS_M = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)  # sigma: the typical ray error in metres
NOISE_SEEDS = tuple(range(10))
NOISE_SEED = 1004  # part 4's own master seed; each (sigma, seed) gets a named child stream
SURVIVE_SHARE = 0.9  # "survived": at least 90 of the 100 drives of a level finish
NOISE_DRIVERS = ("hand_neuron", "two_neurons")


def noise_rng(sigma: float, seed: int):
    """The error stream of one (sigma, seed): the same for every driver."""
    return child_rng(make_rng(NOISE_SEED), f"sigma {sigma:g} seed {seed}")


def driver_network(name: str) -> Network:
    """The old neuron or the new two-neuron driver, from their baseline files."""
    if name == "hand_neuron":
        return hand_neuron_network(load_hand_neuron())
    if name == "two_neurons":
        config = load_two_neurons()
        return two_neurons_network(config["neuron"], config["throttle_neuron"])
    raise ValueError(f"unknown driver {name!r}")


def noisy_drive(net: Network, track_name: str, sigma: float, seed: int, keep: bool = False):
    """The ten exam-like starts of ``track_name`` as one batch, behind noisy distance sensors.

    Returns (endings, progress fractions, recording, the NoisySensors wrapper). ``sigma`` 0 is the
    clean drive (the wrapper then adds errors of size 0).
    """
    track = load(track_name)
    world = World(track, rules(track))
    s0, lateral = exam_starts(track.length)
    world.reset(s0=s0, lateral=lateral)
    sensors = NoisySensors(MLPPolicy(net), sigma, noise_rng(sigma, seed), keep=keep)
    rec = run_episode(world, sensors)
    frac = np.minimum(rec.progress[-1] / (world.config.target_laps * track.length), 1.0)
    endings = [STATUS_NAMES[int(s)] for s in rec.status]
    return endings, [round(float(f), 4) for f in frac], rec, sensors


def survived(levels: list[dict]) -> float | None:
    """The largest sigma at which this level and every smaller one finish at least 90 % of their
    drives; 0.0 when even the smallest level does not, None for an empty table."""
    if not levels:
        return None
    best = 0.0
    for row in sorted(levels, key=lambda r: r["sigma_m"]):
        if row["finished"] < SURVIVE_SHARE * row["drives"]:
            break
        best = row["sigma_m"]
    return best


def reproduce_part4() -> dict:
    """Step 1: S12's mean progress of the old neuron at every noise size, from S12's streams."""
    import study_s12 as s12

    stored = json.loads((ROOT / "docs" / "studies" / "S12_results.json").read_text("utf-8"))
    want = stored["baselines"]["hand_neuron"]["by_size"]["noise"]
    net = driver_network("hand_neuron")
    got = []
    for size in s12.NOISE_M:
        progress = []
        for r in range(s12.NOISE_REPEATS):
            c = s12.Condition("noise", size, repeat=r)
            world = s12.world_for(c)
            rec = run_episode(world, s12.sensing(MLPPolicy(net), c))
            progress += [e["progress_frac"] for e in s12.kept_episodes(rec)]
        got.append(float(np.mean(progress)))
    same = [abs(g - w["median"]) < 1e-12 for g, w in zip(got, want, strict=True)]
    for size, g, ok in zip(s12.NOISE_M, got, same, strict=True):
        print(f"  reproduce  {'same' if ok else 'DIFFERS'}  S12 noise {size:g} m: {g:.4f}")
    if not all(same):
        raise SystemExit("S12's noise numbers did not come back: stop (L1.4 escalation)")
    return {"all_same": True, "sigma_m": list(s12.NOISE_M), "mean_progress": got}


def level_row(sigma: float, per_seed: list[tuple[list[str], list[float]]]) -> dict:
    endings = [e for ends, _ in per_seed for e in ends]
    progress = [p for _, prog in per_seed for p in prog]
    finished_per_seed = [ends.count("finished") for ends, _ in per_seed]
    return {
        "sigma_m": sigma,
        "drives": len(endings),
        **{k: endings.count(k) for k in COUNTS},
        "mean_progress": round(float(np.mean(progress)), 4),
        "finished_per_seed": finished_per_seed,
        "finished_per_seed_median": float(np.median(finished_per_seed)),
    }


def noise_failure(net: Network, track_name: str, sigma: float, seed: int) -> dict:
    """Step 5: the first crash of one noisy batch: when, where, and the readings it was shown
    against the true ones over its last second."""
    track = load(track_name)
    endings, _, rec, sensors = noisy_drive(net, track_name, sigma, seed, keep=True)
    crashed = [i for i, e in enumerate(endings) if e == "crashed"]
    if not crashed:
        return {"note": "no crash"}
    last = {i: int(np.flatnonzero(rec.alive[:, i])[-1]) for i in crashed}
    car = min(crashed, key=lambda i: last[i])
    step = last[car]
    world = World(track, rules(track))
    report = crash_report(track, rec, world, car)
    window = range(max(0, step - 29), step + 1)  # the last second
    true = rec.observation[list(window), car, :5]
    seen = np.array([sensors.seen[s][car, :5] for s in window])
    return {
        "track": track_name,
        "sigma_m": sigma,
        "seed": seed,
        "start_index": car,
        "time_s": round(step * world.dt, 2),
        **report,
        "place": place_of(track, report["lap_position_m"])
        if track_name.startswith("monza")
        else None,
        "last_second_mean_abs_error_m": round(float(np.mean(np.abs(seen - true)) * 50.0), 2),
        "steer_last_second": [round(float(rec.action[s, car, 0]), 3) for s in window],
        "throttle_last_second": [round(float(rec.action[s, car, 1]), 3) for s in window],
    }


def drive_part4() -> dict:
    """Steps 1 and 3 to 5 of the L1.4 Brief."""
    out = {"reproduce": reproduce_part4(), "levels": {}, "survived": {}}
    for name in NOISE_DRIVERS:
        net = driver_network(name)
        out["levels"][name], out["survived"][name] = {}, {}
        for track_name in TRAINING_TRACKS:
            rows = []
            for sigma in NOISE_LEVELS_M:
                per_seed = [noisy_drive(net, track_name, sigma, k)[:2] for k in NOISE_SEEDS]
                rows.append(level_row(sigma, per_seed))
                print(
                    f"  noise  {name} {track_name} {sigma:g} m: {rows[-1]['finished']}/100 "
                    f"finished, progress {rows[-1]['mean_progress']}"
                )
            out["levels"][name][track_name] = rows
            out["survived"][name][track_name] = survived(rows)
    loop_rows = out["levels"]["two_neurons"][LOOP]
    first = next((r for r in loop_rows if r["crashed"] > 0), None)
    if first is not None:
        seed = next(k for k in NOISE_SEEDS if first["finished_per_seed"][k] < 10)
        out["failure"] = noise_failure(driver_network("two_neurons"), LOOP, first["sigma_m"], seed)
    out["hypotheses"] = judge_part4(out)
    return out


def judge_part4(out: dict) -> dict:
    """The part 4 hypotheses of S1c.md, judged against the numbers."""
    surv, levels = out["survived"], out["levels"]
    step = {s: i for i, s in enumerate((0.0, *NOISE_LEVELS_M))}

    def rises(rows: list[dict]) -> float:
        return max(
            (b["mean_progress"] - a["mean_progress"] for a, b in zip(rows, rows[1:], strict=False)),
            default=0.0,
        )

    at_1m = {n: next(r for r in levels[n][LOOP] if r["sigma_m"] == 1.0) for n in NOISE_DRIVERS}
    worst_rise = {
        f"{n} {t}": round(rises(levels[n][t]), 4) for n in NOISE_DRIVERS for t in TRAINING_TRACKS
    }
    return {
        "H1": {
            "survived": surv["hand_neuron"][LOOP],
            "supported": surv["hand_neuron"][LOOP] <= 0.25,
        },
        "H2": {
            "old": surv["hand_neuron"][LOOP],
            "new": surv["two_neurons"][LOOP],
            "supported": abs(step[surv["two_neurons"][LOOP]] - step[surv["hand_neuron"][LOOP]])
            <= 1,
        },
        "H3": {
            "loop": surv["two_neurons"][LOOP],
            "monza_cw": surv["two_neurons"][MONZA],
            "supported": surv["two_neurons"][MONZA] <= surv["two_neurons"][LOOP],
        },
        "H4": {"largest_rise": worst_rise, "supported": max(worst_rise.values()) <= 0.02},
        "H5": {
            "finished_at_1m": {n: at_1m[n]["finished"] for n in NOISE_DRIVERS},
            "supported": at_1m["two_neurons"]["finished"] < at_1m["hand_neuron"]["finished"],
        },
    }


def analyse_part4() -> dict:
    """Post hoc (decided after the drives): why the braking driver stands noise that the old
    neuron does not, with the same steering neuron. For every crash of the old neuron on the loop
    at sigma 0.5 m: where, how fast, and the grip speed of that bend; and the speed of the clean
    braking driver (from the start line) at the same places of the lap."""
    track = load(LOOP)
    old = driver_network("hand_neuron")
    world = World(track, rules(track))
    crashes = []
    for k in NOISE_SEEDS:
        endings, _, rec, _ = noisy_drive(old, LOOP, 0.5, k)
        for car, ending in enumerate(endings):
            if ending == "crashed":
                crashes.append(
                    {"seed": k, "start_index": car, **crash_report(track, rec, world, car)}
                )
    _, clean, _ = single_run(track, MLPPolicy(driver_network("two_neurons")))
    driven = clean.progress[: clean.n_steps, 0]
    lap_one = driven < track.length  # the first lap only
    for c in crashes:
        gap = np.abs(driven - c["lap_position_m"])
        first = int(np.argmin(np.where(lap_one, gap, np.inf)))
        c["two_neurons_clean_speed_m_s"] = round(float(clean.v[first, 0]), 1)
    speeds = [c["speed_m_s"] for c in crashes]
    grip = [c["grip_speed_m_s"] for c in crashes]
    new = [c["two_neurons_clean_speed_m_s"] for c in crashes]
    return {
        "note": "post hoc: chosen after the drives were seen",
        "old_neuron_crashes_at_0_5m": len(crashes),
        "median_crash_speed_m_s": float(np.median(speeds)),
        "median_grip_speed_m_s": float(np.median(grip)),
        "crashes_above_grip_speed": int(sum(s > g for s, g in zip(speeds, grip, strict=True))),
        "median_two_neurons_clean_speed_there_m_s": float(np.median(new)),
        "crash_positions_m": sorted(round(c["lap_position_m"]) for c in crashes),
        "crashes": crashes,
    }


def figure_part4(part: dict) -> None:
    """Share finished against sigma, one panel per track, both drivers."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    labels = {"hand_neuron": "old neuron (throttle 0.24)", "two_neurons": "two neurons (brakes)"}
    for ax, track_name in zip(axes, TRAINING_TRACKS, strict=True):
        for name in NOISE_DRIVERS:
            rows = part["levels"][name][track_name]
            x = [0.0] + [r["sigma_m"] for r in rows]
            clean = 1.0 if (name, track_name) != ("hand_neuron", MONZA) else 0.0
            y = [clean] + [r["finished"] / r["drives"] for r in rows]
            ax.plot(range(len(x)), y, "o-", label=labels[name])
        ax.axhline(SURVIVE_SHARE, color="grey", ls="--", lw=0.8)
        ax.set_xticks(range(len(x)), [f"{s:g}" for s in x])
        ax.set_xlabel("sensor noise σ (m)")
        ax.set_title(track_name)
    axes[0].set_ylabel("share of drives finished (100 a level)")
    axes[0].legend(fontsize=8)
    fig.suptitle("S1c part 4: sensor noise (dashed: the 90 % 'survived' line)")
    fig.savefig(FIGURES_DIR / "s1c_sensor_noise.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def print_part4(part: dict) -> None:
    for name, by_track in part.get("survived", {}).items():
        print(f"  part 4 {name}: largest sigma survived {by_track}")
    for h, v in part.get("hypotheses", {}).items():
        print(f"  part 4 {h}: {'supported' if v['supported'] else 'not supported'}")


# ── part 5: physics values (limitation L1.5) ────────────────────────────────────────────────

PART5 = "part5_physics"
CHANGES = (  # one car constant at a time: (name, factor)
    ("grip", 0.75),
    ("grip", 0.9),
    ("grip", 1.1),
    ("grip", 1.25),
    ("drag", 0.5),
    ("drag", 0.75),
    ("drag", 1.5),
    ("drag", 2.0),
    ("brakes", 0.5),
    ("brakes", 0.25),
)
LOOP_THROTTLES = tuple(round(0.10 + 0.01 * i, 2) for i in range(31))  # 0.10 .. 0.40
MONZA_THROTTLES = tuple(round(0.10 + 0.005 * i, 3) for i in range(61))  # 0.10 .. 0.40
RAYS_30_WEIGHT = 2.0  # part 3's best ±30° driver
S1_RECHECK_THROTTLES = (0.2, 0.21, 0.22, 0.23, 0.24, 0.25)  # in both LOOP_THROTTLES and S1b
CONCLUSIONS = ("C1", "C2", "C3", "C4")


def car_of(change: tuple[str, float] | None) -> CarParams:
    """Physics v1's car, or the car with one constant multiplied (``env/disturb.changed_car``)."""
    return DEFAULT_PARAMS if change is None else changed_car({change[0]: change[1]})


def drive_with(networks: list[Network], track_name: str, params: CarParams) -> list[dict]:
    """Every network from the ten exam-like starts of ``track_name``, all in one world, with the
    car ``params``: the loop of ``random_search.drive_population`` with a car argument.

    Car j is network j // 10 on start j % 10. Returns one ``track_row`` per network.
    """
    track = load(track_name)
    settings = RandomSearchSettings(spec=SPEC)
    s0, lateral = settings.starts(track.length)
    n, s = len(networks), len(s0)
    genomes = np.stack([net.flatten() for net in networks])
    policy = PopulationPolicy(Population.from_genomes(SPEC, np.repeat(genomes, s, 0)))
    world = World(track, WorldConfig.for_track(track, settings.target_laps), params)
    world.reset(s0=np.tile(s0, n), lateral=np.tile(lateral, n))
    segments = edge_grid(track)
    obs = np.zeros((world.n, OBSERVATION_SIZE))
    finish_step = np.full(world.n, -1)
    while not world.done:
        run = world.running
        cars = world.cars
        obs[run] = build_observation(
            segments,
            cars.x[run],
            cars.y[run],
            cars.psi[run],
            cars.v[run],
            world.road_heading[run],
            world.params.v_max,
        )
        action = np.clip(policy.act(obs), -1.0, 1.0)
        world.step(action[:, 0], action[:, 1])
        finished = (world.status == Status.FINISHED) & (finish_step < 0)
        finish_step[finished] = world.step_count
    progress = np.clip(world.progress / (settings.target_laps * track.length), 0.0, 1.0)
    finish_time = np.where(world.status == Status.FINISHED, finish_step * world.dt, np.nan)
    status = world.status.reshape(n, s)
    return [
        track_row(status[i], progress.reshape(n, s)[i], finish_time.reshape(n, s)[i])
        for i in range(n)
    ]


def window_of(rows: list[dict]) -> dict:
    """A throttle sweep summarised: the throttles that finish all ten starts, the fastest safe
    throttle (S1b's rule) and the fastest median finish time."""
    full = [r["throttle"] for r in rows if r["finished"] == 10]
    times = [r["median_finish_time_s"] for r in rows if r["finished"] == 10]
    return {
        "full_finish_throttles": full,
        "window": [min(full), max(full)] if full else None,
        "fastest_safe": fastest_safe_of(rows),
        "fastest_full_finish_s": min(times) if times else None,
    }


def sweep_with(driver: str, track_name: str, params: CarParams) -> list[dict]:
    """The old neuron (``"old"``) or the ±30° driver (``"rays_30"``) at every throttle of the
    track's sweep, with the car ``params``."""
    throttles = LOOP_THROTTLES if track_name == LOOP else MONZA_THROTTLES
    addition, weight = (None, 0.0) if driver == "old" else ("rays_30", RAYS_30_WEIGHT)
    rows = drive_with(
        [steering_network(addition, weight, t) for t in throttles], track_name, params
    )
    return [{"throttle": t, **row} for t, row in zip(throttles, rows, strict=True)]


def braking_with(params: CarParams) -> dict:
    """The braking driver on both training tracks, one exam-like batch each."""
    net = driver_network("two_neurons")
    return {name: drive_with([net], name, params)[0] for name in TRAINING_TRACKS}


def car_results(change: tuple[str, float] | None) -> dict:
    """Every drive of part 5 for one car: sweeps of the fixed-throttle drivers (not for a brake
    change: a fixed throttle never brakes) and the braking driver."""
    params = car_of(change)
    out = {"braking": braking_with(params)}
    if change is None or change[0] != "brakes":
        out["old_loop"] = sweep_with("old", LOOP, params)
        out["old_monza"] = sweep_with("old", MONZA, params)
        out["rays_30_monza"] = sweep_with("rays_30", MONZA, params)
        for key in ("old_loop", "old_monza", "rays_30_monza"):
            out[f"{key}_summary"] = window_of(out[key])
    return out


def verdicts(car: dict) -> dict:
    """C1 to C4 for one car: True when the conclusion holds, None when not driven."""
    if "old_loop" not in car:
        c1 = c2 = c4 = None
    else:
        at_024 = next(r for r in car["old_loop"] if r["throttle"] == OLD_THROTTLE)
        c1 = at_024["finished"] == 10 and car["old_loop_summary"]["window"] is not None
        c2 = car["old_monza_summary"]["window"] is None
        c4 = car["rays_30_monza_summary"]["window"] is not None
    c3 = all(car["braking"][name]["finished"] == 10 for name in TRAINING_TRACKS)
    return {"C1": c1, "C2": c2, "C3": c3, "C4": c4}


def reproduce_part5(reference: dict) -> dict:
    """Step 2: factor 1 gives the known numbers; S12's changed-car numbers come back."""
    s1b = json.loads(S1B_RESULTS.read_text(encoding="utf-8"))["s1_recheck"]["rows"]
    checks = {}
    for t in S1_RECHECK_THROTTLES:
        want = next(r for r in s1b if abs(r["throttle"] - t) < 1e-9)
        got = next(r for r in reference["old_loop"] if r["throttle"] == t)
        keys = ("finished", "crashed", "stalled", "timeout", "progress_frac_median")
        checks[f"S1b re-check, loop {t}"] = all(got[k] == want[k] for k in keys)
    checks["old neuron, monza_cw fastest safe 0.19"] = (
        reference["old_monza_summary"]["fastest_safe"] == 0.19
    )
    checks["±30° driver, monza_cw fastest safe 0.235"] = (
        reference["rays_30_monza_summary"]["fastest_safe"] == 0.235
    )
    braking = reference["braking"]
    checks["braking driver 10 / 10 on both, 219.27 s on monza_cw"] = (
        braking[LOOP]["finished"] == 10
        and braking[MONZA]["finished"] == 10
        and braking[MONZA]["median_finish_time_s"] == 219.27
    )
    import study_s12 as s12

    stored = json.loads((ROOT / "docs" / "studies" / "S12_results.json").read_text("utf-8"))
    by_size = stored["baselines"]["hand_neuron"]["by_size"]
    net = driver_network("hand_neuron")
    for kind, factors in (("grip", (0.9,)), ("drag", (0.5, 0.75, 1.5, 2.0))):
        for f in factors:
            world = s12.world_for(s12.Condition(kind, f))
            rec = run_episode(world, MLPPolicy(net))
            got = float(np.mean([e["progress_frac"] for e in s12.kept_episodes(rec)]))
            want = by_size[kind][s12.CAR[kind].index(f)]["median"]
            checks[f"S12 {kind} x{f:g}"] = abs(got - want) < 1e-12
    for name, ok in checks.items():
        print(f"  reproduce  {'same' if ok else 'DIFFERS'}  {name}")
    if not all(checks.values()):
        raise SystemExit("the known numbers did not come back: stop (L1.5 escalation)")
    return {"all_same": True, "checks": checks}


def physics_failure(change: tuple[str, float]) -> dict:
    """Step 7: the braking driver's first failed car under ``change``: where, how fast."""
    params = car_of(change)
    for name in TRAINING_TRACKS:
        track = load(name)
        world = World(track, rules(track), params)
        s0, lateral = exam_starts(track.length)
        world.reset(s0=s0, lateral=lateral)
        rec = run_episode(world, MLPPolicy(driver_network("two_neurons")))
        failed = [i for i in range(10) if STATUS_NAMES[int(rec.status[i])] != "finished"]
        if failed:
            last = {i: int(np.flatnonzero(rec.alive[:, i])[-1]) for i in failed}
            car = min(failed, key=lambda i: last[i])
            report = crash_report(track, rec, world, car)
            report["grip_speed_m_s"] = round(
                float(np.sqrt(params.a_lat_max * report["tightest_radius_m"])), 1
            )
            return {
                "change": list(change),
                "track": name,
                "start_index": car,
                **report,
                "place": place_of(track, report["lap_position_m"])
                if name.startswith("monza")
                else None,
                "throttle_last_second": [
                    round(float(rec.action[s, car, 1]), 3)
                    for s in range(last[car] - 29, last[car] + 1)
                ],
            }
    return {"note": "nothing failed"}


def drive_part5() -> dict:
    """Steps 2 and 4 to 7 of the L1.5 Brief."""
    reference = car_results(None)
    out = {"reproduce": reproduce_part5(reference), "cars": {"physics v1": reference}}
    out["verdicts"] = {"physics v1": verdicts(reference)}
    for change in CHANGES:
        key = f"{change[0]} x{change[1]:g}"
        out["cars"][key] = car_results(change)
        out["verdicts"][key] = verdicts(out["cars"][key])
        print(f"  physics  {key}: {out['verdicts'][key]}")
    first_fail = next(
        (c for c in CHANGES if out["verdicts"][f"{c[0]} x{c[1]:g}"]["C3"] is False), None
    )
    if first_fail is not None:
        out["failure"] = physics_failure(first_fail)
    out["hypotheses"] = judge_part5(out)
    return out


def judge_part5(out: dict) -> dict:
    """The part 5 hypotheses of S1c.md, judged against the numbers."""
    v, cars = out["verdicts"], out["cars"]

    def key(c: tuple[str, float]) -> str:
        return f"{c[0]} x{c[1]:g}"

    fixed = [c for c in CHANGES if c[0] != "brakes"]
    expected_c1_fail = {("grip", 0.75), ("grip", 0.9), ("drag", 0.5)}
    at_024_fails = {
        c: next(r for r in cars[key(c)]["old_loop"] if r["throttle"] == OLD_THROTTLE)["finished"]
        < 10
        for c in fixed
    }
    some_window = {c: cars[key(c)]["old_loop_summary"]["window"] is not None for c in fixed}
    c2_breaks = {c for c in fixed if v[key(c)]["C2"] is False}
    c3_fails = {c for c in CHANGES if v[key(c)]["C3"] is False}
    c4_fails = {c for c in fixed if v[key(c)]["C4"] is False}
    drag_safe = {
        key(c): cars[key(c)]["old_monza_summary"]["fastest_safe"] for c in fixed if c[0] == "drag"
    }
    return {
        "H1": {
            "fails_at_0_24": sorted(key(c) for c, f in at_024_fails.items() if f),
            "loop_window_everywhere": all(some_window.values()),
            "supported": {c for c, f in at_024_fails.items() if f} == expected_c1_fail
            and all(some_window.values()),
        },
        "H2": {
            "monza_finished_with": sorted(key(c) for c in c2_breaks),
            "supported": c2_breaks == {("grip", 1.25)},
        },
        "H3": {
            "fails_with": sorted(key(c) for c in c3_fails),
            "supported": c3_fails <= {("grip", 0.75), ("brakes", 0.25)},
        },
        "H4": {
            "fails_with": sorted(key(c) for c in c4_fails),
            "supported": c4_fails <= {("grip", 0.75)},
        },
        "H5": {
            "fastest_safe": drag_safe,
            "supported": all(
                s is not None
                and abs(s - 0.19 * float(k.split("x")[1])) <= 0.15 * 0.19 * float(k.split("x")[1])
                for k, s in drag_safe.items()
            ),
        },
    }


HIGH_LOOP_THROTTLES = tuple(round(0.41 + 0.01 * i, 2) for i in range(20))  # 0.41 .. 0.60
HIGH_MONZA_THROTTLES = tuple(round(0.405 + 0.005 * i, 3) for i in range(40))  # 0.405 .. 0.60


def extend_part5(part: dict) -> dict:
    """Post hoc, decided after the drives: (1) every sweep whose top throttle 0.40 still ended
    without a crash or stall (only time-outs) is swept on to 0.60, so its window is measured and not
    cut off; the verdicts are then judged again on the joined sweep. (2) One stalled car of the old
    neuron with drag x 0.5 at throttle 0.12: how far it turned and how fast it went, to check that a
    stall at low throttle is the car turning on the spot."""
    out = {"note": "post hoc: the first sweeps' top throttle censored these", "extended": {}}
    verdicts_after = {}
    for car_key, car in part["cars"].items():
        change = (
            None if car_key == "physics v1" else (car_key.split()[0], float(car_key.split("x")[1]))
        )
        joined = dict(car)
        for key, driver, track_name, high in (
            ("old_loop", "old", LOOP, HIGH_LOOP_THROTTLES),
            ("old_monza", "old", MONZA, HIGH_MONZA_THROTTLES),
            ("rays_30_monza", "rays_30", MONZA, HIGH_MONZA_THROTTLES),
        ):
            if key not in car:
                continue
            top = car[key][-1]
            if top["crashed"] + top["stalled"] > 0:
                continue
            addition, weight = (None, 0.0) if driver == "old" else ("rays_30", RAYS_30_WEIGHT)
            rows = drive_with(
                [steering_network(addition, weight, t) for t in high], track_name, car_of(change)
            )
            more = [{"throttle": t, **r} for t, r in zip(high, rows, strict=True)]
            joined[key] = car[key] + more
            joined[f"{key}_summary"] = window_of(joined[key])
            out["extended"][f"{car_key} {key}"] = {
                "rows": more,
                "summary": joined[f"{key}_summary"],
            }
            print(f"  extend  {car_key} {key}: {joined[f'{key}_summary']}")
        verdicts_after[car_key] = verdicts(joined)
    out["verdicts"] = verdicts_after

    track = load(LOOP)
    world = World(track, rules(track), car_of(("drag", 0.5)))
    s0, lateral = exam_starts(track.length)
    world.reset(s0=s0, lateral=lateral)
    rec = run_episode(world, MLPPolicy(steering_network(None, 0.0, 0.12)))
    stalled = [i for i in range(10) if STATUS_NAMES[int(rec.status[i])] == "stalled"]
    if stalled:
        car = stalled[0]
        alive = np.flatnonzero(rec.alive[:, car])
        psi = np.unwrap(rec.psi[alive, car])
        out["stall_look"] = {
            "start_index": car,
            "time_s": round(float(len(alive) * world.dt), 2),
            "turned_rad": round(float(abs(psi[-1] - psi[0])), 2),
            "max_speed_m_s": round(float(rec.v[alive, car].max()), 2),
            "progress_m": round(float(rec.progress[-1, car]), 1),
        }
    return out


def figure_part5(part: dict) -> None:
    """Conclusion × car: held (green), broke (red), not driven (grey)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    judged = part.get("extension", {}).get("verdicts", part["verdicts"])
    cars = list(judged)
    grid = np.array(
        [[{True: 2, False: 0, None: 1}[judged[c][k]] for c in cars] for k in CONCLUSIONS]
    )
    fig, ax = plt.subplots(figsize=(11, 2.9))
    ax.imshow(grid, cmap=ListedColormap(["#d9534f", "#cccccc", "#5cb85c"]), vmin=0, vmax=2)
    words = {2: "holds", 0: "breaks", 1: "–"}
    for i in range(len(CONCLUSIONS)):
        for j in range(len(cars)):
            ax.text(j, i, words[grid[i, j]], ha="center", va="center", fontsize=8)
    labels = {
        "C1": "C1 old neuron laps the loop at 0.24",
        "C2": "C2 no fixed throttle finishes Monza",
        "C3": "C3 braking driver finishes both",
        "C4": "C4 ±30° rays finish Monza, fixed throttle",
    }
    ax.set_yticks(range(len(CONCLUSIONS)), [labels[k] for k in CONCLUSIONS], fontsize=8)
    ax.set_xticks(range(len(cars)), cars, rotation=30, ha="right", fontsize=8)
    ax.set_title("S1c part 5: which conclusions survive a changed car (one constant at a time)")
    fig.savefig(FIGURES_DIR / "s1c_physics.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def print_part5(part: dict) -> None:
    for car, v in part.get("verdicts", {}).items():
        print(f"  part 5 {car}: {v}")
    for h, v in part.get("hypotheses", {}).items():
        print(f"  part 5 {h}: {'supported' if v['supported'] else 'not supported'}")


# ── part 6: starting speed (limitation L1.6) ────────────────────────────────────────────────

PART6 = "part6_start_speed"
START_SPEEDS = (0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0)  # m/s


def speed_run(net: Network, track_name: str, speed: float):
    """The ten exam-like starts as one batch, every car starting at ``speed`` m/s."""
    track = load(track_name)
    world = World(track, rules(track))
    s0, lateral = exam_starts(track.length)
    world.reset(s0=s0, lateral=lateral, speed=speed)
    rec = run_episode(world, MLPPolicy(net))
    return summarise(track, world, rec), rec, world


def speed_row(net: Network, track_name: str, speed: float) -> dict:
    """One batch's counts, median time, and every crash: start, place, time, speed, distance."""
    summary, rec, world = speed_run(net, track_name, speed)
    track = load(track_name)
    crashes = []
    for car in range(10):
        if STATUS_NAMES[int(rec.status[car])] == "crashed":
            report = crash_report(track, rec, world, car)
            crashes.append(
                {
                    "start_index": car,
                    **report,
                    "place": place_of(track, report["lap_position_m"])
                    if track_name.startswith("monza")
                    else None,
                }
            )
    return {
        "start_speed_m_s": speed,
        **{k: summary[k] for k in (*COUNTS, "progress_frac_median", "median_finish_time_s")},
        "crashes": crashes,
    }


def reproduce_part6() -> dict:
    """Step 1: starting speed 0 gives the known numbers."""
    s1b = json.loads(S1B_RESULTS.read_text(encoding="utf-8"))
    recheck = next(r for r in s1b["s1_recheck"]["rows"] if r["throttle"] == OLD_THROTTLE)
    old, new = driver_network("hand_neuron"), driver_network("two_neurons")
    loop_old, _, _ = speed_run(old, LOOP, 0.0)
    monza_old, _, _ = speed_run(old, MONZA, 0.0)
    loop_new, _, _ = speed_run(new, LOOP, 0.0)
    monza_new, _, _ = speed_run(new, MONZA, 0.0)
    stored = s1b[MONZA]["baseline"]["baseline_exam_like"]
    checks = {
        "old neuron, loop = S1b re-check at 0.24": all(
            loop_old[k] == recheck[k] for k in (*COUNTS, "progress_frac_median")
        ),
        "old neuron, monza_cw = S1b baseline": all(
            monza_old[k] == stored[k] for k in (*COUNTS, "progress_frac_median")
        ),
        "braking driver 10 / 10 on both, 219.27 s on monza_cw": loop_new["finished"] == 10
        and monza_new["finished"] == 10
        and monza_new["median_finish_time_s"] == 219.27,
    }
    for name, ok in checks.items():
        print(f"  reproduce  {'same' if ok else 'DIFFERS'}  {name}")
    if not all(checks.values()):
        raise SystemExit("the known numbers did not come back: stop (L1.6 escalation)")
    return {"all_same": True, "checks": checks}


def drive_part6() -> dict:
    """Steps 1 and 3 to 5 of the L1.6 Brief."""
    out = {"reproduce": reproduce_part6(), "rows": {}}
    for name in NOISE_DRIVERS:
        net = driver_network(name)
        out["rows"][name] = {}
        for track_name in TRAINING_TRACKS:
            rows = [speed_row(net, track_name, v) for v in START_SPEEDS]
            out["rows"][name][track_name] = rows
            print(
                f"  speeds  {name} {track_name}: "
                + ", ".join(f"{r['start_speed_m_s']:g}: {r['finished']}" for r in rows)
            )
    loop_old = out["rows"]["hand_neuron"][LOOP]
    first = next((r for r in loop_old if r["crashed"] > 0), None)
    if first is not None:
        crash = min(first["crashes"], key=lambda c: c["time_s"])
        out["failure"] = {"start_speed_m_s": first["start_speed_m_s"], **crash}
    out["hypotheses"] = judge_part6(out)
    return out


def judge_part6(out: dict) -> dict:
    """The part 6 hypotheses of S1c.md, judged against the numbers."""
    rows = out["rows"]

    def at(name: str, track_name: str, v: float) -> dict:
        return next(r for r in rows[name][track_name] if r["start_speed_m_s"] == v)

    loop_old = {v: at("hand_neuron", LOOP, v) for v in START_SPEEDS}
    new_all = {
        f"{t} {v:g}": at("two_neurons", t, v)["finished"]
        for t in TRAINING_TRACKS
        for v in START_SPEEDS
    }
    rest = at("two_neurons", MONZA, 0.0)["median_finish_time_s"]
    monza_times = {v: at("two_neurons", MONZA, v)["median_finish_time_s"] for v in START_SPEEDS}
    return {
        "H1": {
            "finished": {f"{v:g}": r["finished"] for v, r in loop_old.items()},
            "supported": all(loop_old[v]["finished"] == 10 for v in START_SPEEDS if v <= 20)
            and loop_old[25.0]["crashed"] >= 1
            and loop_old[30.0]["crashed"] >= 5,
        },
        "H2": {"finished": new_all, "supported": all(f == 10 for f in new_all.values())},
        "H3": {
            "monza_times_s": {f"{v:g}": s for v, s in monza_times.items()},
            "supported": all(
                s is not None and abs(s - 219.27) <= 5.0 and s <= rest for s in monza_times.values()
            ),
        },
        "H4": {
            "finished": {f"{v:g}": at("hand_neuron", MONZA, v)["finished"] for v in START_SPEEDS},
            "supported": all(at("hand_neuron", MONZA, v)["finished"] == 0 for v in START_SPEEDS),
        },
    }


def figure_part6(part: dict) -> None:
    """Finishes against starting speed, both drivers, one panel per training track."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    labels = {"hand_neuron": "old neuron (throttle 0.24)", "two_neurons": "two neurons (brakes)"}
    for ax, track_name in zip(axes, TRAINING_TRACKS, strict=True):
        for name in NOISE_DRIVERS:
            rows = part["rows"][name][track_name]
            ax.plot(
                [r["start_speed_m_s"] for r in rows],
                [r["finished"] for r in rows],
                "o-",
                label=labels[name],
            )
        ax.set_xlabel("starting speed (m/s)")
        ax.set_title(track_name)
        ax.set_ylim(-0.5, 10.5)
    axes[0].set_ylabel("finished (of 10)")
    axes[0].legend(fontsize=8)
    fig.suptitle("S1c part 6: starting speed")
    fig.savefig(FIGURES_DIR / "s1c_start_speed.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def print_part6(part: dict) -> None:
    for h, v in part.get("hypotheses", {}).items():
        print(f"  part 6 {h}: {'supported' if v['supported'] else 'not supported'}")


# ── part 7: the radius the car really drove (limitation L1.7) ───────────────────────────────

PART7 = "part7_driven_radius"
BEFORE_M, HALF_SPAN_M = 40.0, 5.0  # S1b's measure: the last 40 m, heading change across 10 m


def path_of(rec, car: int, end: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The car's own path up to frame ``end`` (inclusive): distance driven (m), heading (rad,
    unwrapped) and speed at every frame."""
    x, y = rec.x[: end + 1, car], rec.y[: end + 1, car]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    return s, np.unwrap(rec.psi[: end + 1, car]), rec.v[: end + 1, car]


def driven_radius(s: np.ndarray, psi: np.ndarray, before: float = BEFORE_M) -> float:
    """The tightest radius of the driven path over its last ``before`` metres, measured as S1b
    measures the road: at every metre, the heading change across 10 m (5 m either side), radius
    10 / |change|. Points closer than 5 m to either end of the path are left out."""
    end = s[-1]
    probe = np.arange(max(end - before, HALF_SPAN_M), end - HALF_SPAN_M + 1e-9, 1.0)
    if len(probe) == 0:
        return float("inf")
    turn = np.abs(np.interp(probe + HALF_SPAN_M, s, psi) - np.interp(probe - HALF_SPAN_M, s, psi))
    return round(float(2.0 * HALF_SPAN_M / max(turn.max(), 1e-9)), 1)


def last_metres_radius(s: np.ndarray, psi: np.ndarray, metres: float = 10.0) -> float:
    """The radius of the path's last ``metres`` m: metres / |heading change over them|."""
    turn = abs(float(psi[-1] - np.interp(s[-1] - metres, s, psi)))
    return round(metres / max(turn, 1e-9), 1)


def grip_limited_share(rec, car: int, end: int, steps: int = 30) -> float:
    """The share of the car's last ``steps`` steps in which its steering asked for more curvature
    than grip allows: |tan(steer · delta_max) / wheelbase| > a_lat_max / max(v², 1)."""
    p = DEFAULT_PARAMS
    idx = np.arange(max(0, end - steps), end)
    asked = np.abs(np.tan(rec.action[idx, car, 0] * p.delta_max) / p.wheelbase)
    allowed = p.a_lat_max / np.maximum(rec.v[idx + 1, car] ** 2, 1.0)
    return round(float(np.mean(asked > allowed)), 3)


def measure_floor_ok(s: np.ndarray, psi: np.ndarray, v: np.ndarray) -> bool:
    """H4's check on the measure: at every point the driven radius over 10 m is at least 98 % of
    v² / a_lat_max for the slowest speed in those 10 m (physics v1 caps the curvature there)."""
    if s[-1] < 2 * HALF_SPAN_M + 1:
        return True
    probe = np.arange(HALF_SPAN_M, s[-1] - HALF_SPAN_M, 1.0)
    turn = np.abs(np.interp(probe + HALF_SPAN_M, s, psi) - np.interp(probe - HALF_SPAN_M, s, psi))
    radius = 2.0 * HALF_SPAN_M / np.maximum(turn, 1e-12)
    lo = np.searchsorted(s, probe - HALF_SPAN_M)
    hi = np.searchsorted(s, probe + HALF_SPAN_M, side="right")
    v_min = np.array([v[a:b].min() if b > a else v[a] for a, b in zip(lo, hi, strict=True)])
    floor = DEFAULT_PARAMS.a_lat_max / np.maximum(v_min**2, 1.0)
    return bool(np.all(radius >= 0.98 / floor))


def crash_frame(rec, car: int) -> int:
    """The first frozen frame of a crashed car (where ``crash_report`` reads its place)."""
    return int(np.flatnonzero(rec.alive[:, car])[-1]) + 1


def radius_row(track, rec, world, car: int) -> dict:
    """One crash: S1b's report, the driven radius and the grip checks."""
    report = crash_report(track, rec, world, car)
    end = crash_frame(rec, car)
    s, psi, v = path_of(rec, car, end)
    driven = driven_radius(s, psi)
    return {
        "start_index": car,
        **report,
        "driven_radius_m": driven,
        "driven_grip_speed_m_s": round(float(np.sqrt(DEFAULT_PARAMS.a_lat_max * driven)), 1),
        "last_10m_radius_m": last_metres_radius(s, psi),
        "v2_over_grip_m": round(float(v[-1] ** 2 / DEFAULT_PARAMS.a_lat_max), 1),
        "grip_limited_share_last_second": grip_limited_share(rec, car, end),
        "measure_floor_ok": measure_floor_ok(s, psi, v),
    }


def reproduce_part7() -> tuple[dict, dict]:
    """Step 1: S1b's baseline crash reports come back exactly; returns the checks and the
    recordings (track name -> list of (label, track, rec, world, cars))."""
    s1b = json.loads(S1B_RESULTS.read_text(encoding="utf-8"))
    baseline = load_baseline()
    checks, drives = {}, {}
    for name in MONZAS:
        track = load(name)
        _, rec, world = exam_run(track, baseline)
        got = [crash_report(track, rec, world, i) for i in range(rec.n_cars)]
        checks[f"{name} exam-like"] = (
            as_json(got) == s1b[name]["baseline"]["baseline_exam_like_cars"]
        )
        _, rec1, world1 = single_run(track, baseline)
        got1 = crash_report(track, rec1, world1)
        checks[f"{name} start line"] = (
            as_json(got1) == s1b[name]["baseline"]["baseline_from_start_line"]
        )
        drives[name] = [
            ("exam-like", track, rec, world, range(rec.n_cars)),
            ("start line", track, rec1, world1, [0]),
        ]
    for name, ok in checks.items():
        print(f"  reproduce  {'same' if ok else 'DIFFERS'}  S1b baseline crashes, {name}")
    if not all(checks.values()):
        raise SystemExit("S1b's crash reports did not come back: stop (L1.7 escalation)")
    return {"all_same": True, "checks": checks}, drives


def braking_through(track_name: str, places: list[float]) -> list[dict]:
    """The braking driver from the start line: at each lap position of ``places`` (first pass),
    its speed and its driven radius over the 40 m before."""
    track = load(track_name)
    _, rec, _ = single_run(track, MLPPolicy(driver_network("two_neurons")))
    n = rec.n_steps
    lap = track.project(np.column_stack([rec.x[:n, 0], rec.y[:n, 0]])).s
    out = []
    for place in places:
        gap = np.abs(lap - place)
        gap = np.minimum(gap, track.length - gap)
        step = int(np.flatnonzero(gap < 1.0)[0])
        s, psi, v = path_of(rec, 0, step)
        out.append(
            {
                "lap_position_m": place,
                "speed_m_s": round(float(v[-1]), 1),
                "driven_radius_m": driven_radius(s, psi),
            }
        )
    return out


def drive_part7() -> dict:
    """Steps 1, 3 and 4 of the L1.7 Brief."""
    reproduce, drives = reproduce_part7()
    out = {"reproduce": reproduce, "crashes": {}, "braking_driver": {}}
    for name, batches in drives.items():
        rows = []
        for label, track, rec, world, cars in batches:
            for car in cars:
                if STATUS_NAMES[int(rec.status[car])] == "crashed":
                    rows.append({"drive": label, **radius_row(track, rec, world, car)})
        out["crashes"][name] = rows
        braking = braking_through(name, [r["lap_position_m"] for r in rows])
        for row, b in zip(rows, braking, strict=True):
            row["braking_driver"] = b
        print(
            f"  radius  {name}: {len(rows)} crashes, centre-line median "
            f"{np.median([r['tightest_radius_m'] for r in rows]):.1f} m, driven median "
            f"{np.median([r['driven_radius_m'] for r in rows]):.1f} m"
        )
    out["hypotheses"] = judge_part7(out)
    return out


def judge_part7(out: dict) -> dict:
    """The part 7 hypotheses of S1c.md, judged against the numbers."""
    rows = [r for name in MONZAS for r in out["crashes"][name]]
    h2_rows = [
        r["grip_limited_share_last_second"] >= 0.9
        and abs(r["last_10m_radius_m"] - r["v2_over_grip_m"]) <= 0.1 * r["v2_over_grip_m"]
        for r in rows
    ]
    wider = [r["braking_driver"]["driven_radius_m"] >= r["tightest_radius_m"] for r in rows]
    return {
        "H1": {
            "crashes": len(rows),
            "driven_wider": sum(r["driven_radius_m"] > r["tightest_radius_m"] for r in rows),
            "supported": all(r["driven_radius_m"] > r["tightest_radius_m"] for r in rows),
        },
        "H2": {"at_grip_limit": sum(h2_rows), "supported": all(h2_rows)},
        "H3": {
            "braking_driver_wider_or_equal": sum(wider),
            "of": len(wider),
            "supported": sum(wider) >= 0.8 * len(wider),
        },
        "H4": {
            "measure_ok": sum(r["measure_floor_ok"] for r in rows),
            "supported": all(r["measure_floor_ok"] for r in rows),
        },
    }


def figure_part7(part: dict) -> None:
    """Centre-line radius against driven radius per crash, and the braking driver there."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, name in zip(axes, MONZAS, strict=True):
        rows = sorted(part["crashes"][name], key=lambda r: r["lap_position_m"])
        x = np.arange(len(rows))
        ax.scatter(x, [r["tightest_radius_m"] for r in rows], label="centre line (S1b)", marker="s")
        ax.scatter(x, [r["driven_radius_m"] for r in rows], label="old neuron's path (crashed)")
        ax.scatter(
            x,
            [r["braking_driver"]["driven_radius_m"] for r in rows],
            label="braking driver's path (finished)",
            marker="^",
        )
        ax.set_xticks(
            x, [r["place"].replace(" chicane", "") for r in rows], rotation=60, fontsize=7
        )
        ax.set_yscale("log")
        ax.set_title(name)
    axes[0].set_ylabel("tightest radius in the last 40 m (m)")
    axes[0].legend(fontsize=7)
    fig.suptitle("S1c part 7: the road's radius against the radius really driven, per crash")
    fig.savefig(FIGURES_DIR / "s1c_driven_radius.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def print_part7(part: dict) -> None:
    for h, v in part.get("hypotheses", {}).items():
        print(f"  part 7 {h}: {'supported' if v['supported'] else 'not supported'}")


# ── figures (need matplotlib) ───────────────────────────────────────────────────────────────


def make_figures(part: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    drive = part["drive"]
    rows = drive["grid"]["rows"]
    chosen = drive["choice"]["chosen"]

    # 1. the grid: finishes on monza_cw for each (w_c, w_v), one panel per bias
    fig, axes = plt.subplots(1, len(BIASES), figsize=(3.1 * len(BIASES), 3.4), sharey=True)
    for ax, b in zip(axes, BIASES, strict=True):
        cells = np.full((len(W_SPEED), len(W_CENTRE)), np.nan)
        for r in rows:
            if r["bias"] == b:
                i, j = W_SPEED.index(r["w_speed"]), W_CENTRE.index(r["w_centre"])
                both = r[LOOP]["finished"] == 10
                cells[i, j] = r[MONZA]["finished"] if both else -1
        image = ax.imshow(cells, cmap="viridis", vmin=-1, vmax=10, origin="lower")
        for i in range(len(W_SPEED)):
            for j in range(len(W_CENTRE)):
                value = int(cells[i, j])
                ax.text(
                    j,
                    i,
                    "x" if value < 0 else str(value),
                    ha="center",
                    va="center",
                    color="white" if value < 6 else "black",
                    fontsize=7,
                )
        if chosen["bias"] == b:
            ax.add_patch(
                plt.Rectangle(
                    (
                        W_CENTRE.index(chosen["w_centre"]) - 0.5,
                        W_SPEED.index(chosen["w_speed"]) - 0.5,
                    ),
                    1,
                    1,
                    fill=False,
                    edgecolor="red",
                    linewidth=2,
                )
            )
        ax.set_title(f"bias b = {b:g}")
        ax.set_xticks(range(len(W_CENTRE)), [f"{w:g}" for w in W_CENTRE])
        ax.set_xlabel("w_c (centre ray)")
    axes[0].set_yticks(range(len(W_SPEED)), [f"{w:g}" for w in W_SPEED])
    axes[0].set_ylabel("w_v (speed)")
    fig.colorbar(
        image, ax=axes, shrink=0.8, label="finishes on monza_cw (x: not 10/10 on the loop)"
    )
    fig.suptitle("S1c part 1: throttle neurons that finish (red: the one chosen)")
    fig.savefig(FIGURES_DIR / "s1c_grid.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 2. speed and throttle from the start line of monza_cw, new driver against the old neuron
    track = load(MONZA)
    lines = {
        "two neurons": MLPPolicy(network(chosen)),
        "old neuron (throttle 0.24)": load_baseline(),
    }
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    for label, pol in lines.items():
        _, rec, _ = single_run(track, pol)
        progress = rec.progress[: rec.n_steps, 0]
        top.plot(progress, rec.v[: rec.n_steps, 0], label=label, linewidth=1)
        bottom.plot(progress, rec.action[:, 0, 1], label=label, linewidth=1)
    for name, (start, length) in sections(track).items():
        if "chicane" in name:
            for ax in (top, bottom):
                ax.axvspan(start, start + length, color="grey", alpha=0.2)
            top.text(start, 29, name.replace(" chicane", ""), fontsize=7)
    top.set_ylabel("speed (m/s)")
    bottom.set_ylabel("throttle (negative brakes)")
    bottom.axhline(0, color="black", linewidth=0.5)
    bottom.set_xlabel("metres driven from the start line (grey: chicanes, first lap)")
    bottom.set_xlim(0, track.length * 1.05)
    top.legend(loc="lower right")
    fig.suptitle("S1c part 1: the braking driver on monza_cw, first lap")
    fig.savefig(FIGURES_DIR / "s1c_speed_throttle.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 3. the exam: finishes per track, old neuron against two neurons
    exam = part["baselines"]["exam"]
    names = list(exam["hand_neuron"]["tracks"])
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for k, (label, key) in enumerate(
        (("old neuron", "hand_neuron"), ("two neurons", "two_neurons"))
    ):
        values = [exam[key]["tracks"][n]["finished"] for n in names]
        ax.bar(x + (k - 0.5) * 0.38, values, width=0.38, label=label)
    ax.set_xticks(x, [n.replace("_", " ") for n in names], fontsize=8)
    ax.set_ylabel("finished (of 10)")
    ax.set_ylim(0, 10.5)
    ax.legend()
    ax.set_title("Driving Exam v1: training track first, then the held-out tracks")
    fig.savefig(FIGURES_DIR / "s1c_exam.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"figures written to {FIGURES_DIR.relative_to(ROOT)}")


# ── main ────────────────────────────────────────────────────────────────────────────────────


def read_results() -> dict:
    if RESULTS_FILE.exists():
        return json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    return {"study": STUDY, "parts": {}}


def write_results(results: dict) -> None:
    RESULTS_FILE.write_text(
        json.dumps(results, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )


def print_part1(part: dict) -> None:
    drive = part.get("drive")
    if drive:
        choice = drive["choice"]
        print(f"chosen throttle neuron: {choice['chosen']}")
        for attempt in choice["attempts"]:
            print(
                f"  {LOOP}: {attempt[LOOP]['finished']}/10, "
                f"{MONZA}: {attempt[MONZA]['finished']}/10, "
                f"median {attempt[MONZA]['median_finish_time_s']} s"
            )
    if "baselines" in part:
        for name, card in part["baselines"]["exam"].items():
            print(
                f"{name}: "
                + ", ".join(f"{t} {v['finished']}/10" for t, v in card["tracks"].items())
            )
        for h, v in part["baselines"]["hypotheses"].items():
            if h.startswith("H"):
                print(f"  {h}: {'supported' if v['supported'] else 'not supported'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--drive", action="store_true", help="part 1's drives (about 3 min)")
    parser.add_argument("--baselines", action="store_true", help="part 1's baseline runs and cards")
    parser.add_argument("--runs-dir", default="runs", help="where the baseline runs go")
    parser.add_argument(
        "--analyse", action="store_true", help="part 1's post-hoc analysis (one replay, seconds)"
    )
    parser.add_argument(
        "--sigmoid", action="store_true", help="part 2's drives and exams (L1.2, about 4 min)"
    )
    parser.add_argument(
        "--inputs", action="store_true", help="part 3's steering-input sweeps (L1.3, about 10 min)"
    )
    parser.add_argument(
        "--inputs-ceiling",
        action="store_true",
        help="part 3, post hoc: sweep on above 0.23 where the first sweep's top censored a limit",
    )
    parser.add_argument(
        "--noise", action="store_true", help="part 4's noisy drives (L1.4, about 15 min)"
    )
    parser.add_argument(
        "--noise-analyse", action="store_true", help="part 4's post-hoc analysis (seconds)"
    )
    parser.add_argument(
        "--physics", action="store_true", help="part 5's changed-car drives (L1.5, about 25 min)"
    )
    parser.add_argument(
        "--physics-extend",
        action="store_true",
        help="part 5, post hoc: sweep on above 0.40 where only time-outs were left, and a stall",
    )
    parser.add_argument(
        "--speeds", action="store_true", help="part 6's starting-speed drives (L1.6, about 3 min)"
    )
    parser.add_argument(
        "--radius", action="store_true", help="part 7's driven radius per crash (L1.7, about 2 min)"
    )
    parser.add_argument("--figures", action="store_true", help="draw the figures (matplotlib)")
    args = parser.parse_args()

    results = read_results()
    part = results["parts"].setdefault(PART, {})
    if args.drive:
        part["drive"] = drive_part1()
        part.pop("baselines", None)  # cards belong to a choice: make them again after new drives
        write_results(results)
    if args.baselines:
        if "drive" not in part:
            raise SystemExit("run --drive first: the baselines need the chosen driver")
        part["baselines"] = baselines_part1(part["drive"], args.runs_dir)
        write_results(results)
    if args.analyse:
        if "drive" not in part:
            raise SystemExit("run --drive first: the analysis reads its grid")
        part["analysis"] = analyse_part1(part["drive"])
        write_results(results)
    if args.sigmoid:
        results["parts"][PART2] = drive_part2()
        write_results(results)
    if args.inputs:
        results["parts"][PART3] = drive_part3()
        write_results(results)
    if args.inputs_ceiling:
        if PART3 not in results["parts"]:
            raise SystemExit("run --inputs first: the extension reads its sweep")
        results["parts"][PART3]["ceiling"] = extend_part3(results["parts"][PART3])
        write_results(results)
    if args.noise:
        results["parts"][PART4] = drive_part4()
        write_results(results)
    if args.noise_analyse:
        if PART4 not in results["parts"]:
            raise SystemExit("run --noise first")
        results["parts"][PART4]["analysis"] = analyse_part4()
        write_results(results)
    if args.physics:
        results["parts"][PART5] = drive_part5()
        write_results(results)
    if args.physics_extend:
        if PART5 not in results["parts"]:
            raise SystemExit("run --physics first")
        results["parts"][PART5]["extension"] = extend_part5(results["parts"][PART5])
        write_results(results)
    if args.speeds:
        results["parts"][PART6] = drive_part6()
        write_results(results)
    if args.radius:
        results["parts"][PART7] = drive_part7()
        write_results(results)
    if args.figures:
        if part.get("drive") and part.get("baselines"):
            make_figures(part)
        if PART2 in results["parts"]:
            import matplotlib

            matplotlib.use("Agg")
            figure_part2(results["parts"][PART2])
        if PART3 in results["parts"]:
            import matplotlib

            matplotlib.use("Agg")
            figure_part3(results["parts"][PART3])
        if PART4 in results["parts"]:
            import matplotlib

            matplotlib.use("Agg")
            figure_part4(results["parts"][PART4])
        if PART5 in results["parts"]:
            import matplotlib

            matplotlib.use("Agg")
            figure_part5(results["parts"][PART5])
        if PART6 in results["parts"]:
            import matplotlib

            matplotlib.use("Agg")
            figure_part6(results["parts"][PART6])
        if PART7 in results["parts"]:
            import matplotlib

            matplotlib.use("Agg")
            figure_part7(results["parts"][PART7])
    print_part1(part)
    print_part2(results["parts"].get(PART2, {}))
    print_part3(results["parts"].get(PART3, {}))
    print_part4(results["parts"].get(PART4, {}))
    print_part5(results["parts"].get(PART5, {}))
    print_part6(results["parts"].get(PART6, {}))
    print_part7(results["parts"].get(PART7, {}))


if __name__ == "__main__":
    main()
