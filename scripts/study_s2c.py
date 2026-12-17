"""Study S2c: random brains, continued (limitations L2.3, L2.4 and L2.5).

Run from the repository root:

    uv run python scripts/study_s2c.py --grid                         # part 1 (L2.3)
    uv run python scripts/study_s2c.py --wiring                       # part 2 (L2.4)
    uv run python scripts/study_s2c.py --breakdown                    # part 3 (L2.5)
    uv run --with matplotlib python scripts/study_s2c.py --figures    # redraw from the results

Study S2a drove 2,000 untrained [7, 16, 16, 2] networks ("random brains") on ``train_loop_01``,
all with tanh and Xavier starting weights. S2c continues it in parts, one per limitation, each
with its predictions written into ``docs/studies/S2c.md`` before its runs:

* part 1 (``--grid``, L2.3): the same 100 seeds x 20 brains for every hidden activation (tanh,
  ReLU, sigmoid) and starting-weight scheme (Xavier, He, uniform 0.5), with tanh outputs. Seed s,
  car c gets the c-th network of the seed's "init" stream and the seed's random start, exactly as
  in S2a, so tanh with Xavier must give S2a's numbers again (checked before anything else).
* part 2 (``--wiring``, L2.4): for S2a's own 2,000 tanh/Xavier brains, the signs of steer's
  sensitivity to the four side rays at every step of every moving brain's drive, not only at its
  last decision.

Everything is deterministic and independent of ``--workers``. The numbers go to
``docs/studies/S2c_results.json`` (one key per part, a part never changes another's); figures to
``docs/studies/figures/`` with ``--figures`` (matplotlib only for that).
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from study_s2a import (
    BASE_SHAPE,
    LEFT_RAYS,
    N_CARS,
    RANDOM_START_HEADING,
    RANDOM_START_LATERAL,
    RIGHT_RAYS,
    SEEDS,
    SPIN,
    TRACK,
    describe_car,
    load_track,
    quartiles,
    summarise,
)

from neurodrive.core.nn.backward import backward
from neurodrive.core.nn.forward import forward
from neurodrive.core.nn.init import init_population
from neurodrive.core.nn.network import Network
from neurodrive.core.nn.population import Population
from neurodrive.core.nn.spec import NetworkSpec
from neurodrive.core.rng import child_rng, make_rng
from neurodrive.env.episode import EpisodeRecording, run_episode
from neurodrive.env.policies import PopulationPolicy
from neurodrive.env.sensors import OBSERVATION_NAMES, RAY_RANGE
from neurodrive.env.track import Track
from neurodrive.env.world import World, WorldConfig
from neurodrive.explain.sensitivity import sensitivity

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "docs" / "studies" / "S2c_results.json"
S2A_RESULTS = ROOT / "docs" / "studies" / "S2a_results.json"
FIGURES_DIR = ROOT / "docs" / "studies" / "figures"

SIDE_RAYS = LEFT_RAYS + RIGHT_RAYS  # +60, +30, -30, -60 degrees
HIDDEN = ("tanh", "relu", "sigmoid")
INITS = ("xavier", "he", "uniform")
UNIFORM_SCALE = 0.5  # init.DEFAULT_SCALE, written out so the study does not move if it changes
COIN_FLIP_MEAN = 2.0  # four fair coin flips: 2 signs right on average


# ── building and running a scenario ────────────────────────────────────────────────────────


def config_name(hidden: str, scheme: str) -> str:
    return f"{hidden} / {scheme}"


def brains(seed: int, hidden: str = "tanh", scheme: str = "xavier") -> Population:
    """Seed ``seed``'s 20 brains: the app's shape with ``hidden`` between the layers, tanh
    outputs, starting weights by ``scheme``, drawn from the seed's "init" stream as in S2a."""
    spec = NetworkSpec(BASE_SHAPE, hidden_activation=hidden, output_activation="tanh")
    return init_population(spec, N_CARS, child_rng(make_rng(seed), "init"), scheme, UNIFORM_SCALE)


def drive(
    track: Track, seed: int, hidden: str = "tanh", scheme: str = "xavier"
) -> tuple[EpisodeRecording, Population, float]:
    """S2a's scenario (``study_s2a.scenario``) with these brains: the seed's random starts."""
    population = brains(seed, hidden, scheme)
    world = World(track, WorldConfig.for_track(track))
    world.reset(
        n=N_CARS,
        rng=make_rng(seed),
        random_s0=True,
        lateral_jitter=RANDOM_START_LATERAL,
        heading_jitter=RANDOM_START_HEADING,
    )
    return run_episode(world, PopulationPolicy(population), seed=seed), population, world.dt


# ── part 1: what each kind of random brain does (L2.3) ─────────────────────────────────────


def side_sensitivity(population: Population, i: int, observation: np.ndarray) -> float:
    """The mean size |s_k| of steer's sensitivity to the four side rays at ``observation``: how
    strongly the brain's steering reacts to the walls at that moment."""
    s = sensitivity(population.network(i), observation)[0]
    return float(np.mean(np.abs(s[list(SIDE_RAYS)])))


def describe(rec: EpisodeRecording, population: Population, dt: float, seed: int, i: int) -> dict:
    """S2a's description of one car, plus part 1's three extra numbers."""
    car = describe_car(rec, population, dt, seed, i)
    car["first_abs_throttle"] = round(float(abs(rec.action[0, i, 1])), 4)
    car["start_side_sensitivity"] = round(side_sensitivity(population, i, rec.observation[0, i]), 4)
    if car["moved"]:
        car["steer_std"] = round(float(np.std(rec.action[: car["steps"], i, 0])), 4)
    return car


_TRACKS: dict[str, Track] = {}


def census_seed(job: tuple[str, str, str, int]) -> list[dict]:
    """One seed's 20 cars for one configuration (a worker's job)."""
    track_name, hidden, scheme, seed = job
    if track_name not in _TRACKS:
        _TRACKS[track_name] = load_track(track_name)
    rec, population, dt = drive(_TRACKS[track_name], seed, hidden, scheme)
    return [describe(rec, population, dt, seed, i) for i in range(N_CARS)]


def summarise_part1(cars: list[dict]) -> dict:
    """S2a's summary of a configuration, plus the numbers part 1's hypotheses read."""
    s = summarise(cars)
    crashed = [c for c in cars if c["status"] == "crashed"]
    long = [c for c in cars if c["status"] in ("timeout", "finished")]
    movers = [c for c in cars if c["moved"]]
    s["start_side_sensitivity_quartiles"] = quartiles([c["start_side_sensitivity"] for c in cars])
    # S2a's quartiles keep 2 decimals; the hypotheses read these medians to 4 (ReLU/Xavier and
    # ReLU/uniform tie at 0.10 in 2 decimals, and a tie must not be judged by dictionary order).
    s["first_abs_steer_median"] = round(float(np.median([c["first_abs_steer"] for c in cars])), 4)
    s["start_side_sensitivity_median"] = round(
        float(np.median([c["start_side_sensitivity"] for c in cars])), 4
    )
    s["first_abs_throttle_quartiles"] = quartiles([c["first_abs_throttle"] for c in cars])
    s["mover_steer_std_quartiles"] = quartiles([c["steer_std"] for c in movers])
    s["crash_mean_right_signs"] = (
        None if not crashed else round(float(np.mean([c["right_signs"] for c in crashed])), 3)
    )
    s["long_drivers"] = len(long)
    s["long_drivers_three_or_more_right"] = sum(c["right_signs"] >= 3 for c in long)
    return s


EXTRA_FIELDS = ("first_abs_throttle", "start_side_sensitivity", "steer_std")


def s2a_summary(cars: list[dict]) -> dict:
    """S2a's own summary of these cars (part 1's extra fields left out), as JSON values, to
    compare with ``S2a_results.json``."""
    plain = [{k: v for k, v in c.items() if k not in EXTRA_FIELDS} for c in cars]
    return as_json(summarise(plain))


def as_json(value):
    return json.loads(json.dumps(value, default=lambda v: v.item()))


def run_part1(workers: int) -> dict:
    jobs = [(TRACK, h, sch, seed) for h in HIDDEN for sch in INITS for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        per_seed = list(pool.map(census_seed, jobs, chunksize=2))
    configs, k, reproduced = {}, 0, False
    s2a = json.loads(S2A_RESULTS.read_text(encoding="utf-8"))["summary"]
    for h in HIDDEN:
        for sch in INITS:
            cars = [car for seed_cars in per_seed[k : k + len(SEEDS)] for car in seed_cars]
            k += len(SEEDS)
            configs[config_name(h, sch)] = as_json(summarise_part1(cars))
            print(line(config_name(h, sch), configs[config_name(h, sch)]), flush=True)
            if (h, sch) == ("tanh", "xavier"):
                reproduced = s2a_summary(cars) == s2a
    print("tanh / xavier reproduces S2a's summary exactly:", reproduced)
    return {
        "track": TRACK,
        "shape": list(BASE_SHAPE),
        "output_activation": "tanh",
        "uniform_scale": UNIFORM_SCALE,
        "seeds": [SEEDS[0], SEEDS[-1]],
        "cars_per_seed": N_CARS,
        "reproduces_s2a": reproduced,
        "configs": configs,
        "hypotheses": judge_part1(configs, reproduced),
        "sigmoid_case": as_json(sigmoid_case(load_track(TRACK))),
    }


def sigmoid_case(track: Track) -> dict:
    """Failure analysis of part 1, by a rule fixed before looking: the first sigmoid/Xavier brain,
    in seed and car order, that crashes. Its steer over the drive, the side-ray sensitivity, and
    what its second hidden layer passes on (the mean and spread of each neuron over the drive)."""
    for seed in SEEDS:
        rec, population, dt = drive(track, seed, "sigmoid", "xavier")
        for i in range(N_CARS):
            car = describe_car(rec, population, dt, seed, i)
            if car["status"] != "crashed":
                continue
            n, network = car["steps"], population.network(i)
            obs, steer = rec.observation[:n, i], rec.action[:n, i, 0]
            hidden2 = forward(network, obs).activations[2]  # (n, 16), sigmoid outputs
            side = [side_sensitivity(population, i, o) for o in obs]
            return {
                **car,
                "steer_first_last_min_max": [
                    round(float(v), 4) for v in (steer[0], steer[-1], steer.min(), steer.max())
                ],
                "side_sensitivity_max_over_drive": round(float(np.max(side)), 4),
                "hidden2_mean_quartiles": quartiles(hidden2.mean(axis=0)),
                "hidden2_spread_max": round(float(hidden2.std(axis=0).max()), 4),
                "rays_m_first_last": [
                    np.round(obs[0, list(SIDE_RAYS)] * RAY_RANGE, 2).tolist(),
                    np.round(obs[-1, list(SIDE_RAYS)] * RAY_RANGE, 2).tolist(),
                ],
            }
    raise RuntimeError("no sigmoid/xavier brain crashed")


def line(name: str, s: dict) -> str:
    st = s["status"]
    return (
        f"{name:18s} stalled {st.get('stalled', 0):5d} crashed {st.get('crashed', 0):5d} "
        f"timeout {st.get('timeout', 0):3d} finished {st.get('finished', 0):2d} | "
        f"|steer0| {s['first_abs_steer_median']:.4f} "
        f"side sens {s['start_side_sensitivity_median']:.4f} "
        f"crash t {(s['crash_seconds_quartiles'] or [None])[0]} s"
    )


def judge_part1(configs: dict, reproduced: bool) -> dict:
    """Each prediction of part 1 (S2c.md), judged on the numbers. True = supported."""
    c = configs
    base = c[config_name("tanh", "xavier")]

    def share(s: dict, key: str) -> float:
        return s["status"].get(key, 0) / s["brains"]

    def steer0(h: str, sch: str) -> float:
        return c[config_name(h, sch)]["first_abs_steer_median"]

    h2 = all(
        0.45 <= s["first_throttle_positive"] / s["brains"] <= 0.55
        and 0.40 <= s["stall_kinds"].get("never_moved", 0) / s["brains"] <= 0.55
        for s in c.values()
    )
    all_steer0 = {name: s["first_abs_steer_median"] for name, s in c.items()}
    h3 = (
        steer0("tanh", "he") > max(steer0("tanh", "xavier"), steer0("tanh", "uniform"))
        and steer0("relu", "he") > max(steer0("relu", "xavier"), steer0("relu", "uniform"))
        and min(all_steer0, key=all_steer0.get) == config_name("relu", "xavier")
    )
    h4 = all(
        share(c[config_name(h, "he")], "crashed") > share(base, "crashed")
        and c[config_name(h, "he")]["crash_seconds_quartiles"][0]
        < base["crash_seconds_quartiles"][0]
        for h in ("tanh", "relu")
    )
    h5 = all(
        c[config_name("sigmoid", sch)]["start_side_sensitivity_median"]
        < 0.25 * c[config_name("tanh", sch)]["start_side_sensitivity_median"]
        and c[config_name("sigmoid", sch)]["status"].get("finished", 0) == 0
        for sch in INITS
    )
    h6 = all(s["spin_deg_max"] <= np.degrees(SPIN) for s in c.values())
    h7 = all(
        (s["long_drivers"] < 5 or s["long_drivers_three_or_more_right"] >= 0.8 * s["long_drivers"])
        and (s["crash_mean_right_signs"] is None or abs(s["crash_mean_right_signs"] - 2) <= 0.3)
        for s in c.values()
    )
    return {
        "H1_reproduces_s2a": reproduced,
        "H2_start_is_a_coin_flip_everywhere": h2,
        "H3_he_steers_hardest_relu_xavier_softest": h3,
        "H4_he_crashes_more_and_sooner": h4,
        "H5_sigmoid_hidden_layers_are_nearly_blind": h5,
        "H6_still_no_circling": h6,
        "H7_wiring_decides_survival_everywhere": h7,
    }


# ── part 2: the wiring over the whole drive (L2.4) ─────────────────────────────────────────


def steer_sensitivities(network: Network, observations: np.ndarray) -> np.ndarray:
    """Steer's exact sensitivity to every input at each of ``observations`` (shape (n, 7)), in
    one batched forward and backward pass: row t is ``sensitivity(network, observations[t])[0]``.
    """
    trace = forward(network, observations)
    grad = np.zeros_like(trace.output)
    grad[:, 0] = 1.0  # G = e_steer on every row
    return backward(network, trace, grad).inputs


def right_signs(s: np.ndarray) -> np.ndarray:
    """For sensitivities ``s`` (n, 7): whether each side ray is wired to avoid walls, (n, 4) in
    the order +60, +30, -30, -60 degrees (s < 0 for a left ray, s > 0 for a right ray)."""
    return np.concatenate([s[:, list(LEFT_RAYS)] < 0, s[:, list(RIGHT_RAYS)] > 0], axis=1)


def drive_wiring(network: Network, observations: np.ndarray) -> dict:
    """One brain's wiring over its drive: each ray's share of steps wired right, the whole-drive
    count (rays right at more than half the steps), the sign changes, and each ray's median |s|."""
    s = steer_sensitivities(network, observations)
    right = right_signs(s)
    share = right.mean(axis=0)
    flips = np.count_nonzero(right[1:] != right[:-1], axis=0)
    size = np.median(np.abs(s[:, list(SIDE_RAYS)]), axis=0)
    return {
        "share_right": [round(float(v), 4) for v in share],
        "whole_drive_right": int(np.sum(share > 0.5)),
        "flips": [int(v) for v in flips],
        "median_abs_s": [round(float(v), 5) for v in size],
        "steady": bool(flips.sum() == 0),
    }


LAST_SECOND = 30  # steps


def flip_details(network: Network, observations: np.ndarray) -> dict:
    """Where a brain's sign changes fall (post hoc): changes in the last second of the drive, and
    whether the last decision's signs differ from the drive's majority because of them."""
    right = right_signs(steer_sensitivities(network, observations))
    changes = right[1:] != right[:-1]  # (n - 1, 4): a change between step t and t + 1
    late = changes[-(LAST_SECOND - 1) :] if len(changes) else changes
    return {
        "flips_last_second": int(np.count_nonzero(late)),
        "last_differs_from_majority_rays": int(np.sum(right[-1] != (right.mean(axis=0) > 0.5))),
    }


def wiring_seed(seed: int) -> list[dict]:
    """Every moving base brain of one seed: S2a's description plus its whole-drive wiring."""
    if TRACK not in _TRACKS:
        _TRACKS[TRACK] = load_track(TRACK)
    rec, population, dt = drive(_TRACKS[TRACK], seed)
    cars = []
    for i in range(N_CARS):
        car = describe_car(rec, population, dt, seed, i)
        if not car["moved"]:
            continue
        obs = rec.observation[: car["steps"], i]
        car.update(drive_wiring(population.network(i), obs))
        car.update(flip_details(population.network(i), obs))
        cars.append(car)
    return cars


def run_part2(workers: int) -> dict:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cars = [c for seed_cars in pool.map(wiring_seed, SEEDS) for c in seed_cars]
    crashed = [c for c in cars if c["status"] == "crashed"]
    long = [c for c in cars if c["status"] in ("timeout", "finished")]
    ended = crashed + long  # the cars S2a read at their last decision
    flipping, steady_rays = [], []
    for c in cars:
        for k in range(4):
            (flipping if c["flips"][k] else steady_rays).append(c["median_abs_s"][k])
    shares = [v for c in cars for v in c["share_right"]]
    part = {
        "track": TRACK,
        "movers": len(cars),
        "steps": sum(c["steps"] for c in cars),
        "steady": sum(c["steady"] for c in cars),
        "rays_flipping": len(flipping),
        "ray_flips_per_car_histogram": [
            sum(sum(c["flips"][k] > 0 for k in range(4)) == j for c in cars) for j in range(5)
        ],
        "flips_quartiles_of_flipping_rays": quartiles(
            [c["flips"][k] for c in cars for k in range(4) if c["flips"][k]]
        ),
        "median_abs_s_flipping_rays": round(float(np.median(flipping)), 5) if flipping else None,
        "median_abs_s_steady_rays": round(float(np.median(steady_rays)), 5),
        "share_right_histogram": np.histogram(shares, bins=10, range=(0, 1))[0].tolist(),
        "share_right_strictly_between": sum(0 < v < 1 for v in shares),
        "ended": len(ended),
        "last_equals_whole_drive": sum(c["right_signs"] == c["whole_drive_right"] for c in ended),
        "crash_histogram_last_decision": [
            sum(c["right_signs"] == k for c in crashed) for k in range(5)
        ],
        "crash_histogram_whole_drive": [
            sum(c["whole_drive_right"] == k for c in crashed) for k in range(5)
        ],
        "coin_flip_histogram": [round(len(crashed) * m / 16, 1) for m in (1, 4, 6, 4, 1)],
        "crash_mean_whole_drive": round(
            float(np.mean([c["whole_drive_right"] for c in crashed])), 3
        ),
        "long_drivers": [
            {
                k: c[k]
                for k in (
                    "seed",
                    "car",
                    "status",
                    "steps",
                    "right_signs",
                    "whole_drive_right",
                    "share_right",
                    "flips",
                )
            }
            for c in long
        ],
        "long_whole_drive_three_or_more": sum(c["whole_drive_right"] >= 3 for c in long),
        "steady_by_status": {
            st: [
                sum(c["steady"] for c in cars if c["status"] == st),
                sum(c["status"] == st for c in cars),
            ]
            for st in ("stalled", "crashed", "timeout", "finished")
        },
    }
    part["hypotheses"] = judge_part2(part)
    # Post hoc (after the run): where the 63-odd mismatches of H9 come from, and the case.
    mismatched = [c for c in ended if c["right_signs"] != c["whole_drive_right"]]
    part["post_hoc"] = {
        "mismatched": len(mismatched),
        "mismatched_by_status": {
            st: sum(c["status"] == st for c in mismatched) for st in ("crashed", "timeout")
        },
        "mismatched_with_a_flip_in_last_second": sum(
            c["flips_last_second"] > 0 for c in mismatched
        ),
        "crashers_with_a_flip_in_last_second": sum(c["flips_last_second"] > 0 for c in crashed),
        "crashers_with_any_flip": sum(not c["steady"] for c in crashed),
        "crashers_last_second_share_of_steps": round(
            sum(min(LAST_SECOND, c["steps"]) for c in crashed) / sum(c["steps"] for c in crashed), 4
        ),
        "crashers_last_second_share_of_flips": round(
            sum(c["flips_last_second"] for c in crashed)
            / max(1, sum(sum(c["flips"]) for c in crashed)),
            4,
        ),
        "case": most_flipping_case(ended),
    }
    return part


def most_flipping_case(ended: list[dict]) -> dict:
    """The crasher or long driver with the most sign changes (ties: lowest seed, then car), with
    the ray that changes most: its |s| over the drive and the ray reading at each change."""
    c = max(ended, key=lambda c: (sum(c["flips"]), -c["seed"], -c["car"]))
    rec, population, _ = drive(load_track(TRACK), c["seed"])
    i = c["car"] - 1
    obs = rec.observation[: c["steps"], i]
    s = steer_sensitivities(population.network(i), obs)
    k = int(np.argmax(c["flips"]))
    ray = SIDE_RAYS[k]
    right = right_signs(s)[:, k]
    at = np.flatnonzero(right[1:] != right[:-1]) + 1
    return {
        **{key: c[key] for key in ("seed", "car", "status", "steps", "flips", "share_right")},
        "ray": ["+60", "+30", "-30", "-60"][k],
        "s_min_median_max": [round(float(v), 4) for v in np.percentile(s[:, ray], [0, 50, 100])],
        "change_steps": at.tolist()[:20],
        "ray_m_at_changes": np.round(obs[at, ray] * RAY_RANGE, 2).tolist()[:20],
        "ray_m_median_over_drive": round(float(np.median(obs[:, ray]) * RAY_RANGE), 2),
    }


def judge_part2(p: dict) -> dict:
    """Each prediction of part 2 (S2c.md), judged on the numbers. True = supported."""
    flipping, steady = p["median_abs_s_flipping_rays"], p["median_abs_s_steady_rays"]
    return {
        "H8_signs_are_steady": p["steady"] >= 0.7 * p["movers"],
        "H9_the_last_decision_is_typical": p["last_equals_whole_drive"] >= 0.9 * p["ended"],
        "H10_s2a_h4_holds_over_the_drive": abs(p["crash_mean_whole_drive"] - 2) <= 0.2
        and p["long_whole_drive_three_or_more"] >= 12,
        "H11_flipping_rays_are_weak": flipping is not None and flipping < 0.25 * steady,
    }


# ── part 3: the straight-line breakdown on every drive (L2.5) ──────────────────────────────

WINDOWS = (1, 10, 30)  # steps between a and b: 1/30 s, 1/3 s, 1 s
TOLERANCE = 0.06  # S2a: "within 0.06 of the actual change"
JUMP = 10.0 / RAY_RANGE  # a ray reading that changes by more than 10 m in one step
OUTPUTS = ("steer", "throttle")


def jacobians(network: Network, observations: np.ndarray) -> np.ndarray:
    """The full sensitivity table at each of ``observations``: shape (n, 2, 7), entry [t, m, k] =
    d output_m / d input_k at step t, by two batched backward passes."""
    trace = forward(network, observations)
    rows = []
    for m in range(trace.output.shape[1]):
        grad = np.zeros_like(trace.output)
        grad[:, m] = 1.0
        rows.append(backward(network, trace, grad).inputs)
    return np.stack(rows, axis=1)


def breakdown(
    jac: np.ndarray, observations: np.ndarray, actions: np.ndarray, gap: int
) -> dict[str, np.ndarray]:
    """For every pair of steps (a, b = a + gap): the real change of each output, the predicted
    change by the slope at b (sum_k s_k(b) (o_k(b) - o_k(a)), as S2a and the what-if panel), and
    by the mean of the slopes at a and b (the trapezoid rule); and whether a ray jumped."""
    d_obs = observations[gap:] - observations[:-gap]  # (w, 7)
    actual = actions[gap:] - actions[:-gap]  # (w, 2)
    end = np.einsum("wmk,wk->wm", jac[gap:], d_obs)
    trapezoid = np.einsum("wmk,wk->wm", 0.5 * (jac[gap:] + jac[:-gap]), d_obs)
    step_jump = np.abs(np.diff(observations[:, :5], axis=0)).max(axis=1) > JUMP  # (n - 1,)
    cum = np.concatenate([[0], np.cumsum(step_jump)])
    jumped = (cum[gap:] - cum[:-gap]) > 0  # a jump between a and b
    return {"actual": actual, "end": end, "trapezoid": trapezoid, "jumped": jumped}


def breakdown_seed(seed: int) -> dict:
    """Every window of every moving base brain of one seed, flattened (a worker's job), plus the
    worst 30-step steer window's location."""
    if TRACK not in _TRACKS:
        _TRACKS[TRACK] = load_track(TRACK)
    rec, population, dt = drive(_TRACKS[TRACK], seed)
    out: dict = {gap: {k: [] for k in ("actual", "end", "trapezoid", "jumped")} for gap in WINDOWS}
    worst = (-1.0, None)
    for i in range(N_CARS):
        car = describe_car(rec, population, dt, seed, i)
        n = car["steps"]
        if not car["moved"] or n < 2:
            continue
        obs, act = rec.observation[:n, i], rec.action[:n, i]
        jac = jacobians(population.network(i), obs)
        for gap in WINDOWS:
            if n <= gap:
                continue
            b = breakdown(jac, obs, act, gap)
            for k, v in b.items():
                out[gap][k].append(v)
            if gap == WINDOWS[-1]:
                err = np.abs(b["end"][:, 0] - b["actual"][:, 0])
                j = int(np.argmax(err))
                if err[j] > worst[0]:
                    worst = (float(err[j]), (seed, i + 1, j, j + gap))
    flat = {
        gap: {k: np.concatenate(v) if v else np.zeros(0) for k, v in d.items()}
        for gap, d in out.items()
    }
    return {"windows": flat, "worst": worst}


def accuracy(err: np.ndarray, actual: np.ndarray) -> dict:
    """How close a breakdown came: |error| quartiles, 95th percentile and max, the share within
    the tolerance, and, where the output really moved (|actual| >= 0.05), the share within a
    quarter of the actual change."""
    a = np.abs(err)
    moved = np.abs(actual) >= 0.05
    return {
        "median": round(float(np.median(a)), 5),
        "p75": round(float(np.percentile(a, 75)), 5),
        "p95": round(float(np.percentile(a, 95)), 5),
        "max": round(float(a.max()), 4),
        "within_tolerance": round(float(np.mean(a <= TOLERANCE)), 5),
        "moved_windows": int(moved.sum()),
        "moved_within_quarter": round(float(np.mean(a[moved] <= 0.25 * np.abs(actual[moved]))), 4),
    }


def run_part3(workers: int) -> dict:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        per_seed = list(pool.map(breakdown_seed, SEEDS))
    part: dict = {"track": TRACK, "tolerance": TOLERANCE, "jump_m": 10.0, "windows": {}}
    for gap in WINDOWS:
        d = {
            k: np.concatenate([p["windows"][gap][k] for p in per_seed])
            for k in per_seed[0]["windows"][gap]
        }
        entry: dict = {"steps": gap, "seconds": round(gap / 30, 3), "count": len(d["jumped"])}
        for m, name in enumerate(OUTPUTS):
            actual = d["actual"][:, m]
            end_err = d["end"][:, m] - actual
            trap_err = d["trapezoid"][:, m] - actual
            big = np.abs(end_err) > TOLERANCE
            entry[name] = {
                "actual_abs_median": round(float(np.median(np.abs(actual))), 5),
                "end_slope": accuracy(end_err, actual),
                "trapezoid": accuracy(trap_err, actual),
                "misses": int(big.sum()),
                "misses_with_ray_jump": int((big & d["jumped"]).sum()),
            }
        entry["windows_with_ray_jump"] = int(d["jumped"].sum())
        part["windows"][str(gap)] = entry
    worst = max((p["worst"] for p in per_seed), key=lambda w: w[0])
    part["worst_case"] = worst_case(*worst[1])
    part["hypotheses"] = judge_part3(part)
    return part


def worst_case(seed: int, car: int, a: int, b: int) -> dict:
    """Failure analysis (rule fixed before the run): the 30-step window whose steer the end-slope
    breakdown missed by most. Each input's share, and the readings at both ends."""
    rec, population, _ = drive(load_track(TRACK), seed)
    i = car - 1
    network = population.network(i)
    o_a, o_b = rec.observation[a, i], rec.observation[b, i]
    s_a, s_b = sensitivity(network, o_a), sensitivity(network, o_b)
    shares = s_b[0] * (o_b - o_a)
    steps = rec.observation[a : b + 1, i, :5]
    return {
        "seed": seed,
        "car": car,
        "from_step": a,
        "to_step": b,
        "steer_actual_change": round(float(rec.action[b, i, 0] - rec.action[a, i, 0]), 4),
        "steer_predicted_end": round(float(shares.sum()), 4),
        "steer_predicted_trapezoid": round(float((0.5 * (s_a[0] + s_b[0]) * (o_b - o_a)).sum()), 4),
        "steer_at_a_b": [round(float(rec.action[t, i, 0]), 4) for t in (a, b)],
        "shares_end": dict(zip(OBSERVATION_NAMES, np.round(shares, 4).tolist(), strict=True)),
        "steer_sensitivity_a": np.round(s_a[0], 4).tolist(),
        "steer_sensitivity_b": np.round(s_b[0], 4).tolist(),
        "rays_m_a": np.round(o_a[:5] * RAY_RANGE, 2).tolist(),
        "rays_m_b": np.round(o_b[:5] * RAY_RANGE, 2).tolist(),
        "largest_one_step_ray_change_m": round(
            float(np.abs(np.diff(steps, axis=0)).max() * RAY_RANGE), 2
        ),
    }


def judge_part3(p: dict) -> dict:
    """Each prediction of part 3 (S2c.md), judged on the numbers. True = supported."""
    w = p["windows"]
    one, sec = w[str(WINDOWS[0])], w[str(WINDOWS[-1])]
    h14 = all(
        sec[o]["misses_with_ray_jump"] >= 0.8 * sec[o]["misses"]
        and sec["windows_with_ray_jump"] < 0.5 * sec["count"]
        for o in OUTPUTS
    )
    return {
        "H12_one_step_is_within_tolerance": all(
            one[o]["end_slope"]["within_tolerance"] >= 0.99 for o in OUTPUTS
        ),
        "H13_one_second_is_within_tolerance": all(
            sec[o]["end_slope"]["within_tolerance"] >= 0.90 for o in OUTPUTS
        )
        and all(
            w[str(a)][o]["end_slope"]["median"] < w[str(b)][o]["end_slope"]["median"]
            for o in OUTPUTS
            for a, b in zip(WINDOWS, WINDOWS[1:], strict=False)
        ),
        "H14_big_misses_come_with_ray_jumps": h14,
        "H15_trapezoid_halves_the_error": all(
            sec[o]["trapezoid"]["median"] <= 0.5 * sec[o]["end_slope"]["median"] for o in OUTPUTS
        ),
    }


# ── figures ────────────────────────────────────────────────────────────────────────────────


def figure_part1(part: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(part["configs"])
    configs = [part["configs"][n] for n in names]
    kinds = (
        ("stalled", "#9e9e9e"),
        ("crashed", "#d9534f"),
        ("timeout", "#f0ad4e"),
        ("finished", "#2e7d32"),
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    x = np.arange(len(names))
    bottom = np.zeros(len(names))
    for kind, colour in kinds:
        share = np.array([s["status"].get(kind, 0) / s["brains"] for s in configs])
        ax1.bar(x, share, bottom=bottom, color=colour, label=kind, width=0.7)
        bottom += share
    ax1.set_xticks(x, names, rotation=35, ha="right")
    ax1.set_ylabel("share of 2,000 brains")
    ax1.set_title("What random brains do, by hidden activation / starting weights")
    ax1.legend(loc="lower right", fontsize=8)
    steer = [s["first_abs_steer_median"] for s in configs]
    sens = [s["start_side_sensitivity_median"] for s in configs]
    ax2.bar(x - 0.18, steer, width=0.36, color="#1f77b4", label="median |steer| at step 0")
    ax2.bar(x + 0.18, sens, width=0.36, color="#7f7f7f", label="median side-ray sensitivity")
    ax2.set_xticks(x, names, rotation=35, ha="right")
    ax2.set_title("How hard they steer, and how much the walls move it")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "s2c_part1_grid.png", dpi=130)
    plt.close(fig)


def figure_part2(part: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(5)
    ax1.bar(
        x - 0.27,
        part["crash_histogram_last_decision"],
        0.27,
        color="#1f77b4",
        label="at the last decision (S2a)",
    )
    ax1.bar(
        x, part["crash_histogram_whole_drive"], 0.27, color="#d9534f", label="over the whole drive"
    )
    ax1.bar(
        x + 0.27, part["coin_flip_histogram"], 0.27, color="#bdbdbd", label="four fair coin flips"
    )
    ax1.set_xticks(x)
    ax1.set_xlabel("side-ray signs wired to avoid walls (of 4)")
    ax1.set_ylabel(f"crashed brains (of {sum(part['crash_histogram_whole_drive'])})")
    ax1.set_title("Crashers' wiring, read once or over the drive")
    ax1.legend(fontsize=8)
    edges = np.linspace(0, 1, 11)
    ax2.bar(edges[:-1] + 0.05, part["share_right_histogram"], 0.09, color="#7f7f7f")
    ax2.set_yscale("log")
    ax2.set_xlabel("share of a drive's steps at which a ray is wired right")
    ax2.set_ylabel("rays of moving brains (log scale)")
    ax2.set_title("A ray's sign rarely changes during a drive")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "s2c_part2_wiring.png", dpi=130)
    plt.close(fig)


def figure_part3(part: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    gaps = [part["windows"][str(g)] for g in WINDOWS]
    x = np.arange(len(WINDOWS))
    for ax, name in zip(axes, OUTPUTS, strict=True):
        for key, colour, dx, label in (
            ("end_slope", "#1f77b4", -0.2, "slope at the end (S2a, what-if panel)"),
            ("trapezoid", "#2e7d32", 0.2, "mean of the slopes at both ends"),
        ):
            med = [g[name][key]["median"] for g in gaps]
            p95 = [g[name][key]["p95"] for g in gaps]
            ax.bar(x + dx, p95, 0.36, color=colour, alpha=0.35)
            ax.bar(x + dx, med, 0.36, color=colour, label=f"{label}: median (dark), 95th pct")
        ax.axhline(TOLERANCE, color="#d9534f", lw=1, ls="--", label="S2a's tolerance 0.06")
        ax.set_yscale("log")
        ax.set_xticks(x, [f"{g['steps']} step{'s' if g['steps'] > 1 else ''}" for g in gaps])
        ax.set_title(f"{name}: |predicted − actual change|")
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "s2c_part3_breakdown.png", dpi=130)
    plt.close(fig)


# ── main ───────────────────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--grid", action="store_true", help="part 1 (L2.3): the 3 x 3 grid")
    parser.add_argument("--wiring", action="store_true", help="part 2 (L2.4): whole-drive wiring")
    parser.add_argument(
        "--breakdown", action="store_true", help="part 3 (L2.5): the straight-line breakdown"
    )
    parser.add_argument("--figures", action="store_true", help="draw the figures")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()

    results = {}
    if RESULTS_FILE.exists():
        results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    if args.grid:
        results["part1_activations_inits"] = run_part1(args.workers)
    if args.wiring:
        results["part2_whole_drive_wiring"] = as_json(run_part2(args.workers))
    if args.breakdown:
        results["part3_straight_line_breakdown"] = as_json(run_part3(args.workers))
    if args.grid or args.wiring or args.breakdown:
        text = json.dumps(results, indent=1) + "\n"
        RESULTS_FILE.write_text(text, encoding="utf-8", newline="\n")
    for key, part in results.items():
        if "hypotheses" in part:
            print(key, json.dumps(part["hypotheses"], indent=1))
    if args.figures and "part1_activations_inits" in results:
        figure_part1(results["part1_activations_inits"])
    if args.figures and "part2_whole_drive_wiring" in results:
        figure_part2(results["part2_whole_drive_wiring"])
    if args.figures and "part3_straight_line_breakdown" in results:
        figure_part3(results["part3_straight_line_breakdown"])
    if args.figures:
        print(f"figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
