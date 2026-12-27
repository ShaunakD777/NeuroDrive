"""The ``nd`` command-line tool.

Each subcommand is one thing you can ask NeuroDrive to do from a terminal. ``version``,
``serve``, ``train``, ``sweep``, ``resume``, ``exam``, ``validate``, ``baseline``, ``clean``,
``demo-record`` and ``db rebuild`` / ``db check`` exist so far; others are added by later
tasks.
"""

import sys
from pathlib import Path
from typing import Annotated, Any

import typer

from neurodrive import __version__

app = typer.Typer(
    name="nd",
    help="NeuroDrive: neural networks learning to drive.",
    no_args_is_help=True,
    add_completion=False,
)


@app.callback()
def main() -> None:
    """NeuroDrive: neural networks learning to drive."""
    # Having a callback keeps `nd` a group of subcommands even while it has only one.


@app.command()
def version() -> None:
    """Print the installed NeuroDrive version."""
    typer.echo(__version__)


@app.command()
def serve(
    host: str = typer.Option(
        "127.0.0.1", help="Address to listen on (127.0.0.1 = this machine only)."
    ),
    port: int = typer.Option(8000, help="Port to listen on."),
    runs_dir: str | None = typer.Option(
        None, help="Folder of run folders to show (default: runs/ in the repository)."
    ),
    datasets_dir: str | None = typer.Option(
        None,
        help="Folder of demonstration datasets to show (default: data/demos/ in the repository).",
    ),
    tracks_dir: str | None = typer.Option(
        None,
        help="Folder of track files to offer, e.g. tracks/generated (default: tracks/ in the"
        " repository). Training from the app and the exam always use the default tracks.",
    ),
) -> None:
    """Start the NeuroDrive server (REST and WebSocket) for the web viewer."""
    # Imported here so that `nd --help` stays fast and only this command touches the server.
    import uvicorn

    from neurodrive.server.app import create_app

    if tracks_dir is not None and not any(Path(tracks_dir).glob("*.json")):
        raise typer.BadParameter(
            f"no track files (*.json) in {tracks_dir}", param_hint="--tracks-dir"
        )
    app_ = create_app(
        tracks_dir=Path(tracks_dir) if tracks_dir else None,
        runs_dir=Path(runs_dir) if runs_dir else None,
        datasets_dir=Path(datasets_dir) if datasets_dir else None,
    )
    uvicorn.run(app_, host=host, port=port)


_STUDY_HELP = "Study id written into each run's meta.json, e.g. S4 (ADR-043)."
_EPOCHS_HELP = "Override training.epochs (toy and imitation configs)."
_UNITS_HELP = (
    "Override budget.units (random_search; ga, es and neat: generations; reinforce, "
    "actor_critic and ppo: policy updates) or dagger.rounds (dagger configs)."
)
_DATASETS_HELP = (
    "Folder of demonstration datasets for imitation, DAgger and PPO's kept frames (default: "
    "data/demos/); DAgger also saves the frames it collected there."
)


_PRETRAINED_HELP = (
    "Start a ga or ppo config from this run's network instead of the config's: a run id, or "
    "<method>-<tag> for the newest completed run (task 11.2)."
)


def _datasets_dir(datasets_dir: str | None) -> Path:
    from neurodrive.learn.supervised.demos import DEFAULT_DATASETS_DIR

    return Path(datasets_dir) if datasets_dir else DEFAULT_DATASETS_DIR


def _loss_line(result) -> str:
    """One line on an imitation run's last training and validation loss."""
    if result.end_loss is None:
        return "loss: none (diverged at once)"
    val = f", validation {result.end_val_loss:.6g}" if result.end_val_loss is not None else ""
    return f"loss after the last finite epoch: training {result.end_loss:.6g}{val}"


def _dagger_lines(result) -> list[str]:
    """What a DAgger run ends with: its losses, the teacher queries and the dataset saved."""
    lines = [_loss_line(result).replace("epoch", "round")]
    if result.end_onpolicy_loss is not None:
        lines.append(
            f"on-policy error of the last collection drive: {result.end_onpolicy_loss:.6g}"
        )
    lines.append(f"teacher queries: {result.teacher_queries}")
    if result.dagger_dataset is not None:
        lines.append(f"collected frames saved as dataset: {result.dagger_dataset}")
    return lines


def _check_study_option(study: str | None) -> None:
    """Refuse an invalid --study before anything is created."""
    if study is not None:
        from neurodrive.experiment.store import check_study

        check_study(study)


def _announce(store) -> None:
    """Print a run's folder as soon as it exists, not at the end: the server reads this line to
    learn the id of a run or sweep it launched (task 5.8, ADR-041)."""
    typer.echo(f"run folder: {store.path.as_posix()}")
    sys.stdout.flush()


@app.command()
def train(
    config: str = typer.Option(
        ..., "--config", help="YAML config file, e.g. configs/toy_xor.yaml."
    ),
    seed: int | None = typer.Option(None, help="Override the config's seed."),
    tag: str | None = typer.Option(None, help="Override the config's tag (run folder label)."),
    epochs: int | None = typer.Option(None, help=_EPOCHS_HELP),
    units: int | None = typer.Option(None, help=_UNITS_HELP),
    runs_dir: str = typer.Option("runs", help="Folder to create the run folder in."),
    study: str | None = typer.Option(None, help=_STUDY_HELP),
    datasets_dir: str | None = typer.Option(None, help=_DATASETS_HELP),
    pretrained: str | None = typer.Option(None, help=_PRETRAINED_HELP),
) -> None:
    """Train from a config file (toy, random_search, imitation, dagger, ga, es, neat, reinforce,
    actor_critic, ppo); write a run folder."""
    from neurodrive.experiment.config import (
        ConfigError,
        DaggerRunConfig,
        ESRunConfig,
        GARunConfig,
        ImitationRunConfig,
        NeatRunConfig,
        PPORunConfig,
        RLRunConfig,
        ToyRunConfig,
        load_config,
    )
    from neurodrive.experiment.runner import (
        pin_dataset,
        pin_pretrained,
        train_dagger_run,
        train_es_run,
        train_ga_run,
        train_imitation_run,
        train_neat_run,
        train_random_search_run,
        train_rl_run,
        train_toy_run,
    )

    demos = _datasets_dir(datasets_dir)
    try:
        _check_study_option(study)
        run_config = load_config(
            Path(config), seed=seed, tag=tag, epochs=epochs, units=units, pretrained=pretrained
        )
        if isinstance(run_config, ImitationRunConfig | DaggerRunConfig):
            run_config, _ = pin_dataset(run_config, demos)  # refuse a missing dataset up front
        begin = None
        if isinstance(run_config, GARunConfig | PPORunConfig):
            _, begin = pin_pretrained(run_config, runs_dir)  # refuse a missing network up front
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None
    if begin is not None:
        src = begin.source
        typer.echo(
            f"pretrained: checkpoint {src['unit']} of {src['run']}, which cost "
            f"{src['cost']['env_steps']:,} environment steps and "
            f"{src['cost']['demo_frames']:,} demonstration frames"
        )
    meta = {"study": study} if study is not None else None

    if isinstance(run_config, ImitationRunConfig):
        typer.echo(f"dataset: {run_config.data.dataset}")
        cloned = train_imitation_run(
            run_config, runs_dir, meta, on_start=_announce, datasets_dir=demos
        )
        typer.echo(f"status: {cloned.status} after {cloned.epochs_done} epochs")
        typer.echo(_loss_line(cloned))
        return
    if isinstance(run_config, DaggerRunConfig):
        typer.echo(f"dataset: {run_config.data.dataset}")
        aggregated = train_dagger_run(
            run_config, runs_dir, meta, on_start=_announce, datasets_dir=demos
        )
        typer.echo(f"status: {aggregated.status} after {aggregated.rounds_done} rounds")
        for line in _dagger_lines(aggregated):
            typer.echo(line)
        return
    if isinstance(run_config, GARunConfig | ESRunConfig | NeatRunConfig):
        if isinstance(run_config, GARunConfig):
            train_evolution = train_ga_run
        elif isinstance(run_config, ESRunConfig):
            train_evolution = train_es_run
        else:
            train_evolution = train_neat_run
        evolved = train_evolution(run_config, runs_dir, meta, on_start=_announce)
        typer.echo(f"status: {evolved.status} after {evolved.units_done} generations")
        typer.echo(_best_line(evolved))
        return
    if isinstance(run_config, RLRunConfig):
        learned = train_rl_run(
            run_config, runs_dir, meta, on_start=_announce, datasets_dir=demos
        )  # a PPO run's kept frames (ppo.keep_frames, L11.1)
        typer.echo(f"status: {learned.status} after {learned.units_done} updates")
        typer.echo(_return_line(learned.best_return, learned.best_unit))
        return
    if not isinstance(run_config, ToyRunConfig):
        found = train_random_search_run(run_config, runs_dir, meta, on_start=_announce)
        typer.echo(f"status: {found.status} after {found.units_done} units")
        typer.echo(_best_line(found))
        return
    result = train_toy_run(run_config, runs_dir, meta, on_start=_announce)
    typer.echo(f"status: {result.status} after {result.epochs_done} epochs")
    end = f"{result.end_loss:.6g}" if result.end_loss is not None else "none (diverged at once)"
    typer.echo(f"loss: {result.start_loss:.6g} at the start -> {end} at the last finite epoch")


def _best_line(found) -> str:
    """One line on a random-search, GA, ES or NEAT run's best network (ES: its best centre)."""
    if found.best_fitness is None:
        return "best fitness: none (no unit finished)"
    return f"best fitness: {found.best_fitness:.4f} (found in unit {found.best_unit})"


def _return_line(best_return: float | None, best_unit: int) -> str:
    """One line on an RL run's best mean return of a rollout (undiscounted, task 10.7b)."""
    if best_return is None:
        return "best mean return: none (no update finished)"
    return f"best mean return: {best_return:.4f} (in update {best_unit})"


@app.command()
def resume(
    run: str = typer.Option(..., "--run", help="Run folder to continue, e.g. runs/<run_id>."),
    datasets_dir: str | None = typer.Option(None, help=_DATASETS_HELP),
) -> None:
    """Continue a killed or failed run, of any method, exactly where it stopped."""
    from neurodrive.experiment.config import ConfigError
    from neurodrive.experiment.runner import (
        dagger_result,
        learner_from_config,
        save_dagger_dataset,
    )
    from neurodrive.experiment.runner import resume as resume_run
    from neurodrive.experiment.store import RunStore
    from neurodrive.learn.supervised.dagger import DaggerLearner

    demos = _datasets_dir(datasets_dir)
    try:
        store = RunStore.open(run)
        learner = learner_from_config(  # a fine-tuned run reads its own start network (ADR-138)
            store.read_config(), datasets_dir=demos, runs_dir=store.path.parent, run=store.path
        )
        units_before = len(store.read_metrics())
        status = resume_run(learner, store)
    except (FileNotFoundError, ConfigError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None
    metrics = store.read_metrics()
    typer.echo(f"run folder: {store.path.as_posix()}")
    typer.echo(f"status: {status} after {len(metrics)} units ({units_before} were kept)")
    last = metrics[-1] if metrics else {}
    if "best_fitness" in last:
        typer.echo(f"best fitness: {last['best_fitness']:.4f} (found in unit {last['best_unit']})")
    if "best_return" in last:
        typer.echo(_return_line(last["best_return"], last["best_unit"]))
    if isinstance(learner, DaggerLearner):  # the frames are saved once the run has ended
        for line in _dagger_lines(
            dagger_result(store, status, save_dagger_dataset(store, learner, demos))
        ):
            typer.echo(line)
    elif last.get("val_loss") is not None:
        typer.echo(f"loss: training {last['loss']:.6g}, validation {last['val_loss']:.6g}")
    elif last.get("loss") is not None:
        typer.echo(f"loss: {last['loss']:.6g}")


@app.command()
def sweep(
    config: str = typer.Option(
        ..., "--config", help="YAML config file, e.g. configs/toy_sine.yaml."
    ),
    seeds: str = typer.Option(..., help="Seeds to run, e.g. 0-4 or 0,2,7."),
    tag: str | None = typer.Option(None, help="Override the config's tag; runs get <tag>-s<seed>."),
    epochs: int | None = typer.Option(None, help=_EPOCHS_HELP),
    units: int | None = typer.Option(None, help=_UNITS_HELP),
    runs_dir: str = typer.Option("runs", help="Folder to create the run folders in."),
    study: str | None = typer.Option(None, help=_STUDY_HELP),
    datasets_dir: str | None = typer.Option(None, help=_DATASETS_HELP),
) -> None:
    """Train one config once per seed; summarise the final loss, best fitness or best mean return
    (median, IQR)."""
    from neurodrive.experiment.config import (
        ConfigError,
        DaggerRunConfig,
        GARunConfig,
        ImitationRunConfig,
        PPORunConfig,
        RLRunConfig,
        ToyRunConfig,
        load_config,
    )
    from neurodrive.experiment.runner import (
        parse_seeds,
        pin_dataset,
        pin_pretrained,
        sweep_seeds,
    )
    from neurodrive.experiment.stats import summarise

    demos = _datasets_dir(datasets_dir)
    try:
        _check_study_option(study)
        seed_list = parse_seeds(seeds)
        run_config = load_config(Path(config), tag=tag, epochs=epochs, units=units)
        if isinstance(run_config, ImitationRunConfig | DaggerRunConfig):
            run_config, _ = pin_dataset(run_config, demos)
        if isinstance(run_config, GARunConfig | PPORunConfig):
            pin_pretrained(run_config, runs_dir)  # refuse a missing network up front
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None
    sweep_id, results = sweep_seeds(
        run_config, seed_list, runs_dir, study=study, datasets_dir=demos, on_start=_announce
    )
    typer.echo(f"sweep: {sweep_id} ({len(results)} runs)")
    if len(results) < len(seed_list):  # one of its runs was asked to stop (ADR-118)
        left = ", ".join(str(seed) for seed in seed_list[len(results) :])
        typer.echo(f"stopped on request; seeds not trained: {left}")
        seed_list = seed_list[: len(results)]
    if isinstance(run_config, DaggerRunConfig):
        val, onp = [], []
        for seed, aggregated in zip(seed_list, results, strict=True):
            done = aggregated.status == "completed"
            for values, value in (
                (val, aggregated.end_val_loss),
                (onp, aggregated.end_onpolicy_loss),
            ):
                values.append(value if done and value is not None else float("inf"))
            typer.echo(
                f"  seed {seed}: {aggregated.store.path.name}  {aggregated.status}  "
                f"{aggregated.teacher_queries} teacher queries"
            )
        for name, values in (("validation loss", val), ("on-policy error", onp)):
            s = summarise(values)
            typer.echo(
                f"final {name}: median {s.median:.6g} [IQR {s.q1:.6g} to {s.q3:.6g}] over "
                f"{s.n} seeds (a diverged run, or one without the value, counts as inf)"
            )
        return
    if isinstance(run_config, ImitationRunConfig):
        finals = []
        for seed, cloned in zip(seed_list, results, strict=True):
            final = cloned.end_val_loss if cloned.status == "completed" else None
            finals.append(float("inf") if final is None else final)
            typer.echo(
                f"  seed {seed}: {cloned.store.path.name}  {cloned.status}  {_loss_line(cloned)}"
            )
        s = summarise(finals)
        typer.echo(
            f"final validation loss: median {s.median:.6g} [IQR {s.q1:.6g} to {s.q3:.6g}] over "
            f"{s.n} seeds (a diverged run, or one without a validation set, counts as inf)"
        )
        return
    if isinstance(run_config, RLRunConfig):
        best = []
        for seed, learned in zip(seed_list, results, strict=True):
            best.append(float("-inf") if learned.best_return is None else learned.best_return)
            line = _return_line(learned.best_return, learned.best_unit)
            typer.echo(f"  seed {seed}: {learned.store.path.name}  {learned.status}  {line}")
        s = summarise(best)
        typer.echo(
            f"best mean return: median {s.median:.4f} [IQR {s.q1:.4f} to {s.q3:.4f}] over "
            f"{s.n} seeds (a run without a finished update counts as -inf)"
        )
        return
    if not isinstance(run_config, ToyRunConfig):
        for seed, found in zip(seed_list, results, strict=True):
            typer.echo(
                f"  seed {seed}: {found.store.path.name}  {found.status}  {_best_line(found)}"
            )
        s = summarise([f.best_fitness or 0.0 for f in results])
        typer.echo(
            f"best fitness: median {s.median:.4f} [IQR {s.q1:.4f} to {s.q3:.4f}] over {s.n} seeds"
        )
        return
    finals = []
    for seed, result in zip(seed_list, results, strict=True):
        final = result.end_loss if result.status == "completed" else float("inf")
        finals.append(final)
        typer.echo(
            f"  seed {seed}: {result.store.path.name}  {result.status}  final loss {final:.6g}"
        )
    s = summarise(finals)
    typer.echo(
        f"final loss: median {s.median:.6g} [IQR {s.q1:.6g} to {s.q3:.6g}] over {s.n} seeds"
        " (a diverged run counts as inf)"
    )


@app.command()
def exam(
    run: str = typer.Option(..., "--run", help="Run folder, e.g. runs/<run_id>."),
    unit: int | None = typer.Option(None, "--unit", help="Checkpoint unit to examine."),
    units: str | None = typer.Option(
        None,
        "--units",
        help="Several checkpoints instead of --unit, e.g. 0-20 or 0-4,10 (units without a "
        "checkpoint are skipped).",
    ),
    noisy: bool = typer.Option(
        False,
        "--noisy",
        help="An RL run's noisy card: the same exam driven with the policy's own noise, saved "
        "as noisy_exams/unit_<n>.json (limitation L10.1b, ADR-134).",
    ),
) -> None:
    """Take the Driving Exam with a checkpoint: write exams/unit_<n>.json and print the card.

    Under the card it prints steering reversals per second, which are not stored (ADR-113).
    With ``--noisy`` (a REINFORCE, actor-critic or PPO run) the exam is driven by the policy
    with its noise: sigma from metrics line max(1, n), the nudges from the run's seed, as Study
    S9's first repeat (ADR-134); the mean card is left as it is.
    """
    from neurodrive.env.policies import network_policy
    from neurodrive.experiment.db import DB_NAME, Mirror
    from neurodrive.experiment.exam import format_card, format_reversals, run_exam
    from neurodrive.experiment.metrics import reversal_rates
    from neurodrive.experiment.noisy_exam import (
        NOISY_METHODS,
        checkpoint_std,
        noisy_driver_for,
        noisy_policy_ref,
        run_squashes,
    )
    from neurodrive.experiment.store import NOISY_EXAMS, RunStore

    try:
        store = RunStore.open(run)
        saved = store.checkpoint_units()
        if (unit is None) == (units is None):
            raise ValueError("give either --unit or --units")
        if unit is not None:
            if unit not in saved:
                raise ValueError(f"no checkpoint for unit {unit}; saved units: {saved}")
            chosen = [unit]
        else:
            assert units is not None
            chosen = sorted({u for u in _unit_list(units) if u in saved})
            if not chosen:
                raise ValueError(f"none of the units {units} has a checkpoint; saved: {saved}")
        seed, metrics, squash = 0, [], False
        if noisy:
            method = store.read_meta().get("method")
            if method not in NOISY_METHODS:
                raise ValueError(
                    f"--noisy needs a reinforcement-learning run ({', '.join(NOISY_METHODS)}); "
                    f"this run's method is {method!r}"
                )
            seed, metrics = int(store.read_config()["seed"]), store.read_metrics()
            squash = run_squashes(store.read_config())  # squashed noise (L10.6, ADR-135)
        networks = {}
        for u in chosen:
            networks[u] = store.load_checkpoint(u)  # layered, or a DAG for a NEAT run (ADR-080)
            network_policy(networks[u])  # refuses a network that is not 7 inputs -> 2 outputs
        stds = {u: checkpoint_std(metrics, u) for u in chosen} if noisy else {}
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None
    for u in chosen:
        network = networks[u]
        rates: dict[str, list[float]] = {}

        def note(part: Any, rec: Any, rates: dict[str, list[float]] = rates) -> None:
            rates[part.track] = reversal_rates(rec).tolist()

        if noisy:
            std = stds[u]
            result = run_exam(
                lambda world, n=network, s=std, k=u: noisy_driver_for(
                    n, s, seed, k, world.track.name, squash
                ),
                noisy_policy_ref(store.path.name, u, std, squash),
                on_track=note,
            )
            store.save_noisy_exam(u, result)
            path = store.path / NOISY_EXAMS / f"unit_{u}.json"
        else:
            ref = {"kind": "checkpoint", "run": store.path.name, "unit": u}
            result = run_exam(lambda world, n=network: network_policy(n), ref, on_track=note)
            path = result.save(store.path / "exams" / f"unit_{u}.json")
        typer.echo(format_card(result))
        typer.echo(format_reversals(rates))
        typer.echo(f"{'noisy card' if noisy else 'exam card'}: {path.as_posix()}")
    if not noisy:
        mirror = Mirror(store.path.parent / DB_NAME)  # copy the run again, new cards included
        mirror.sync_run(store)
        mirror.close()


def _unit_list(text: str) -> list[int]:
    """``3``, ``0-20`` or ``0-4,10,12`` as a list of units."""
    units: list[int] = []
    for part in text.split(","):
        first, _, last = part.strip().partition("-")
        units += range(int(first), int(last or first) + 1)
    return units


@app.command()
def validate(
    run: str = typer.Option(..., "--run", help="Run id, or a run folder such as runs/<run_id>."),
    runs_dir: str = typer.Option("runs", "--runs-dir", help="Where a run id is looked up."),
    units: str | None = typer.Option(
        None, "--units", help="Only these examined units, e.g. 0-20 or 0-4,10 (default: all)."
    ),
    workers: int = typer.Option(1, "--workers", help="Checkpoints driven at once."),
    again: bool = typer.Option(False, "--again", help="Drive units already validated again."),
    schedule: str = typer.Option(
        "all",
        "--schedule",
        help="all: every examined checkpoint; equal: only the 10 the equal schedule reads "
        "(limitation L8.2), and the picks printed come from those.",
    ),
) -> None:
    """Drive every examined checkpoint on the validation roads (limitation L5.2, ADR-109).

    Writes validation/unit_<n>.json into the run folder: 8 validation roads x the exam's 5
    centred starts, 2 laps, and the score V (average progress). A run trained on several roads
    also gets training_roads/unit_<n>.json, the drives its training rule reads. Units already
    done on the same roads are skipped. Prints every unit's V and each rule's pick.
    """
    from neurodrive.experiment.compare import (
        candidates,
        run_series,
        select_checkpoint,
        selection_steps,
    )
    from neurodrive.experiment.store import RunStore
    from neurodrive.experiment.validate import validate_run

    folder = Path(run) if (Path(run) / "meta.json").is_file() else Path(runs_dir) / run
    try:
        done = validate_run(
            folder,
            None if units is None else _unit_list(units),
            workers,
            again=again,
            schedule=schedule,
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None
    for kind, driven in done.driven.items():
        typer.echo(f"{kind}: {len(driven)} checkpoints driven now")
    if done.training_roads is not None:
        typer.echo(f"training roads: {', '.join(done.training_roads)}")
    for unit, score in done.scores.items():
        typer.echo(f"  unit {unit:5d}  V {score:.4f}")
    series = run_series(RunStore.open(folder))
    if series is None:
        return
    if schedule == "equal":
        shown = ", ".join(str(c.unit) for c in candidates(series, schedule))
        typer.echo(f"equal schedule: units {shown}")
    for rule in ("training", "validation"):
        try:
            c = select_checkpoint(series, rule, schedule)
        except ValueError as exc:
            typer.echo(f"{rule} rule: {exc}")
            continue
        steps = selection_steps(series, rule, schedule)
        typer.echo(f"{rule} rule picks unit {c.unit} (selection steps {steps:,})")


@app.command()
def baseline(
    name: str = typer.Option(
        "all",
        help="random_network, hand_neuron, scripted_expert, or all three; only by name: "
        "two_neurons (the braking driver of study S1c), racing_expert and racing_expert_full "
        "(limitation L5.3).",
    ),
    seeds: str | None = typer.Option(
        None, help="Seeds of the random network, e.g. 0-4 or 0,2,7 (default 0-9)."
    ),
    runs_dir: str = typer.Option("runs", help="Folder to create the baseline runs in."),
    study: str | None = typer.Option(None, help=_STUDY_HELP),
) -> None:
    """Examine the baselines and store each as a run folder with its exam card."""
    from neurodrive.experiment.baselines import (
        ALL_BASELINES,
        BASELINES,
        DEFAULT_SEEDS,
        make_baselines,
    )
    from neurodrive.experiment.runner import parse_seeds
    from neurodrive.experiment.stats import summarise

    try:
        _check_study_option(study)
        names = BASELINES if name == "all" else (name,)
        if name != "all" and name not in ALL_BASELINES:
            raise ValueError(
                f"unknown baseline {name!r}; choose from {', '.join(ALL_BASELINES)}, all"
            )
        if seeds is not None and "random_network" not in names:
            raise ValueError(f"--seeds is only for random_network; {name} has no seed")
        seed_list = tuple(parse_seeds(seeds)) if seeds is not None else DEFAULT_SEEDS
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None
    runs = make_baselines(runs_dir, names, seed_list, study=study)
    for run in runs:
        t, h = run.card.training, run.card.heldout
        typer.echo(
            f"{run.store.path.name}  completion: training {t['completion_rate']:.2f}, "
            f"held-out {h['completion_rate']:.2f}  held-out median progress "
            f"{h['progress_frac_median']:.3f}"
        )
    randoms = [r.card.heldout for r in runs if r.store.read_meta()["method"] == "random_network"]
    if randoms:
        for key, label in (("completion_rate", "completion"), ("progress_frac_median", "progress")):
            s = summarise([c[key] for c in randoms])
            typer.echo(
                f"random networks, held-out {label}: median {s.median:.3f} "
                f"[IQR {s.q1:.3f} to {s.q3:.3f}] over {s.n} seeds"
            )


@app.command("demo-record")
def demo_record(
    teacher: str = typer.Option(
        "expert",
        help="Who drives: expert (the centreline), racing_expert (a racing line at the expert's "
        "grip), racing_expert_full (a racing line at full grip and braking), or network (a "
        "trained one, with --run; task 11.1).",
    ),
    run: str | None = typer.Option(
        None, "--run", help="With --teacher network: the run folder, e.g. runs/<run_id>."
    ),
    unit: int | None = typer.Option(
        None,
        "--unit",
        help="With --teacher network: the checkpoint that drives (default: the best one on the "
        "training track).",
    ),
    track: str | None = typer.Option(
        None, help="Training track to record on (default train_loop_01)."
    ),
    tracks: str | None = typer.Option(
        None,
        "--tracks",
        help="Several training roads, comma-separated (training/train_gentle_01,...), or a "
        "folder of tracks/ such as training for every road in it, sorted: exam-like start k "
        "and random start j drive roads k mod K and j mod K (dataset v2, limitation L5.1b).",
    ),
    random_starts: int = typer.Option(
        10, help="Seeded random starts besides the exam's 10 starts (0: exam starts only)."
    ),
    seed: int = typer.Option(0, help="Seed of the random starts."),
    start_lateral: float = typer.Option(
        1.0, help="Random starts are moved sideways by up to this many metres (default 1)."
    ),
    start_heading: float = typer.Option(
        0.1, help="Random starts are turned by up to this many radians (default 0.1)."
    ),
    start_overspeed: float | None = typer.Option(
        None,
        help="Random starts begin at the expert's planned speed there plus up to this many m/s, "
        "at most the car's top speed (default: at rest; limitation L6.1a).",
    ),
    cut_after: float | None = typer.Option(
        None,
        help="Random drives are cut after this many seconds (default: whole drives; the exam's "
        "starts always drive to their end).",
    ),
    starts_from: str | None = typer.Option(
        None,
        help="A dataset id or <teacher>-<tag>: the expert drives from the starts that dataset "
        "used, one drive per episode (task 6.7; the exam and random starts are not used).",
    ),
    match_frames: bool = typer.Option(
        False,
        help="With --starts-from: keep only as many frames of each drive as the source's "
        "episode has.",
    ),
    tag: str = typer.Option("default", help="Label in the dataset folder's name."),
    out_dir: str = typer.Option("data/demos", help="Folder to create the dataset folder in."),
) -> None:
    """Record a teacher's driving as a demonstration dataset (dataset.npz + meta.json)."""
    from neurodrive.env.experts import EXPERTS
    from neurodrive.env.track import Track
    from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR, EXAM_V1
    from neurodrive.experiment.store import _git_info
    from neurodrive.experiment.teachers import network_teacher
    from neurodrive.learn.hybrid.distill import record_network, total_experience
    from neurodrive.learn.supervised.demos import (
        DemoDataset,
        find_dataset,
        record_expert,
        record_expert_from_starts,
        road_file,
        save_dataset,
    )

    def load_road(name: str) -> Track:
        path = DEFAULT_TRACKS_DIR / f"{name}.json"
        if not path.is_file():
            raise ValueError(f"unknown track {name!r}")
        return Track.from_json(path)

    def named_roads() -> list[Track]:
        """--track, or --tracks (a folder name means every road in it, sorted)."""
        if tracks is None:
            return [load_road(track or "train_loop_01")]
        names = [n.strip() for n in tracks.split(",") if n.strip()]
        if len(names) == 1 and (DEFAULT_TRACKS_DIR / names[0]).is_dir():
            folder = names[0]
            names = sorted(
                f"{folder}/{p.stem}" for p in (DEFAULT_TRACKS_DIR / folder).glob("*.json")
            )
        if not names:
            raise ValueError(f"no roads in --tracks {tracks!r}")
        return [load_road(name) for name in names]

    try:
        if teacher not in EXPERTS and teacher != "network":
            raise ValueError(
                f"unknown teacher {teacher!r}; {', '.join(EXPERTS)} or network (keyboard demos are "
                "recorded from the live session, task 6.1b)"
            )
        if teacher == "network" and run is None:
            raise ValueError("--teacher network needs --run <run folder>")
        if teacher != "network" and (run is not None or unit is not None):
            raise ValueError("--run and --unit need --teacher network")
        if teacher == "network" and starts_from is not None:
            raise ValueError("--starts-from is only for the experts")
        if track is not None and tracks is not None:
            raise ValueError("give either --track (one road) or --tracks (several), not both")
        if match_frames and starts_from is None:
            raise ValueError("--match-frames needs --starts-from")
        if starts_from is not None and (start_overspeed is not None or cut_after is not None):
            raise ValueError("--start-overspeed and --cut-after do not go with --starts-from")
        if starts_from is not None:
            source = DemoDataset.load(find_dataset(out_dir, starts_from))
            if track is None and tracks is None:  # the source's own roads
                roads = [Track.from_json(road_file(n, DEFAULT_TRACKS_DIR)) for n in source.roads]
            else:
                roads = named_roads()
            dataset = record_expert_from_starts(
                roads,
                source,
                match_frames=match_frames,
                target_laps=EXAM_V1.target_laps,
                params=EXPERTS[teacher],
            )
        else:
            starts = {
                "start_fractions": EXAM_V1.start_fractions,
                "lateral_offsets": EXAM_V1.lateral_offsets,
                "random_starts": random_starts,
                "seed": seed,
                "target_laps": EXAM_V1.target_laps,
                "random_lateral_m": start_lateral,
                "random_heading_rad": start_heading,
                "random_overspeed_mps": start_overspeed,
                "random_cut_s": cut_after,
            }
            roads = named_roads()
            if run is not None:
                found = network_teacher(run, unit)
                dataset = record_network(roads, found.network, found.source, **starts)
            else:
                dataset = record_expert(roads, params=EXPERTS[teacher], **starts)
        folder = save_dataset(dataset, out_dir, tag, provenance=_git_info())
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None
    meta = dataset.meta
    outcomes: dict[str, int] = {}
    for episode in meta["episodes"]:
        outcomes[episode["status"]] = outcomes.get(episode["status"], 0) + 1
    size = sum(p.stat().st_size for p in folder.iterdir())
    typer.echo(f"dataset folder: {folder.as_posix()}")
    if len(dataset.roads) > 1:
        typer.echo(f"roads: {len(dataset.roads)} ({', '.join(dataset.roads)}), dataset v2")
    typer.echo(
        f"frames: {dataset.n_frames:,} from {len(meta['episodes'])} episodes "
        f"({', '.join(f'{n} {s}' for s, n in sorted(outcomes.items()))}); {size / 1e6:.1f} MB"
    )
    typer.echo(f"nearly straight (|steer| < 0.1): {meta['straight_share']:.3f} of the frames")
    if teacher == "network":
        source = meta["teacher"]["params"]
        why = "best on the training track" if source["chosen_by"] == "training" else "named"
        cost = source["cost"]
        typer.echo(f"teacher: {source['run']} unit {source['unit']} ({why})")
        typer.echo(
            f"experience: {cost['env_steps']:,} environment steps and {cost['demo_frames']:,} "
            f"demonstration frames to train the teacher + {dataset.n_frames:,} frames here = "
            f"{total_experience(dataset):,}"
        )


@app.command("demo-merge")
def demo_merge(
    datasets: Annotated[
        list[str],
        typer.Argument(
            help="Dataset ids, or <teacher>-<tag> for the newest such dataset, in this order."
        ),
    ],
    tag: str = typer.Option("merged", help="Label in the new dataset folder's name."),
    datasets_dir: str = typer.Option("data/demos", help="Folder holding the datasets."),
) -> None:
    """Join datasets of one teacher into one new dataset (the sources are left as they are)."""
    from neurodrive.experiment.store import _git_info
    from neurodrive.learn.supervised.demos import (
        DemoDataset,
        find_dataset,
        merge_datasets,
        save_dataset,
    )

    try:
        sources = [DemoDataset.load(find_dataset(datasets_dir, name)) for name in datasets]
        merged = merge_datasets(sources)
        folder = save_dataset(
            merged,
            datasets_dir,
            tag,
            provenance={**_git_info(), "merged_from": merged.meta["starts"]["sources"]},
        )
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None
    typer.echo(f"dataset folder: {folder.as_posix()}")
    if len(merged.roads) > 1:
        typer.echo(f"roads: {len(merged.roads)} ({', '.join(merged.roads)}), dataset v2")
    typer.echo(
        f"frames: {merged.n_frames:,} from {len(merged.meta['episodes'])} episodes "
        f"of {len(sources)} datasets"
    )


@app.command("demo-relabel")
def demo_relabel(
    dataset: Annotated[
        str, typer.Argument(help="Dataset id, or <teacher>-<tag> for the newest such dataset.")
    ],
    expert: str = typer.Option(
        "expert", help="Who answers: expert, racing_expert or racing_expert_full."
    ),
    tag: str | None = typer.Option(None, help="Label in the new folder's name (default: same)."),
    datasets_dir: str = typer.Option("data/demos", help="Folder holding the datasets."),
) -> None:
    """Replace a dataset's labels by a scripted expert's answers to the same states, as a new
    dataset <time>-relabelled-<tag> (the source is left as it is)."""
    from neurodrive.env.experts import EXPERTS
    from neurodrive.env.track import Track
    from neurodrive.experiment.store import _git_info
    from neurodrive.learn.supervised.demos import (
        DemoDataset,
        find_dataset,
        relabel_dataset,
        road_file,
        save_dataset,
    )

    if expert not in EXPERTS:
        typer.echo(f"unknown expert {expert!r}; one of: {', '.join(EXPERTS)}", err=True)
        raise typer.Exit(code=2)
    try:
        source = DemoDataset.load(find_dataset(datasets_dir, dataset))
        roads = [Track.from_json(road_file(name)) for name in source.roads]
        made = relabel_dataset(roads, source, EXPERTS[expert])
        name = tag or source.meta.get("tag", "default")
        folder = save_dataset(made, datasets_dir, name, provenance=_git_info())
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from None
    far = abs(made.label - source.label).mean(axis=0)
    typer.echo(f"dataset folder: {folder.as_posix()}")
    typer.echo(
        f"frames: {made.n_frames:,}, every sensor reading as recorded; mean change of the labels: "
        f"steer {far[0]:.3f}, throttle {far[1]:.3f}"
    )


def _size(n: float) -> str:
    """Bytes as text: 1,234,567 -> 1.2 MB (1 MB = 10^6 bytes)."""
    if n >= 1e9:
        return f"{n / 1e9:.2f} GB"
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.0f} kB"


@app.command()
def clean(
    runs_dir: str = typer.Option("runs", help="Folder of run folders."),
    datasets_dir: str | None = typer.Option(None, help=_DATASETS_HELP),
    caches: bool = typer.Option(False, "--caches", help="Also list the study caches (kept)."),
    yes: bool = typer.Option(False, "--yes", help="Delete what is listed. Without it: only list."),
) -> None:
    """List what the browser tests, failed runs and old checks left behind; delete it with --yes."""
    import sqlite3

    from neurodrive.experiment.clean import delete, plan

    found = plan(runs_dir, _datasets_dir(datasets_dir))
    for item in found.delete:
        typer.echo(f"  {_size(item.size):>9}  {item.kind}: {item.path.name} ({item.why})")
    for item in found.spared:
        typer.echo(f"  kept: {item.path.name} ({item.why})")
    if caches:
        for item in found.caches:
            typer.echo(f"  {_size(item.size):>9}  {item.kind}: {item.path.name} ({item.why})")
    total = _size(sum(item.size for item in found.delete))
    if not found.delete:
        typer.echo("nothing to delete")
        return
    if not yes:
        typer.echo(f"{len(found.delete)} items, {total}. Nothing was deleted; add --yes to delete.")
        return
    try:
        problems = delete(found, runs_dir)
    except sqlite3.Error as exc:
        typer.echo(f"the folders are deleted, the database is not up to date: {exc}", err=True)
        typer.echo("repair it with: nd db rebuild", err=True)
        raise typer.Exit(code=1) from None
    for line in problems:
        typer.echo(line)
    typer.echo(f"deleted {len(found.delete) - len(problems)} of {len(found.delete)} items, {total}")
    if problems:
        raise typer.Exit(code=1)


db_app = typer.Typer(
    help="The SQLite mirror of the run folders (runs/neurodrive.db).", no_args_is_help=True
)
app.add_typer(db_app, name="db")


@db_app.command("rebuild")
def db_rebuild(
    runs_dir: str = typer.Option("runs", help="Folder of run folders (the database lives in it)."),
) -> None:
    """Empty the database and copy every run folder into it again."""
    from neurodrive.experiment.db import DB_NAME, rebuild

    if not Path(runs_dir).is_dir():
        typer.echo(f"no such folder: {runs_dir}", err=True)
        raise typer.Exit(code=2)
    summary = rebuild(runs_dir)
    rows = summary.rows
    typer.echo(f"rebuilt {(Path(runs_dir) / DB_NAME).as_posix()} from {rows['runs']} run folders")
    for table in ("studies", "metrics", "checkpoints", "exams", "exam_episodes"):
        typer.echo(f"  {table}: {rows[table]:,} rows")
    for name, reason in summary.skipped:
        typer.echo(f"  skipped {name}: {reason}")


@db_app.command("check")
def db_check(
    runs_dir: str = typer.Option("runs", help="Folder of run folders (the database lives in it)."),
) -> None:
    """Compare the database with the run folders; exit code 1 if they differ."""
    from neurodrive.experiment.db import check, run_folders

    problems = check(runs_dir)
    if not problems:
        typer.echo(f"the database matches the folders ({len(run_folders(runs_dir))} runs)")
        return
    for line in problems:
        typer.echo(line)
    typer.echo(
        f"{len(problems)} difference(s). The folders are the master copy: nd db rebuild "
        "makes the database match them."
    )
    raise typer.Exit(code=1)
