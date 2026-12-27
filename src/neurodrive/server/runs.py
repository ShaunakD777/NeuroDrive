"""Run folders as REST answers (api v1.11, ADR-031, ADR-033): the toy lab and "Compare runs";
since api v1.14 (task 5.9, ADR-042) also checkpoint diffs and exam cards for the run timeline.

``RunLibrary`` reads the run folders under one directory (``runs/`` by default) and turns them into
the message models of ``schemas.py``. It only reads: training writes the folders. A run id must
look like a run folder name (``<YYYYMMDD-HHMMSS>-<method>-<tag>``, letters, digits, ``_`` and
``-``), so a request can never reach outside the runs directory.

A GA run trained on several roads (limitation L5.1d, ADR-110, api v1.38) races start k on road
k mod K: ``RunLibrary.road`` loads a run's road from the folder training found it in (the
repository's ``tracks/`` by default), never from the live track list, which ``--tracks-dir`` may
point anywhere.
"""

import math
import os
import re
import threading
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from neurodrive.core.nn.dag import DagNetwork
from neurodrive.core.nn.io import AnyNetwork
from neurodrive.core.nn.network import Network
from neurodrive.env.track import Track
from neurodrive.experiment.compare import BudgetTable as CompareBudgetTable
from neurodrive.experiment.compare import CardNumbers, compare_series, read_card, run_series
from neurodrive.experiment.config import ConfigError, GARunConfig, parse_config, to_ga_settings
from neurodrive.experiment.evolution_view import evolution_view, generation_starts
from neurodrive.experiment.lineage_view import ancestry, as_layers, mutation_change
from neurodrive.experiment.stats import Summary, curve_bands, summarise
from neurodrive.experiment.store import RunStore
from neurodrive.experiment.toy_view import toy_checkpoint_view
from neurodrive.explain.dag import dag_change
from neurodrive.learn.evolution.ga import GASettings, ranking
from neurodrive.learn.evolution.random_search import StartPoses, road_of_start
from neurodrive.learn.supervised.demos import TRACKS_DIR
from neurodrive.server.schemas import (
    Ancestry,
    AncestryStepView,
    BudgetRow,
    BudgetTable,
    CheckpointDiff,
    CheckpointList,
    CheckpointNetwork,
    CompareGroup,
    CompareResponse,
    CompareRun,
    DagCheckpointDiff,
    EvolutionView,
    ExamCardResponse,
    ExamInterval,
    ExamIntervals,
    ExamStat,
    ExamTable,
    FirstStageRow,
    GenerationStarts,
    GroupDifference,
    MethodCompareGroup,
    MethodCompareResponse,
    MutationView,
    NativeGroup,
    NativePanel,
    RunDetail,
    RunListResponse,
    RunMetrics,
    RunSummary,
    ToyCheckpointResponse,
)

RUN_ID = re.compile(r"\d{8}-\d{6}-[A-Za-z0-9_-]+")
ROAD_PART = re.compile(r"[A-Za-z0-9_-]+")  # one folder or file name of a road (no "..")


def _sig(value: float | None, digits: int = 6) -> float | None:
    """``value`` rounded to ``digits`` significant digits (None stays None)."""
    return None if value is None else float(f"{value:.{digits}g}")


def _sig_finite(value: float) -> float | None:
    """Like :func:`_sig`, but +infinity (a diverged run in a statistic) becomes None."""
    return None if math.isinf(value) else _sig(value)


def _stat(summary: Summary) -> ExamStat:
    """Median, Q1 and Q3 of an exam number, rounded to 6 significant digits."""
    return ExamStat(
        median=float(f"{summary.median:.6g}"),
        q1=float(f"{summary.q1:.6g}"),
        q3=float(f"{summary.q3:.6g}"),
    )


def _budget_table(table: CompareBudgetTable | None) -> BudgetTable:
    """The wire form of a group's budget table (task 8.2), rounded like the rest; since
    limitation L11.5 with its first stage's line."""
    assert table is not None  # compare_series always fills it
    sel, first = table.selection_steps, table.first_stage
    return BudgetTable(
        run=BudgetRow(**{k: _stat(v) for k, v in table.run.items()}),
        checkpoint=BudgetRow(**{k: _stat(v) for k, v in table.checkpoint.items()}),
        selection_steps=None if sel is None else _stat(sel),
        unspent=table.unspent,  # type: ignore[arg-type]
        first_stage=(
            None
            if first is None
            else FirstStageRow(
                **{k: _stat(v) for k, v in first.items()}, runs=table.first_stage_runs
            )
        ),
    )


def _sig_array(values: np.ndarray, digits: int = 6) -> list:
    return np.vectorize(lambda v: float(f"{v:.{digits}g}"), otypes=[float])(values).tolist()


def _layered(net: AnyNetwork, unit: int) -> Network:
    """``net`` if it is a layered network; ``ValueError`` in plain words for a NEAT checkpoint
    (a DAG network has no layers, so it has no weight matrices to send; ADR-080)."""
    if isinstance(net, DagNetwork):
        raise ValueError(
            f"checkpoint {unit} is an evolved NEAT network without layers; the live session "
            "sends it as dag_network, and dag_diff compares two of them (api v1.31)"
        )
    return net


def _dag(net: AnyNetwork, unit: int) -> DagNetwork:
    """``net`` if it is a DAG network; ``ValueError`` in plain words for a layered checkpoint."""
    if not isinstance(net, DagNetwork):
        raise ValueError(f"checkpoint {unit} is a layered network, not a NEAT (DAG) network")
    return net


def _network(run_id: str, unit: int, net: Network) -> CheckpointNetwork:
    spec = net.spec
    return CheckpointNetwork(
        run_id=run_id,
        unit=unit,
        layer_sizes=list(spec.layer_sizes),
        activations=[spec.activation_name(i) for i in range(spec.n_layers)],  # type: ignore[misc]
        weights=[np.round(w, 4).tolist() for w in net.weights],
        biases=[np.round(b, 4).tolist() for b in net.biases],
    )


@dataclass(frozen=True)
class GAGeneration:
    """One saved generation of a GA run (task 7.6, ADR-057): its genome matrix (N, P), the
    run's GA settings and fitness roads, the generation's ``extra/population.jsonl`` line
    (fitness, finished, crashed, elite, champion) and the latest saved generation.

    ``tracks`` are the run's K training roads as its config names them, relative to the tracks
    folder (``[fitness.track]`` for a run on one road); start k was driven on road k mod K
    (ADR-106, limitation L5.1d).

    ``poses`` are the generation's own starts when the run drew fresh ones (limitation L7.1,
    ADR-123), else None: the settings' fixed starts."""

    run: str
    unit: int
    settings: GASettings
    tracks: tuple[str, ...]
    genomes: np.ndarray
    line: dict[str, Any]
    last_unit: int
    poses: StartPoses | None = None

    def start_pose(self, start: int, length: float) -> tuple[float, float, float]:
        """Arc length, sideways offset and turn of start ``start`` on a road ``length`` long:
        the generation's saved fresh start, or the settings' fixed one (turn 0)."""
        if self.poses is not None:
            s0, lateral, heading = self.poses.on(length)
            return float(s0[start]), float(lateral[start]), float(heading[start])
        s0, lateral = self.settings.evaluation().starts(length)
        return float(s0[start]), float(lateral[start]), 0.0

    @property
    def several_roads(self) -> bool:
        """True when the run trained on more than one road."""
        return len(self.tracks) > 1

    def start_track(self, start: int) -> str:
        """The road start ``start`` was driven on: road k mod K (ADR-106)."""
        deal = road_of_start(self.settings.starts_per_network, len(self.tracks))
        return self.tracks[int(deal[start])]

    def start_roads(self) -> list[str] | None:
        """The road name of every start (null for a run on one road), as the browser shows it."""
        if not self.several_roads:
            return None
        return [Path(self.start_track(k)).name for k in range(self.settings.starts_per_network)]


FileKey = tuple[int, int]  # a file's modification time (ns) and size


def _file_key(path: str) -> FileKey | None:
    """A cheap sign of whether a file changed, or None if it is missing."""
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


class RunLibrary:
    """Read-only access to the run folders in ``runs_dir`` (it may not exist yet)."""

    def __init__(
        self, runs_dir: Path, roads_dir: Path = TRACKS_DIR, datasets_dir: Path | None = None
    ) -> None:
        self.runs_dir = Path(runs_dir)
        # Where a student's dataset, and so its teacher's cost, is found (limitation L11.5);
        # None: a student is compared without its teacher's cost.
        self.datasets_dir = None if datasets_dir is None else Path(datasets_dir)
        # Where a run's training roads are found: the folder training read them from (ADR-110).
        self.roads_dir = Path(roads_dir)
        self._roads: dict[str, Track] = {}
        # Exam-card numbers for POST /api/compare, by path, kept while the file's modification
        # time and size stay the same (a card changes only when a resumed run is cut back).
        self._cards: dict[Path, tuple[int, int, CardNumbers]] = {}
        # One line of GET /api/runs per run, kept the same way: while the two files it is made from
        # (meta.json, checkpoints/index.json) keep their time and size. Reading both files of every
        # run for every list took 0.35 s with 989 runs (limitation L5.5).
        self._summaries: dict[str, tuple[FileKey, FileKey, RunSummary]] = {}
        self._listing = threading.Lock()

    def _card(self, path: Path) -> CardNumbers:
        stat = path.stat()
        known = self._cards.get(path)
        if known is not None and known[:2] == (stat.st_mtime_ns, stat.st_size):
            return known[2]
        numbers = read_card(path)
        self._cards[path] = (stat.st_mtime_ns, stat.st_size, numbers)
        return numbers

    def store(self, run_id: str) -> RunStore:
        """The run folder called ``run_id``; ``KeyError`` if the name is malformed or unknown."""
        if not RUN_ID.fullmatch(run_id):
            raise KeyError(run_id)
        path = self.runs_dir / run_id
        if not (path / "meta.json").is_file():
            raise KeyError(run_id)
        return RunStore.open(path)

    def road(self, name: str) -> Track:
        """The training road a run's config names (``train_loop_01`` or
        ``training/train_gentle_01``, relative to ``roads_dir``), cached; ``ValueError`` in plain
        words for a malformed name, a missing file or a road whose split is not ``train`` (a GA
        run only ever trained on such roads, ADR-106)."""
        parts = name.split("/")
        if not all(ROAD_PART.fullmatch(part) for part in parts):
            raise ValueError(f"the run names a road {name!r} this server will not open")
        if name not in self._roads:
            path = self.roads_dir.joinpath(*parts).with_suffix(".json")
            if not path.is_file():
                raise ValueError(f"the run's training road {name!r} is not available")
            road = Track.from_json(path)
            if road.split != "train":
                raise ValueError(
                    f"the run names {name!r}, whose split is {road.split!r}, not a training road"
                )
            self._roads[name] = road
        return self._roads[name]

    def ga_generation(self, run_id: str, unit: int) -> GAGeneration:
        """Generation ``unit`` of GA run ``run_id``; ``ValueError`` in plain words if the run is
        unknown, not a GA run, has no saved generations, or not this one."""
        try:
            store = self.store(run_id)
        except KeyError:
            raise ValueError(f"unknown run {run_id!r}") from None
        data = store.read_config()
        if data.get("method") != "ga":
            raise ValueError(
                f"run {run_id!r} is a {data.get('method')} run; population mode needs a GA run"
            )
        try:
            config = parse_config(data, source=run_id)
        except ConfigError as error:
            raise ValueError(
                f"run {run_id!r} has a config this version cannot read: {error}"
            ) from None
        assert isinstance(config, GARunConfig)
        units = store.unit_array_units("generations")
        if not units:
            raise ValueError(
                f"run {run_id!r} has no saved generations (trained before task 7.6): train it "
                "again to race its generations"
            )
        # only this generation's line, read from the end of the file (limitation L7.8)
        line = store.read_extra_line("population", unit) if unit in units else None
        if line is None:
            raise ValueError(
                f"run {run_id!r} has no saved generation {unit}; saved: {units[0]} to {units[-1]}"
            )
        arrays = store.load_unit_arrays("generations", unit)
        genomes = arrays["genomes"]
        poses = None
        if "start_fraction" in arrays:  # fresh starts, saved with the generation (L7.1)
            poses = StartPoses(
                arrays["start_fraction"], arrays["start_lateral"], arrays["start_heading"]
            )
        return GAGeneration(
            run=run_id,
            unit=unit,
            settings=to_ga_settings(config),
            tracks=tuple(config.fitness.roads),  # one road or several (L5.1d)
            genomes=np.asarray(genomes, dtype=np.float64),
            line=line,
            last_unit=units[-1],
            poses=poses,
        )

    def list(self) -> RunListResponse:
        """Every run folder, newest first. Per folder: (1) take the time and size of its two files;
        (2) if they are those of the last list, its line is the same: reuse it; (3) else read the
        files. The times are taken before reading, so a file replaced meanwhile is read again by
        the next list. A folder without one of the files (a run being created) is left out.

        Lists asked for at the same time take turns, so only the first reads a changed folder.
        """
        with self._listing:
            known, self._summaries = self._summaries, {}
            names = os.listdir(self.runs_dir) if self.runs_dir.is_dir() else []
            for name in sorted(names, reverse=True):  # names start with the time
                if not RUN_ID.fullmatch(name):
                    continue
                path = self.runs_dir / name
                meta_key = _file_key(f"{path}/meta.json")
                index_key = _file_key(f"{path}/checkpoints/index.json")
                if meta_key is None or index_key is None:
                    continue
                seen = known.get(name)
                if seen is None or seen[:2] != (meta_key, index_key):
                    seen = (meta_key, index_key, self._summary(RunStore.open(path)))
                self._summaries[name] = seen
            return RunListResponse(runs=[line for _, _, line in self._summaries.values()])

    def _summary(self, store: RunStore) -> RunSummary:
        """A run's line in the list, read from its folder."""
        meta, units = store.read_meta(), store.checkpoint_units()
        return RunSummary(
            run_id=store.path.name,
            method=meta["method"],
            tag=meta["tag"],
            status=meta["status"],
            started_at=meta["started_at"],
            ended_at=meta["ended_at"],
            checkpoints=len(units),
            last_unit=units[-1] if units else None,
            sweep=meta.get("sweep"),
            study=meta.get("study"),
        )

    def detail(self, run_id: str) -> RunDetail:
        store = self.store(run_id)
        return RunDetail(run_id=run_id, config=store.read_config(), meta=store.read_meta())

    def metrics(self, run_id: str) -> RunMetrics:
        records = self.store(run_id).read_metrics()
        layers = max((len(r.get("grad_norm") or []) for r in records), default=0)
        grad_norm = [
            [_sig((r.get("grad_norm") or [None] * layers)[layer]) for r in records]
            for layer in range(layers)
        ]
        return RunMetrics(
            run_id=run_id,
            unit=[int(r["unit"]) for r in records],
            loss=[_sig(r.get("loss")) for r in records],
            loss_before=[_sig(r.get("loss_before")) for r in records],
            grad_norm=grad_norm,
            diverged=[bool(r.get("diverged", False)) for r in records],
        )

    def evolution(self, run_id: str, start: int | None = None) -> EvolutionView:
        """The evolution charts of GA run ``run_id`` (task 7.7), for every start or, with
        ``start`` = k, for start k alone (ADR-059); ``KeyError`` for an unknown run, ``ValueError``
        in plain words for a run that is not a GA run, whose files disagree, or that has no
        per-start results (or no such start) when ``start`` is given."""
        store = self.store(run_id)
        data = store.read_config()
        method = data.get("method")
        if method not in ("ga", "es", "neat"):
            raise ValueError(
                f"run {run_id!r} is a {method} run; the evolution charts need a GA, ES or NEAT run"
            )
        population = store.read_extra_lines("population")
        starts = None
        if method == "ga":
            elite = int((data.get("population") or {}).get("elite", 0))
            starts = {
                u: store.load_unit_arrays("generations", u)
                for u in store.unit_array_units("generations")
            }
        elif method == "neat":  # the champion always passes, so at least one (limitation L9.6)
            elite = max((len(line.get("elite", [])) for line in population), default=0)
        else:  # ES keeps no member: its N nudges are new every generation; "best" is the best one
            elite = 0
            population = [{**line, "champion": line["best"]} for line in population]
        view = evolution_view(
            store.read_metrics(), population, elite=elite, starts=starts, start=start
        )
        s = view.stats
        return EvolutionView(
            run_id=run_id,
            population=view.population,
            elite=view.elite,
            unit=view.unit,
            best_so_far=[_sig(v) for v in view.best_so_far],  # type: ignore[misc]
            best=[_sig(g.best) for g in s],  # type: ignore[misc]
            q3=[_sig(g.q3) for g in s],  # type: ignore[misc]
            median=[_sig(g.median) for g in s],  # type: ignore[misc]
            mean=[_sig(g.mean) for g in s],  # type: ignore[misc]
            q1=[_sig(g.q1) for g in s],  # type: ignore[misc]
            worst=[_sig(g.worst) for g in s],  # type: ignore[misc]
            zero=view.zero,
            diversity=[_sig(v) for v in view.diversity],
            finished_share=[_sig(v) for v in view.finished_share],
            finishers=view.finishers,
            champion=view.champion,
            band_width=view.band_width,
            edges=view.edges.tolist(),
            counts=view.counts.tolist(),
            start=view.start,
            n_starts=view.n_starts,
            start_finish_share=(
                None if view.start_finish_share is None else _sig_array(view.start_finish_share)
            ),
            start_mean=None if view.start_mean is None else _sig_array(view.start_mean),
        )

    def generation_starts(self, run_id: str, unit: int) -> GenerationStarts:
        """How every network of generation ``unit`` of GA run ``run_id`` drove from every start
        (ADR-059); ``KeyError`` for an unknown run, ``ValueError`` in plain words otherwise (not
        a GA run, no such generation, no per-start results)."""
        self.store(run_id)  # KeyError for an unknown run (404), before any other refusal
        gen = self.ga_generation(run_id, unit)
        store = self.store(run_id)
        grid = generation_starts(gen.line, store.load_unit_arrays("generations", unit))
        # a lap of length 1: shares (a fresh-start generation's own starts, limitation L7.1)
        if gen.poses is not None:
            fractions, lateral = gen.poses.fraction, gen.poses.lateral
        else:
            fractions, lateral = gen.settings.evaluation().starts(1.0)
        return GenerationStarts(
            run_id=run_id,
            unit=unit,
            population=len(grid.order),
            n_starts=grid.start_fitness.shape[1],
            elite=[int(v) for v in gen.line["elite"]],
            champion=int(gen.line["champion"]),
            start_fraction=[_sig(float(v)) for v in fractions],  # type: ignore[misc]
            start_lateral_m=[_sig(float(v)) for v in lateral],  # type: ignore[misc]
            start_roads=gen.start_roads(),
            fitness=_sig_array(grid.fitness),
            order=grid.order,
            start_fitness=_sig_array(grid.start_fitness),
            status=grid.status,
            progress=_sig_array(grid.progress),
            finish_time=[[_sig(t) for t in row] for row in grid.finish_time],
            finish_share=_sig_array(grid.finish_share),
            start_mean=_sig_array(grid.start_mean),
        )

    def _lineage(self, run_id: str, unit: int) -> GAGeneration:
        """Generation ``unit`` of a GA run that records its lineage (task 7.8); ``KeyError`` for
        an unknown run, ``ValueError`` in plain words otherwise."""
        self.store(run_id)  # KeyError for an unknown run (404), before any other refusal
        gen = self.ga_generation(run_id, unit)
        if not self.store(run_id).has_extra_lines("lineage"):
            raise ValueError(
                f"run {run_id!r} records no lineage (trained before task 7.8): train it again to "
                "see where its networks came from"
            )
        return gen

    def ancestry(self, run_id: str, unit: int, row: int | None = None) -> Ancestry:
        """The line of descent of row ``row`` (default: the champion) of generation ``unit`` of GA
        run ``run_id`` (task 7.8, ADR-060), back to generation 1 through the main parents.

        Since limitation L7.8 (ADR-128) both line files are read from their ends, one line at a
        time, and the walk holds two generations' genomes at most: the memory does not grow
        with the run's length."""
        gen = self._lineage(run_id, unit)
        store = self.store(run_id)
        p = gen.settings.spec.n_parameters

        def genomes(u: int) -> np.ndarray | None:
            if u == unit:
                return gen.genomes  # loaded already
            return store.load_unit_array("generations", u, "genomes")

        with (
            closing(store.extra_lines_backward("lineage")) as lineage,
            closing(store.extra_lines_backward("population")) as population,
        ):
            steps = ancestry(lineage, population, unit, row, p, genomes, newest_first=True)
        return Ancestry(
            run_id=run_id,
            unit=unit,
            row=steps[0].row,
            n_genes=p,
            steps=[
                AncestryStepView(
                    unit=s.unit,
                    row=s.row,
                    fitness=_sig(s.fitness),  # type: ignore[arg-type]
                    rank=s.rank,
                    origin=s.origin,  # type: ignore[arg-type]
                    parents=s.parents,
                    crossed=s.crossed,
                    main_parent=s.main_parent,
                    from_main=s.from_main,
                    from_other=s.from_other,
                    mutated=s.mutated,
                    distance=None if s.distance is None else _sig(s.distance),
                )
                for s in steps
            ],
        )

    def mutation(self, run_id: str, unit: int, row: int) -> MutationView:
        """What made row ``row`` of generation ``unit`` of GA run ``run_id`` differ from its
        parents (task 7.8, ADR-060): the mutation nudges and the genes from the other parent, in
        the network's weight and bias shapes."""
        gen = self._lineage(run_id, unit)
        store = self.store(run_id)
        n = gen.genomes.shape[0]
        if not 0 <= row < n:
            raise ValueError(f"generation {unit} has {n} networks; there is no row {row}")
        if unit == 1:
            raise ValueError("a network of generation 1 has no parent in this run to compare with")
        rows = (store.read_extra_line("lineage", unit) or {}).get("rows")
        if rows is None:
            raise ValueError(f"the origins of generation {unit} are unknown (no lineage line)")
        before = self.ga_generation(run_id, unit - 1)
        d = mutation_change(rows[row], gen.genomes[row], before.genomes)
        spec = gen.settings.spec
        dw, db = as_layers(spec, d.delta)
        cw, cb = as_layers(spec, d.change)
        mw, mb = as_layers(spec, d.mutated.astype(np.float64))
        ow, ob = as_layers(spec, d.from_other.astype(np.float64))
        _, ranks = ranking(gen.line["fitness"])
        _, old_ranks = ranking(before.line["fitness"])
        return MutationView(
            run_id=run_id,
            unit=unit,
            row=row,
            origin=d.origin,  # type: ignore[arg-type]
            parents=d.parents,
            parents_fitness=[_sig(float(before.line["fitness"][p])) for p in d.parents],  # type: ignore[misc]
            parents_rank=[int(old_ranks[p]) for p in d.parents],
            crossed=d.crossed,
            main_parent=d.main_parent,
            other_parent=d.other_parent,
            fitness=_sig(float(gen.line["fitness"][row])),  # type: ignore[arg-type]
            rank=int(ranks[row]),
            n_genes=spec.n_parameters,
            n_mutated=d.n_mutated,
            n_from_other=d.n_from_other,
            layer_sizes=list(spec.layer_sizes),
            weight_delta=[_sig_array(w) for w in dw],
            bias_delta=[_sig_array(b) for b in db],
            max_abs_delta=_sig(d.max_abs_delta),  # type: ignore[arg-type]
            weight_change=[np.round(w, 4).tolist() for w in cw],
            bias_change=[np.round(b, 4).tolist() for b in cb],
            weight_mutated=[(w > 0).tolist() for w in mw],
            bias_mutated=[(b > 0).tolist() for b in mb],
            weight_from_other=[(w > 0).tolist() for w in ow],
            bias_from_other=[(b > 0).tolist() for b in ob],
        )

    def checkpoints(self, run_id: str) -> CheckpointList:
        return CheckpointList(run_id=run_id, units=self.store(run_id).checkpoint_units())

    def network(self, run_id: str, unit: int) -> CheckpointNetwork:
        """A layered checkpoint's weights; ``ValueError`` for a NEAT (DAG) checkpoint."""
        return _network(run_id, unit, _layered(self.store(run_id).load_checkpoint(unit), unit))

    def diff(self, run_id: str, unit: int, from_unit: int) -> CheckpointDiff:
        """What changed from checkpoint ``from_unit`` to checkpoint ``unit``, weight by weight.

        delta = w(unit) - w(from_unit) for every weight and bias; M = the largest |delta|;
        change = delta / M (between -1 and 1, all 0 when M = 0). ``KeyError`` for an unknown run
        or checkpoint, ``ValueError`` when the two networks have different layer sizes.
        """
        store = self.store(run_id)
        new = _layered(store.load_checkpoint(unit), unit)
        old = _layered(store.load_checkpoint(from_unit), from_unit)
        if new.spec.layer_sizes != old.spec.layer_sizes:
            raise ValueError(
                f"checkpoints {from_unit} and {unit} have different layer sizes "
                f"({list(old.spec.layer_sizes)} and {list(new.spec.layer_sizes)})"
            )
        dw = [a - b for a, b in zip(new.weights, old.weights, strict=True)]
        db = [a - b for a, b in zip(new.biases, old.biases, strict=True)]
        biggest = max(float(np.max(np.abs(d), initial=0.0)) for d in [*dw, *db])
        scale = biggest if biggest > 0 else 1.0
        return CheckpointDiff(
            run_id=run_id,
            unit=unit,
            from_unit=from_unit,
            layer_sizes=list(new.spec.layer_sizes),
            weight_delta=[_sig_array(d) for d in dw],
            bias_delta=[_sig_array(d) for d in db],
            max_abs_delta=_sig(biggest),
            weight_change=[np.round(d / scale, 4).tolist() for d in dw],
            bias_change=[np.round(d / scale, 4).tolist() for d in db],
        )

    def dag_diff(self, run_id: str, unit: int, from_unit: int) -> DagCheckpointDiff:
        """What changed from NEAT checkpoint ``from_unit`` to NEAT checkpoint ``unit`` (task 9B.5):
        nodes matched by id and wires by (source, target) (``explain/dag.py: dag_change``).
        ``KeyError`` for an unknown run or checkpoint, ``ValueError`` for a layered checkpoint."""
        store = self.store(run_id)
        new = _dag(store.load_checkpoint(unit), unit)
        old = _dag(store.load_checkpoint(from_unit), from_unit)
        change = dag_change(old, new)
        return DagCheckpointDiff(
            run_id=run_id,
            unit=unit,
            from_unit=from_unit,
            new_nodes=list(change.new_nodes),
            wire_new=list(change.wire_new),
            weight_delta=_sig_array(change.weight_delta),
            weight_change=np.round(change.weight_change, 4).tolist(),
            bias_new=list(change.bias_new),
            bias_delta=_sig_array(change.bias_delta),
            bias_change=np.round(change.bias_change, 4).tolist(),
            removed_wires=[list(pair) for pair in change.removed_wires],
            max_abs_delta=_sig(change.max_abs_delta),
        )

    def exam_card(self, run_id: str, unit: int) -> ExamCardResponse:
        """The exam card of checkpoint ``unit`` as stored; ``KeyError`` if there is none."""
        store = self.store(run_id)
        if unit not in store.exam_units():
            raise KeyError(unit)
        return ExamCardResponse(run_id=run_id, unit=unit, card=store.load_exam(unit).to_dict())

    def noisy_exam_card(self, run_id: str, unit: int) -> ExamCardResponse:
        """The noisy card of checkpoint ``unit`` (ADR-134); ``KeyError`` if there is none."""
        store = self.store(run_id)
        if unit not in store.noisy_exam_units():
            raise KeyError(unit)
        card = store.load_noisy_exam(unit).to_dict()
        return ExamCardResponse(run_id=run_id, unit=unit, card=card)

    def toy(self, run_id: str, unit: int) -> ToyCheckpointResponse:
        """The toy lab's numbers for one checkpoint; ``ValueError`` if it is not a toy run."""
        store = self.store(run_id)
        if not store.read_meta()["method"].startswith("toy_"):
            raise ValueError(f"{run_id} is not a toy run")
        view = toy_checkpoint_view(store, unit)
        return ToyCheckpointResponse(
            run_id=run_id,
            unit=unit,
            network=_network(run_id, unit, view.network),
            loss=_sig(view.loss),
            data_x=np.round(view.data_x, 4).tolist(),
            data_y=np.round(view.data_y, 4).tolist(),
            grid_x=np.round(view.grid_x, 4).tolist(),
            grid_y=None if view.grid_y is None else np.round(view.grid_y, 4).tolist(),
            prediction_curve=(
                None
                if view.prediction_curve is None
                else np.round(view.prediction_curve, 4).tolist()
            ),
            prediction_map=(
                None if view.prediction_map is None else np.round(view.prediction_map, 4).tolist()
            ),
            weight_gradients=[_sig_array(g) for g in view.weight_gradients],
            bias_gradients=[_sig_array(g) for g in view.bias_gradients],
            glow=[np.round(g, 3).tolist() for g in view.glow],
            max_gradient=_sig(view.max_gradient),
        )

    def compare(self, run_ids: Sequence[str], metric: str) -> CompareResponse:
        """Curves of ``metric`` for ``run_ids``, grouped by sweep, with median and IQR per epoch.

        ``KeyError`` for a malformed or unknown run id, ``ValueError`` for an unknown metric or
        an empty list. A run's ``loss`` curve starts at epoch 0 (the loss before training);
        ``val_loss`` starts at epoch 1. Runs without values for ``metric`` are skipped.
        """
        if metric not in ("loss", "val_loss"):
            raise ValueError(f"unknown metric {metric!r}; valid: loss, val_loss")
        if not run_ids:
            raise ValueError("no runs asked for")
        curves: list[CompareRun] = []
        skipped: list[str] = []
        for run_id in dict.fromkeys(run_ids):  # keep the order, drop repeats
            store = self.store(run_id)
            meta, records = store.read_meta(), store.read_metrics()
            if not records or all(metric not in r for r in records):
                skipped.append(run_id)
                continue
            values = [r.get(metric) for r in records]
            unit = [int(r["unit"]) for r in records]
            if metric == "loss":
                values, unit = [records[0].get("loss_before"), *values], [0, *unit]
            diverged = meta["status"] == "diverged" or bool(records[-1].get("diverged"))
            finite = [v for v in values if v is not None]
            seed = store.read_config().get("seed")
            curves.append(
                CompareRun(
                    run_id=run_id,
                    group_id=meta.get("sweep") or run_id,
                    seed=seed if isinstance(seed, int) else None,
                    status=meta["status"],
                    diverged=diverged,
                    unit=unit,
                    values=[_sig(v) for v in values],
                    final=_sig(finite[-1]) if finite else None,
                )
            )
        groups: list[CompareGroup] = []
        for group_id in dict.fromkeys(c.group_id for c in curves):
            members = [c for c in curves if c.group_id == group_id]
            first = min(c.unit[0] for c in members)
            # Align by epoch: position i is epoch first + i (a run starting later is padded).
            aligned = [[None] * (c.unit[0] - first) + list(c.values) for c in members]
            bands = curve_bands(aligned, [c.diverged for c in members])
            finals = [math.inf if c.diverged or c.final is None else c.final for c in members]
            summary = summarise(finals)
            groups.append(
                CompareGroup(
                    group_id=group_id,
                    run_ids=[c.run_id for c in members],
                    unit=list(range(first, first + len(bands.median))),
                    median=[_sig_finite(v) for v in bands.median],
                    q1=[_sig_finite(v) for v in bands.q1],
                    q3=[_sig_finite(v) for v in bands.q3],
                    n_present=bands.n_present,
                    n_finite=bands.n_finite,
                    final_median=_sig_finite(summary.median),
                    final_q1=_sig_finite(summary.q1),
                    final_q3=_sig_finite(summary.q3),
                    n_diverged=sum(c.diverged for c in members),
                )
            )
        return CompareResponse(metric=metric, groups=groups, runs=curves, skipped=skipped)

    def compare_methods(
        self,
        run_ids: Sequence[str],
        metric: str,
        budget: str,
        selection: str,
        schedule: str = "all",
        group_by: str = "sweep",
        reference: str | None = None,
        stages: str = "both",
    ) -> MethodCompareResponse:
        """Runs of any method side by side on the Driving Exam (task 8.1, ADR-069): the table at
        each run's ``selection`` checkpoint, the step-hold curves of ``metric`` on ``budget`` and
        the native panels (``experiment/compare.py``). ``KeyError`` for a malformed or unknown run
        id, ``ValueError`` in plain words otherwise (no run with exam cards, mixed exam versions).
        Runs without exam cards are listed in ``skipped``."""
        if not run_ids:
            raise ValueError("no runs asked for")
        series, skipped = [], []
        for run_id in dict.fromkeys(run_ids):  # keep the order, drop repeats
            s = run_series(self.store(run_id), read=self._card, datasets_dir=self.datasets_dir)
            if s is None:
                skipped.append(run_id)
            else:
                series.append(s)
        if not series:
            raise ValueError("none of these runs has an exam card (toy runs take no exam)")
        result = compare_series(
            series, metric, budget, selection, schedule, group_by, reference, stages
        )

        groups = []
        for g in result.groups:
            curve = g.curve
            groups.append(
                MethodCompareGroup(
                    group_id=g.group_id,
                    method=g.method,
                    baseline=g.baseline,
                    run_ids=g.run_ids,
                    seeds=g.seeds,
                    units=g.units,
                    seed_values=[_sig(e[metric]) for e in g.seed_exam],  # type: ignore[misc]
                    table=ExamTable(**{k: _stat(v) for k, v in g.table.items()}),
                    final_budget=[_sig(v) for v in g.final_budget],  # type: ignore[misc]
                    curve_x=[] if curve is None else [_sig(v) for v in curve.x],  # type: ignore[misc]
                    curve_median=[] if curve is None else [_sig(v) for v in curve.median],  # type: ignore[misc]
                    curve_q1=[] if curve is None else [_sig(v) for v in curve.q1],  # type: ignore[misc]
                    curve_q3=[] if curve is None else [_sig(v) for v in curve.q3],  # type: ignore[misc]
                    flat=False if curve is None else curve.flat,
                    budget=_budget_table(g.budget),
                    chances=list(g.chances or []),
                    study=g.study,
                    ci=ExamIntervals(
                        **{
                            k: ExamInterval(low=_sig(lo), high=_sig(hi))  # type: ignore[arg-type]
                            for k, (lo, hi) in (g.ci or {}).items()
                        }
                    ),
                    noisy_units=list(g.noisy_units or [None] * len(g.run_ids)),
                    noisy_table=(
                        None
                        if g.noisy_table is None
                        else ExamTable(**{k: _stat(v) for k, v in g.noisy_table.items()})
                    ),
                )
            )
        panels = [
            NativePanel(
                method=p.method,
                metric=p.metric,
                objective=p.objective,  # type: ignore[arg-type]
                formula=p.formula,
                groups=[
                    NativeGroup(
                        group_id=b.group_id,
                        run_ids=b.run_ids,
                        unit=b.unit,
                        median=[_sig_finite(v) for v in b.median],
                        q1=[_sig_finite(v) for v in b.q1],
                        q3=[_sig_finite(v) for v in b.q3],
                        n_present=b.n_present,
                        n_finite=b.n_finite,
                        n_diverged=b.n_diverged,
                    )
                    for b in p.groups
                ],
            )
            for p in result.panels
        ]
        return MethodCompareResponse(
            metric=result.metric,  # type: ignore[arg-type]
            budget=result.budget,  # type: ignore[arg-type]
            selection=result.selection,  # type: ignore[arg-type]
            schedule=result.schedule,  # type: ignore[arg-type]
            group_by=result.group_by,  # type: ignore[arg-type]
            stages=result.stages,  # type: ignore[arg-type]
            reference=result.reference,
            differences=[
                GroupDifference(
                    group_id=d.group_id,
                    estimate=_sig(d.estimate),  # type: ignore[arg-type]
                    low=_sig(d.low),  # type: ignore[arg-type]
                    high=_sig(d.high),  # type: ignore[arg-type]
                    clear=d.clear,
                )
                for d in result.differences or []
            ],
            exam_version=result.exam_version,
            groups=groups,
            panels=panels,
            skipped=skipped,
        )
