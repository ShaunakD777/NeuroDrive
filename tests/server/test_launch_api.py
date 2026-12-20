"""Tests for launching runs from the app and following them (task 5.8, ADR-041, api v1.13).

These start real training processes (``python -m neurodrive train``), exactly as the server does
for the browser, and compare their run folders with runs trained directly.
"""

import json
import shutil
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from neurodrive.env.track import Track
from neurodrive.experiment.config import load_config
from neurodrive.experiment.db import check
from neurodrive.experiment.runner import train_random_search_run, train_toy_run
from neurodrive.experiment.store import STOP_FILE, RunStore
from neurodrive.learn.supervised.demos import dataset_sha256, record_expert, save_dataset
from neurodrive.server.app import create_app
from neurodrive.server.runs_watch import Launcher

CONFIGS = Path(__file__).resolve().parents[2] / "configs"

# A small random search: 3 candidates per unit, 2 units, exams on (each checkpoint is examined).
SMALL_SEARCH = """\
method: random_search
seed: 0
tag: small
search:
  candidates_per_unit: 3
budget:
  units: 2
"""


@pytest.fixture
def configs(tmp_path) -> Path:
    folder = tmp_path / "configs"
    folder.mkdir()
    shutil.copy(CONFIGS / "toy_xor.yaml", folder / "toy_xor.yaml")
    (folder / "small_search.yaml").write_text(SMALL_SEARCH, encoding="utf-8")
    (folder / "broken.yaml").write_text("method: toy\n", encoding="utf-8")  # not listed
    return folder


@pytest.fixture
def runs(tmp_path) -> Path:
    return tmp_path / "runs"


def within(seconds: float, body) -> None:
    """Run ``body`` in a thread and fail (instead of hanging) if it takes longer than ``seconds``:
    a socket test that waits for a message that never comes would otherwise wait forever."""
    errors: list[BaseException] = []

    def target() -> None:
        try:
            body()
        except BaseException as exc:  # handed to the test below
            errors.append(exc)

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(seconds)
    assert not worker.is_alive(), f"did not finish within {seconds} s"
    if errors:
        raise errors[0]


def wait_until(condition, seconds: float = 120.0, what: str = "condition") -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.1)


def finished(store: RunStore) -> bool:
    return store.read_meta()["status"] != "running"


def same_folder(a: RunStore, b: RunStore) -> None:
    """Same config, metrics (apart from wall-clock seconds), checkpoints and exam cards."""

    def metrics(store):
        return [{k: v for k, v in m.items() if k != "wall_clock_s"} for m in store.read_metrics()]

    assert a.read_config() == b.read_config()
    assert metrics(a) == metrics(b) and len(metrics(a)) > 0
    assert a.checkpoint_units() == b.checkpoint_units()
    for unit in a.checkpoint_units():
        assert a.load_checkpoint(unit).equals(b.load_checkpoint(unit))
    assert a.exam_units() == b.exam_units()
    for unit in a.exam_units():
        card_a, card_b = a.load_exam(unit).to_dict(), b.load_exam(unit).to_dict()
        assert card_a.pop("policy")["unit"] == card_b.pop("policy")["unit"] == unit
        assert card_a == card_b


def launch(client: TestClient, **body) -> RunStore:
    answer = client.post("/api/runs", json=body)
    assert answer.status_code == 200, answer.text
    return RunStore.open(client.app_runs_dir / answer.json()["run_id"])


@pytest.fixture
def client(runs, configs):
    launcher = Launcher(runs, configs)
    with TestClient(create_app(runs_dir=runs, launcher=launcher)) as test_client:
        test_client.app_runs_dir, test_client.launcher = runs, launcher
        yield test_client


# ── what may be launched ───────────────────────────────────────────────────────────────────────


def test_configs_lists_the_training_configs_only(client):
    answer = client.get("/api/configs").json()["configs"]
    assert [c["name"] for c in answer] == ["small_search.yaml", "toy_xor.yaml"]  # not broken
    search, xor = answer
    assert search["method"] == "random_search" and search["length_field"] == "units"
    assert search["length"] == 2 and search["task"] is None
    assert (xor["method"], xor["task"], xor["length_field"], xor["length"]) == (
        "toy",
        "xor",
        "epochs",
        3000,
    )


def test_configs_lists_the_imitation_config(configs, runs):
    # api v1.17 (task 6.3): the listing reads an imitation config instead of failing on it.
    shutil.copy(CONFIGS / "imitation.yaml", configs / "imitation.yaml")
    with TestClient(create_app(runs_dir=runs, configs_dir=configs)) as client:
        answer = client.get("/api/configs").json()["configs"]
    (imitation,) = [c for c in answer if c["name"] == "imitation.yaml"]
    assert (imitation["method"], imitation["task"]) == ("imitation", None)
    assert (imitation["length_field"], imitation["length"]) == ("epochs", 100)


def test_configs_lists_the_dagger_config(configs, runs):
    # api v1.19 (task 6.6): a DAgger config is listed; its units are its rounds.
    shutil.copy(CONFIGS / "dagger.yaml", configs / "dagger.yaml")
    with TestClient(create_app(runs_dir=runs, configs_dir=configs)) as client:
        answer = client.get("/api/configs").json()["configs"]
    (dagger,) = [c for c in answer if c["name"] == "dagger.yaml"]
    assert (dagger["method"], dagger["task"]) == ("dagger", None)
    assert (dagger["length_field"], dagger["length"]) == ("units", 10)


def test_configs_lists_the_ga_config(configs, runs):
    # api v1.21 (task 7.5): a GA config is listed; its units are its generations.
    shutil.copy(CONFIGS / "ga.yaml", configs / "ga.yaml")
    with TestClient(create_app(runs_dir=runs, configs_dir=configs)) as client:
        answer = client.get("/api/configs").json()["configs"]
    (ga,) = [c for c in answer if c["name"] == "ga.yaml"]
    assert (ga["method"], ga["task"], ga["seed"]) == ("ga", None, 0)
    assert (ga["length_field"], ga["length"]) == ("units", 100)


def test_configs_lists_the_es_config(configs, runs):
    # api v1.29 (task 9A.2): an ES config is listed; its units are its generations.
    shutil.copy(CONFIGS / "es.yaml", configs / "es.yaml")
    with TestClient(create_app(runs_dir=runs, configs_dir=configs)) as client:
        answer = client.get("/api/configs").json()["configs"]
    (es,) = [c for c in answer if c["name"] == "es.yaml"]
    assert (es["method"], es["task"], es["seed"]) == ("es", None, 0)
    assert (es["length_field"], es["length"]) == ("units", 100)


def test_configs_lists_the_neat_config(configs, runs):
    # api v1.30 (task 9B.4a): a NEAT config is listed; its units are its generations.
    shutil.copy(CONFIGS / "neat.yaml", configs / "neat.yaml")
    with TestClient(create_app(runs_dir=runs, configs_dir=configs)) as client:
        answer = client.get("/api/configs").json()["configs"]
    (neat,) = [c for c in answer if c["name"] == "neat.yaml"]
    assert (neat["method"], neat["task"], neat["seed"]) == ("neat", None, 0)
    assert (neat["length_field"], neat["length"]) == ("units", 100)


def test_configs_lists_the_rl_configs(configs, runs):
    # api v1.32 (task 10.7b): REINFORCE, actor-critic and PPO configs are listed; their units
    # are policy updates.
    for name in ("reinforce", "actor_critic", "ppo"):
        shutil.copy(CONFIGS / f"{name}.yaml", configs / f"{name}.yaml")
    with TestClient(create_app(runs_dir=runs, configs_dir=configs)) as client:
        answer = client.get("/api/configs").json()["configs"]
    listed = {c["name"]: c for c in answer}
    for name in ("reinforce", "actor_critic", "ppo"):
        rl = listed[f"{name}.yaml"]
        assert (rl["method"], rl["task"], rl["seed"]) == (name, None, 0)
        assert (rl["length_field"], rl["length"]) == ("units", 300)


def test_bad_launches_are_refused_and_start_nothing(client, runs):
    cases = [
        ({"config": "missing.yaml"}, "unknown config"),
        ({"config": "broken.yaml"}, "unknown config"),
        ({"config": "../configs/toy_xor.yaml"}, "unknown config"),
        ({"config": "small_search.yaml", "epochs": 5}, "--epochs is for toy and imitation configs"),
        (
            {"config": "toy_xor.yaml", "units": 5},
            "--units is for random_search, ga, es, neat, reinforce, actor_critic, ppo and dagger",
        ),
        ({"config": "toy_xor.yaml", "seed": -1}, "seed"),
        ({"config": "toy_xor.yaml", "tag": "a b"}, "tag"),
        ({"config": "toy_xor.yaml", "seeds": "4-1"}, "the end is before the start"),
        ({"config": "toy_xor.yaml", "seeds": "x"}, "use e.g. 0-4"),
        ({"config": "toy_xor.yaml", "seed": 1, "seeds": "0-1"}, "not both"),
    ]
    for body, message in cases:
        answer = client.post("/api/runs", json=body)
        assert answer.status_code == 422 and message in answer.text, (body, answer.text)
    wrong_field = client.post("/api/runs", json={"config": "toy_xor.yaml", "lr": 1})
    assert wrong_field.status_code == 422
    assert not runs.exists() or not [p for p in runs.iterdir() if p.name != ".launches"]


# ── a launched run is the same run as one trained from the terminal ────────────────────────────


@pytest.mark.slow
def test_a_launched_toy_run_equals_a_run_trained_directly(client, configs, tmp_path):
    def body() -> None:
        store = launch(client, config="toy_xor.yaml", seed=3, epochs=200, tag="launch")
        assert store.path.name.endswith("-toy_xor-launch")
        wait_until(lambda: finished(store), what="the launched run")
        assert store.read_meta()["status"] == "completed"
        direct = train_toy_run(
            load_config(configs / "toy_xor.yaml", seed=3, epochs=200, tag="launch"),
            tmp_path / "direct",
        )
        same_folder(store, direct.store)
        log = next((client.app_runs_dir / ".launches").glob("*.log")).read_text()
        assert log.startswith("run folder: runs/")  # no absolute path (and no user name) in it
        assert "status: completed after 200 epochs" in log

    within(180, body)


@pytest.mark.slow
def test_a_launched_random_search_run_equals_one_trained_directly(client, configs, tmp_path):
    def body() -> None:
        store = launch(client, config="small_search.yaml", seed=4)
        wait_until(lambda: finished(store), what="the launched run")
        assert store.exam_units() == [0, 1, 2]  # every checkpoint examined
        direct = train_random_search_run(
            load_config(configs / "small_search.yaml", seed=4), tmp_path / "direct"
        )
        same_folder(store, direct.store)
        assert check(client.app_runs_dir) == []  # the launched process kept its mirror up to date

    within(300, body)


# ── /ws/runs ───────────────────────────────────────────────────────────────────────────────────


def receive(ws) -> dict:
    return json.loads(ws.receive_text())


@pytest.mark.slow
def test_ws_runs_streams_every_line_once_in_order(client):
    def body() -> None:
        with client.websocket_connect("/ws/runs") as ws:
            assert receive(ws)["type"] == "hello"
            store = launch(client, config="toy_xor.yaml", epochs=3000, tag="stream")
            run_id = store.path.name
            ws.send_text(json.dumps({"type": "watch", "run_id": run_id}))
            records: list[dict] = []
            replaces = increments = 0
            units: list[int] = []
            final = None
            while final is None:
                message = receive(ws)
                if message.get("run_id") != run_id:
                    continue
                if message["type"] == "metrics":
                    if message["replace"]:
                        replaces += 1
                        records = list(message["records"])
                    else:
                        increments += 1
                        records += message["records"]
                elif message["type"] == "checkpoint":
                    units = message["units"]
                elif message["type"] == "run_status" and message["exit_code"] is not None:
                    final = message
        assert final["status"] == "completed" and final["exit_code"] == 0 and final["launched"]
        assert final["units_done"] == 3000 and final["budget_units"] == 3000
        assert replaces == 1  # the history, once
        assert increments >= 2  # the rest arrived while training, in several pieces
        assert records == store.read_metrics()  # every line once, in order, nothing lost
        assert units == store.checkpoint_units()

    within(180, body)


@pytest.mark.slow
def test_ws_runs_sends_exam_cards_and_refuses_bad_commands(client, runs):
    def body() -> None:
        store = launch(client, config="small_search.yaml", seed=1)
        wait_until(lambda: finished(store), what="the launched run")
        with client.websocket_connect("/ws/runs") as ws:
            assert receive(ws)["type"] == "hello"
            first = receive(ws)  # a run launched by this server is listed on connect
            assert first["type"] == "run_status" and first["run_id"] == store.path.name
            ws.send_text(json.dumps({"type": "watch", "run_id": store.path.name}))
            history = [receive(ws) for _ in range(5)]
            assert [m["type"] for m in history] == [
                "metrics",
                "checkpoint",
                "exam_done",
                "exam_done",
                "exam_done",
            ]
            assert [m["unit"] for m in history[2:]] == [0, 1, 2]
            card = store.load_exam(2).to_dict()
            assert history[4]["training"]["completion_rate"] == card["training"]["completion_rate"]
            assert (
                history[4]["heldout"]["progress_frac_median"]
                == card["heldout"]["progress_frac_median"]
            )
            for text, problem in (
                ("not json", "Expecting value"),
                (json.dumps({"type": "play"}), "unknown command"),
                (json.dumps({"type": "watch", "run_id": "../x"}), "unknown run"),
                (json.dumps({"type": "watch", "run_id": 3}), "string"),
            ):
                ws.send_text(text)
                answer = receive(ws)
                while answer["type"] != "error":  # status news may come in between
                    answer = receive(ws)
                assert problem in answer["message"], answer

    within(300, body)


# ── the server's datasets folder (limitation L6.9) ─────────────────────────────────────────────


@pytest.fixture
def other_demos(tmp_path) -> Path:
    """A datasets folder of the server's own, beside the runs folder's parent, holding one small
    expert dataset whose tag ``only_here`` no other folder has."""
    folder = tmp_path / "elsewhere" / "demos"
    track = Track.from_json(CONFIGS.parent / "tracks" / "train_loop_01.json")
    demo = record_expert(
        track, start_fractions=(0.0, 0.5), lateral_offsets=(0.0,), random_starts=2, seed=0
    )
    save_dataset(demo, folder, tag="only_here")
    return folder


@pytest.mark.slow
def test_launched_runs_use_the_servers_datasets_folder(runs, configs, other_demos, tmp_path):
    """A clone, a DAgger run and a sweep launched from a server with its own datasets folder learn
    from the dataset that exists only there; DAgger saves its collected frames there too."""
    for name in ("imitation", "dagger"):
        text = (CONFIGS / f"{name}.yaml").read_text(encoding="utf-8")
        text = text.replace("dataset: expert-default", "dataset: expert-only_here")
        text = text.replace("exams: true", "exams: false")  # the exam is not what is tested here
        (configs / f"{name}.yaml").write_text(text, encoding="utf-8")
    (dataset,) = other_demos.iterdir()
    checksum = dataset_sha256(dataset)
    app = create_app(runs_dir=runs, configs_dir=configs, datasets_dir=other_demos)
    with TestClient(app) as client:
        client.app_runs_dir = runs
        (shown,) = client.get("/api/datasets").json()["datasets"]
        assert shown["dataset_id"] == dataset.name  # the page shows what the runs will use

        def body() -> None:
            clone = launch(client, config="imitation.yaml", epochs=1, tag="clone")
            sweep = launch(client, config="imitation.yaml", epochs=1, tag="sw", seeds="3")
            dagger = launch(client, config="dagger.yaml", units=2, tag="rounds")
            for store in (clone, sweep, dagger):
                wait_until(lambda store=store: finished(store), what=store.path.name)
                assert store.read_meta()["status"] == "completed"
                data = store.read_config()["data"]
                assert (data["dataset"], data["sha256"]) == (dataset.name, checksum)
            wait_until(lambda: "dagger_dataset" in dagger.read_meta(), 30, "the saved frames")
            collected = dagger.read_meta()["dagger_dataset"]
            assert {p.name for p in other_demos.iterdir()} == {dataset.name, collected}

        within(300, body)
    for log in (runs / ".launches").glob("*.log"):
        assert str(tmp_path) not in log.read_text(encoding="utf-8")  # no absolute path


def test_the_datasets_folder_is_named_from_the_runs_folders_parent(tmp_path, monkeypatch):
    def named(datasets: Path | None) -> str | None:
        return Launcher(tmp_path / "work" / "runs", tmp_path, datasets_dir=datasets).datasets_arg

    assert named(None) is None  # nd train then uses its own default
    assert named(tmp_path / "work" / "data" / "demos") == "data/demos"
    assert named(tmp_path / "work" / "other") == "other"
    assert named(tmp_path / "elsewhere" / "demos") == "../elsewhere/demos"
    monkeypatch.chdir(tmp_path)  # a relative folder is meant from where the server started
    assert named(Path("elsewhere")) == "../elsewhere"

    def other_drive(*_args):
        raise ValueError("path is on mount 'C:', start on mount 'D:'")

    monkeypatch.setattr("neurodrive.server.runs_watch.os.path.relpath", other_drive)
    assert named(tmp_path / "demos") == (tmp_path / "demos").resolve().as_posix()


# ── stopping ───────────────────────────────────────────────────────────────────────────────────


@pytest.mark.slow
def test_stop_ends_a_run_cleanly_after_its_current_unit(runs, configs):
    launcher = Launcher(runs, configs, max_active=1)
    with TestClient(create_app(runs_dir=runs, launcher=launcher)) as test_client:
        test_client.app_runs_dir = runs

        def body() -> None:
            store = launch(test_client, config="small_search.yaml", units=500, tag="long")
            busy = test_client.post("/api/runs", json={"config": "toy_xor.yaml", "epochs": 5})
            assert busy.status_code == 409 and "already training" in busy.text
            wait_until(lambda: len(store.read_metrics()) >= 1, what="the first unit")
            stopped = test_client.post(f"/api/runs/{store.path.name}/stop")
            assert stopped.status_code == 200 and stopped.json()["stop_requested"]
            wait_until(lambda: finished(store), what="the stopped run")
            meta = store.read_meta()
            assert (meta["status"], meta["stop_reason"]) == ("completed", "stopped")
            done = store.read_metrics()[-1]["unit"]
            assert done < 500
            assert store.checkpoint_units()[-1] == done and store.exam_units()[-1] == done
            assert not (store.path / STOP_FILE).exists()  # the request was answered and removed
            assert check(runs) == []  # the stopped run is a complete run in the mirror too
            again = test_client.post(f"/api/runs/{store.path.name}/stop")
            assert again.status_code == 409 and "already completed" in again.text
            wait_until(lambda: launcher.exit_codes()[store.path.name] is not None, 30, "exit")
            free = test_client.post("/api/runs", json={"config": "toy_xor.yaml", "epochs": 5})
            assert free.status_code == 200  # the slot is free again

        within(300, body)
        for bad in ("nope", "20261102-000000-walk-missing"):
            assert test_client.post(f"/api/runs/{bad}/stop").status_code == 404


# ── sweeps, and a restarted server (limitation L5.8, ADR-118, api v1.42) ───────────────────────


def statuses(client: TestClient) -> dict[str, dict]:
    """What a newly connected browser is told: the status of each listed run, by run id."""
    with client.websocket_connect("/ws/runs") as ws:
        assert receive(ws)["type"] == "hello"
        ws.send_text(json.dumps({"type": "watch", "run_id": "../x"}))  # its answer ends the list
        found = {}
        while (message := receive(ws))["type"] != "error":
            found[message["run_id"]] = message
    return found


@pytest.mark.slow
def test_a_launched_sweep_trains_each_seed_and_survives_a_restart(client, configs, runs, tmp_path):
    def body() -> None:
        first = launch(client, config="toy_xor.yaml", seeds="3-4", epochs=200, tag="sw")
        sweep = first.read_meta()["sweep"]
        wait_until(lambda: list(client.launcher.exit_codes().values())[0] == 0, 120)
        (a, b) = sorted(p for p in runs.iterdir() if p.name.startswith("2"))
        assert a == first.path and a.name.endswith("-sw-s3") and b.name.endswith("-sw-s4")
        for path, seed in ((a, 3), (b, 4)):
            config = load_config(configs / "toy_xor.yaml", seed=seed, epochs=200, tag=f"sw-s{seed}")
            direct = train_toy_run(config, tmp_path / f"direct{seed}")
            same_folder(RunStore.open(path), direct.store)
        told = statuses(client)
        assert set(told) == {a.name, b.name}  # both runs count as launched, not only the first
        assert all(m["launched"] and m["sweep"] == sweep for m in told.values())
        with TestClient(create_app(runs_dir=runs, configs_dir=configs)) as restarted:
            again = statuses(restarted)
        assert set(again) == {a.name, b.name}
        assert all(m["launched"] and m["status"] == "completed" for m in again.values())
        entry = json.loads((runs / ".launches" / "launches.jsonl").read_text())
        assert (entry["run_id"], entry["sweep"], entry["seeds"]) == (a.name, sweep, "3-4")
        assert str(tmp_path) not in json.dumps(entry)  # no absolute path in the log

    within(240, body)


@pytest.mark.slow
def test_a_restarted_server_sees_running_and_killed_runs_as_they_are(runs, configs):
    """Two runs launched by one server; a second server on the same folder finds one still
    training (it counts against the limit and can be stopped) and one killed from outside."""
    old = Launcher(runs, configs)
    with TestClient(create_app(runs_dir=runs, launcher=old)) as client:
        client.app_runs_dir = runs

        def start() -> None:
            for tag in ("kept", "killed"):
                launch(client, config="small_search.yaml", units=500, tag=tag)

        within(120, start)
    kept, killed = (next(runs.glob(f"2*-{tag}")).name for tag in ("kept", "killed"))
    new = Launcher(runs, configs, max_active=1)
    with TestClient(create_app(runs_dir=runs, launcher=new)) as client:

        def body() -> None:
            told = statuses(client)
            assert told[kept]["alive"] and told[killed]["alive"]
            old._launches[1].process.kill()  # from outside, as far as the new server knows
            wait_until(lambda: statuses(client)[killed]["alive"] is False, 30, "the kill")
            told = statuses(client)
            assert told[killed]["status"] == "running" and told[killed]["launched"]
            assert told[kept]["alive"] is True and told[kept]["launched"]
            refused = client.post(f"/api/runs/{killed}/stop")
            assert refused.status_code == 409 and "nd resume" in refused.text
            busy = client.post("/api/runs", json={"config": "toy_xor.yaml", "epochs": 5})
            assert busy.status_code == 409  # the remembered process fills the only place
            assert client.post(f"/api/runs/{kept}/stop").status_code == 200
            store = RunStore.open(runs / kept)
            wait_until(lambda: finished(store), what="the stopped run")
            assert store.read_meta()["stop_reason"] == "stopped"

        within(240, body)


@pytest.mark.slow
def test_stopping_a_run_of_a_sweep_ends_the_sweep(client, runs):
    def body() -> None:
        store = launch(client, config="small_search.yaml", seeds="0-2", units=500, tag="sw")
        wait_until(lambda: len(store.read_metrics()) >= 1, what="the first unit")
        assert client.post(f"/api/runs/{store.path.name}/stop").status_code == 200
        wait_until(lambda: list(client.launcher.exit_codes().values())[0] == 0, 120)
        assert len([p for p in runs.iterdir() if p.name.startswith("2")]) == 1
        log = next((runs / ".launches").glob("*.log")).read_text()
        assert "stopped on request; seeds not trained: 1, 2" in log

    within(240, body)


def test_only_the_latest_earlier_launches_are_listed_and_bad_lines_are_skipped(runs, configs):
    folder = runs / ".launches"
    folder.mkdir(parents=True)
    lines = [
        json.dumps({"run_id": f"r{i}", "sweep": None, "process": {"pid": 1}}) for i in range(30)
    ]
    (folder / "launches.jsonl").write_text("\n".join([*lines[:29], "{half", lines[29]]) + "\n")
    codes = Launcher(runs, configs).exit_codes()
    assert codes == {f"r{i}": None for i in range(10, 30)}


def test_a_process_that_does_not_start_in_time_is_reported(runs, configs):
    launcher = Launcher(runs, configs, launch_timeout_s=0.0)
    with TestClient(create_app(runs_dir=runs, launcher=launcher)) as test_client:
        answer = test_client.post("/api/runs", json={"config": "toy_xor.yaml", "epochs": 5})
    assert answer.status_code == 500 and "did not start within 0 s" in answer.text
