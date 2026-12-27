"""Guards for the final report (task 12.5, ADR-096): every table number is the value at its recorded
place in a results file, the scorecard reads S11's normal network and the same networks in S12, the
report's tables and quotes agree with the numbers, and the numbers file is current."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
STUDIES = ROOT / "docs" / "studies"


@pytest.fixture(scope="module")
def final():
    path = ROOT / "scripts" / "final_report.py"
    spec = importlib.util.spec_from_file_location("final_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def results(final):
    return final.load_results()


@pytest.fixture(scope="module")
def made(final, results):
    return final.build(results)


@pytest.fixture(scope="module")
def report() -> str:
    return (STUDIES / "FINAL.md").read_text(encoding="utf-8")


def _row(made, method):
    return next(r for r in made["scorecard"]["rows"] if r["method"] == method)


# ── formatting worked examples ──────────────────────────────────────────────────────────────────


def test_formats(final):
    assert final.fmt_experience(39338.0) == "39,338"
    assert final.fmt_experience(4262289.5) == "4.26 M"
    assert final.fmt_experience(None) == "never"
    assert final.fmt_progress(0.4600614) == "0.46"
    assert final.fmt_progress(-0.0283) == "−0.03"
    assert final.fmt_progress(None) == "–"
    assert [final.ramp_step(v) for v in (0.0, 0.5, 0.94, 1.0)] == [0, 6, 12, 12]


def test_read_follows_a_dotted_path(final):
    fake = {"a.json": {"arms": {"x": {"Q": {"median": 0.5}}}, "list": [1, 2]}}
    assert final.read(fake, "a.json", "arms.x.Q.median") == 0.5
    assert final.read(fake, "a.json", "list.1") == 2
    with pytest.raises(KeyError, match="arms.y"):
        final.read(fake, "a.json", "arms.y.Q")


# ── the scorecard ───────────────────────────────────────────────────────────────────────────────


def test_scorecard_has_nine_methods_and_three_fixed_drivers(final, made):
    methods = [r["method"] for r in made["scorecard"]["rows"]]
    assert methods == [*final.METHODS, *final.BASELINES]
    assert len(final.METHODS) == 9
    assert made["scorecard"]["seeds"] == list(range(20, 30))
    assert "S11" in made["scorecard"]["networks_from"]


def test_scorecard_reads_s11_normal_network(final, made, results):
    """Every S11 cell of a method is that method's *normal* network, read independently here."""
    s11 = json.loads((STUDIES / "S11_results.json").read_text(encoding="utf-8"))
    for m in final.METHODS:
        cells = _row(made, m)["cells"]
        for key in ("Q_gentle", "Q_tight", "X"):
            assert cells[key]["path"].startswith(f"arms.{m}.normal."), (m, key)
            assert cells[key]["value"] == s11["arms"][m]["normal"][key]["median"], (m, key)
        assert cells["T"]["value"] == s11["arms"][m]["normal"]["finish_all_training_starts"]
    # the fast network differs for imitation, so reading it would change the table
    assert (
        s11["arms"]["imitation"]["fast"]["Q_tight"]["median"]
        != (_row(made, "imitation")["cells"]["Q_tight"]["value"])
    )


def test_scorecard_reads_the_same_networks_in_s12(final, made):
    """S12 counts exactly the networks that finish the unchanged loop in S11, method by method."""
    s12 = json.loads((STUDIES / "S12_results.json").read_text(encoding="utf-8"))
    for m in final.METHODS:
        cells = _row(made, m)["cells"]
        assert cells["n_S12"]["value"] == cells["T"]["value"], m
        for key in ("R_noise", "R_grip", "R_drag", "R_brakes", "R_starts", "B"):
            assert cells[key]["file"] == "S12_results.json"
            assert cells[key]["value"] == s12["arms"][m][key]["median"], (m, key)
    expert = _row(made, "scripted_expert")["cells"]
    assert expert["R_grip"]["path"].startswith("baselines.expert_not_told.")
    assert expert["B"]["value"] is None


def test_every_cell_belongs_to_its_row(final, made):
    for row in made["scorecard"]["rows"]:
        own = {row["method"], final.S12_BASELINE.get(row["method"], row["method"])}
        for key, cell in row["cells"].items():
            if cell["path"] is not None:
                assert cell["path"].split(".")[1] in own, (row["method"], key, cell["path"])


def test_every_number_is_at_its_recorded_place(final, made, results):
    cells = [c for r in made["scorecard"]["rows"] for c in r["cells"].values()]
    rows = [row for block in made["cost"] for row in block["rows"]]
    cells += [row[k] for row in rows for k in ("median", "seeds_there")]
    checked = 0
    for cell in cells:
        if cell["path"] is not None:
            assert final.read(results, cell["file"], cell["path"]) == cell["value"]
            checked += 1
    assert checked > 100


# ── the cost table ──────────────────────────────────────────────────────────────────────────────


def test_cost_blocks_carry_their_study(final, made):
    rendered = final.cost_markdown(made).splitlines()[2:]
    starts = [line for line in rendered if not line.startswith("|  |")]
    assert len(starts) == len(made["cost"])
    for block, line in zip(made["cost"], starts, strict=True):
        assert block["seeds"] and block["budget"] and block["measure"]
        assert line.startswith(f"| [{block['study']}]({block['study']}.md) | {block['seeds']} |")
        assert block["file"] == f"{block['study']}_results.json"


def test_cost_worked_example(made):
    """S7's numbers: imitation 39,338 frames, the GA a median 6.65 M car-steps, 9 seeds lapping."""
    s7 = next(b for b in made["cost"] if b["study"] == "S7")
    rows = {r["method"]: r for r in s7["rows"]}
    assert rows["imitation"]["median"]["value"] == 39338
    assert rows["ga"]["median"]["value"] == 6646283
    assert rows["ga"]["seeds_there"]["value"] == 9
    assert round(39338 / 6646283, 4) == 0.0059


# ── the report ──────────────────────────────────────────────────────────────────────────────────


def test_numbers_file_is_current_and_builds_are_identical(final, results):
    first = final.numbers_text(final.build(results))
    second = final.numbers_text(final.build(final.load_results()))
    assert first == second
    assert (STUDIES / "FINAL_numbers.json").read_text(encoding="utf-8") == first


def test_report_agrees_with_the_numbers(final, made, report):
    assert final.problems(report, made) == []


def test_a_changed_table_number_is_caught(final, made, report):
    table = final.table_in_report(report, "scorecard")
    changed = report.replace(table, table.replace("| 0.46 |", "| 0.47 |", 1))
    assert changed != report
    assert "the scorecard table differs from the numbers file" in final.problems(changed, made)


def test_an_unsourced_number_is_caught(final, made, report):
    found = final.problems(report + "\nA new result of 0.4242.\n", made)
    assert any(p.startswith("FINAL.md quotes 0.4242 without a registered source") for p in found)


def test_a_quote_its_study_does_not_say_is_caught(final, made, report):
    wrong = copy.deepcopy(made)
    quote = next(q for q in wrong["quotes"] if q["value"] == "2,000")
    quote["excerpt"] = quote["excerpt"].replace("2,000", "3,000")
    found = final.problems(report, wrong)
    assert any("does not say" in p for p in found)


def test_a_dead_link_is_caught(final, made, report):
    assert "dead link: S99.md" in final.problems(report + "\nSee [S99](S99.md).\n", made)
    # a wrong capital is a dead link on GitHub, even where Windows finds the file
    assert "dead link: S8B.md" in final.problems(report + "\nSee [S8b](S8B.md).\n", made)
    assert final.exists_exactly(STUDIES, "../EXPERIMENT_PROTOCOL.md")
    assert not final.exists_exactly(STUDIES, "../experiment_protocol.md")


def test_every_quote_is_in_its_study_and_at_its_place_in_the_report(final, made, report):
    prose = final.prose_of(report)
    for quote in made["quotes"]:
        study = (STUDIES / f"{quote['study']}.md").read_text(encoding="utf-8")
        assert quote["excerpt"] in study, quote
        assert all(n in quote["excerpt"] for n in final.numbers_in(quote["value"])), quote
        assert prose.count(quote["place"]) == 1 and quote["value"] in quote["place"], quote


# ── counts, and each number at its place (limitation L12.11) ───────────────────────────────────


def test_numbers_are_counts_and_decimals(final):
    found = [m.group() for m in final.NUMBER.finditer(
        "79 of 90 finished; over 79 networks in 20 of 20 runs; 10 seeds, 0.56 and 39,338 frames"
    )]  # fmt: skip
    assert found == ["79 of 90", "79 networks", "20 of 20", "10 seeds", "0.56", "39,338"]
    assert final.numbers_in("79 of 90") == ["79", "90"] and final.numbers_in("0.56") == ["0.56"]


def test_a_changed_count_is_caught(final, made, report):
    changed = report.replace("79 of 90 finished", "78 of 90 finished", 1)
    assert changed != report
    found = final.problems(changed, made)
    assert any(p.startswith("FINAL.md quotes 78 of 90 without a registered source") for p in found)
    assert any("place of '79 of 90' 0 times" in p for p in found)


def test_a_registered_value_in_another_sentence_is_caught(final, made, report):
    found = final.problems(report + "\nAnother study finished 0.56 of the starts.\n", made)
    assert any(p.startswith("FINAL.md quotes 0.56 at a place not registered for it") for p in found)
    assert len(found) == 1  # both registered 0.56s are still at their places


def test_a_place_must_be_in_the_report_once_and_hold_its_value(final, made, report):
    twice = report + "\nAgain: Imitation needed 39,338 frames\n"
    assert any("place of '39,338' 2 times" in p for p in final.problems(twice, made))
    wrong = copy.deepcopy(made)
    quote = next(q for q in wrong["quotes"] if q["value"] == "1.76")
    quote["place"] = "the GA's steps"
    found = final.problems(report, wrong)
    assert "the place of '1.76' does not hold it: \"the GA's steps\"" in found
    assert any(p.startswith("FINAL.md quotes 1.76 at a place not registered for it") for p in found)


def test_a_place_reads_across_line_breaks(final):
    assert (
        final.prose_of("ES needs 1.76\n   times the GA's steps")
        == "ES needs 1.76 times the GA's steps"
    )


def test_check_command_passes(final):
    assert final.main(["--check"]) == 0
