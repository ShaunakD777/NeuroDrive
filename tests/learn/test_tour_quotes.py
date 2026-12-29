"""Guards for the guided tour's numbers (limitation L12.12): every number of the stop texts in
``web/src/tour/stops.ts`` is registered in ``web/src/tour/quotes.json`` with the sentence that
states it and its place, checked by the final report's quote rule (``scripts/final_report.py``)."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def final():
    path = ROOT / "scripts" / "final_report.py"
    spec = importlib.util.spec_from_file_location("final_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def stops(final) -> str:
    return final.TOUR_STOPS.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def registry(final) -> dict:
    return json.loads(final.TOUR_QUOTES.read_text(encoding="utf-8"))


def test_the_tour_agrees_with_its_sources(final, stops, registry):
    assert final.tour_problems(stops, registry) == []


def test_the_text_is_read_from_every_stop(final, stops):
    prose = final.tour_prose(stops)
    # a title, a paragraph, a "Look at" and a "Try" of the first and the last stop
    for words in (
        "Three views, one question",
        "NeuroDrive asks one question",
        "The three tabs at the top are the three views.",
        "Each Next sets the screen up for you",
        "Same exam, different feedback",
        "That is the end of the tour;",
    ):
        assert words in prose, words
    # an escaped quote inside a string is read as a quote
    assert 'Set "Start shift sideways" to 2 m' in prose
    # ids, run ids and commands are not text
    assert "train_loop_01" not in prose and "uv run" not in prose and "s7-ga-s10" not in prose


def test_the_tour_reads_every_number_but_study_names(final):
    text = (
        "Study S1's neuron: weights −12 and +12, 108 settings, 39,338 steps, 0.70 and 6.65 M; "
        "type s7, S5b"
    )
    found = [m.group() for m in final.TOUR_NUMBER.finditer(text)]
    assert found == ["12", "12", "108", "39,338", "0.70", "6.65"]


def test_a_planted_wrong_number_is_caught(final, stops, registry):
    planted = stops.replace("on 39,338 car-steps", "on 39,383 car-steps", 1)
    assert planted != stops
    found = final.tour_problems(planted, registry)
    assert any(p.startswith("the tour quotes 39,383 without a registered source") for p in found)
    assert any("place of '39,338' 0 times" in p for p in found)


def test_a_new_unsourced_number_is_caught(final, stops, registry):
    planted = stops.replace("Some crawl, some turn in circles", "Some crawl, 3 turn in circles", 1)
    assert planted != stops
    found = final.tour_problems(planted, registry)
    assert len(found) == 1
    assert found[0].startswith("the tour quotes 3 without a registered source")


def test_a_registered_value_in_another_sentence_is_caught(final, stops, registry):
    planted = stops.replace(
        "Some crawl, some turn in circles", "Some crawl, 0.70 of them turn in circles", 1
    )
    found = final.tour_problems(planted, registry)
    assert len(found) == 1
    assert found[0].startswith("the tour quotes 0.70 at a place not registered for it")


def test_a_quote_its_source_does_not_say_is_caught(final, stops, registry):
    wrong = copy.deepcopy(registry)
    quote = next(q for q in wrong["quotes"] if q["value"] == "6.65")
    quote["excerpt"] = quote["excerpt"].replace("6.65", "6.56")
    found = final.tour_problems(stops, wrong)
    assert "docs/studies/S7.md does not say: '| GA | **6.56 M** (9/10)'" in found
    assert "the tour's excerpt for '6.65' does not hold it" in found
    assert len(found) == 2


def test_a_missing_source_is_caught(final, stops, registry):
    wrong = copy.deepcopy(registry)
    next(q for q in wrong["quotes"] if q["value"] == "108")["source"] = "docs/studies/S99.md"
    found = final.tour_problems(stops, wrong)
    assert found == ["the tour's source docs/studies/S99.md does not exist"]


def test_a_setting_is_a_place_without_a_source(final, stops, registry):
    wrong = copy.deepcopy(registry)
    wrong["settings"] = [s for s in wrong["settings"] if s["value"] != "2"]
    found = final.tour_problems(stops, wrong)
    assert len(found) == 2  # both "2 m" of the imitation stop's "Try"
    assert all(p.startswith("the tour quotes 2 at a place not registered for it") for p in found)


def test_a_string_under_an_unknown_key_stops_the_check(final, stops):
    before = 'tryIt: "Click another car'
    planted = stops.replace(before, 'note: "Lap 9 of 9.",\n    ' + before, 1)
    assert planted != stops
    with pytest.raises(ValueError, match="unknown key 'note'"):
        final.tour_prose(planted)


def test_every_quote_is_in_its_source_and_every_place_in_the_tour_once(final, stops, registry):
    prose = final.tour_prose(stops)
    for quote in registry["quotes"]:
        assert quote["excerpt"] in (ROOT / quote["source"]).read_text(encoding="utf-8"), quote
        assert prose.count(quote["place"]) == 1, quote
    for setting in registry["settings"]:
        assert prose.count(setting["place"]) == 1, setting
