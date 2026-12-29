"""The numbers of the final report (task 12.5, ADR-096), read from the studies' results files.

Nothing is trained or driven. The script reads ``docs/studies/S*_results.json`` and builds:

* the **scorecard**: Study S11's normal network of every run (seeds 20-29, at most 10 M experience)
  on the generated roads, and Study S12's robustness of the same networks on the training loop,
  for the nine methods and the fixed drivers. These are the only numbers of the report that sit
  side by side in one table, because they come from the same networks (ADR-096 D3);
* the **cost table**: the experience each method needed for its first working driver, one block per
  study, each with its seeds and budget. Rows of different studies are never ranked;
* the **quotes**: every other decimal number and every count ("79 of 90") in ``FINAL.md``, each with
  the study report sentence it was taken from and its place in ``FINAL.md`` (limitation L12.11).

Every table number is written to ``docs/studies/FINAL_numbers.json`` with the file and key path it
was read from. ``FINAL.md`` holds the two tables between marker comments; ``--write-tables`` puts
the rendered tables there, ``--check`` compares them (and the quotes) and exits 1 on any difference.

Since limitation L12.12 ``--check`` also reads the guided tour's stop texts (``web/src/tour/
stops.ts``) by the same quote rule: every number there, whole numbers too, must lie at a place
registered in ``web/src/tour/quotes.json`` with the file and words that state it.

    uv run python scripts/final_report.py                 # numbers file
    uv run --with matplotlib python scripts/final_report.py --figures
    uv run python scripts/final_report.py --check
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
STUDIES_DIR = ROOT / "docs" / "studies"
NUMBERS_FILE = STUDIES_DIR / "FINAL_numbers.json"
REPORT_FILE = STUDIES_DIR / "FINAL.md"
FIGURES_DIR = STUDIES_DIR / "figures"

# The nine methods, grouped by the feedback they learn from (PROJECT_CONCEPT §3).
FEEDBACK: dict[str, tuple[str, ...]] = {
    "teacher label": ("imitation", "dagger"),
    "episode score": ("random_search", "ga", "es", "neat"),
    "step reward": ("reinforce", "actor_critic", "ppo"),
}
METHODS = tuple(m for group in FEEDBACK.values() for m in group)
NAMES = {
    "imitation": "imitation",
    "dagger": "DAgger",
    "random_search": "random search",
    "ga": "GA",
    "es": "ES",
    "neat": "NEAT",
    "reinforce": "REINFORCE",
    "actor_critic": "actor-critic",
    "ppo": "PPO",
    "hand_neuron": "hand-wired neuron",
    "scripted_expert": "scripted expert",
    "random_network": "random network",
    "ga_small": "GA, small network [7, 2]",
    "imitation_ppo": "imitation → PPO",
    "imitation_ga": "imitation → GA",
    "ga_ppo": "GA → PPO",
    "ga_student": "GA → student",
}
BASELINES = ("hand_neuron", "scripted_expert", "random_network")

S11 = "S11_results.json"
S12 = "S12_results.json"

# Scorecard columns: (key, heading, file, path pattern for a method, path pattern for a baseline).
# Q is S11's average progress on 20 roads of a band; R is S12's average progress over every size of
# one kind of change; B is how much the throttle drops when the network is told it is 3 m/s faster.
SCORE_COLUMNS: tuple[tuple[str, str, str, str, str | None], ...] = (
    ("T", "Finish all 10 training starts", S11, "arms.{m}.normal.finish_all_training_starts", None),
    ("X", "Experience X", S11, "arms.{m}.normal.X.median", None),
    ("Q_gentle", "New roads, familiar bends", S11, "arms.{m}.normal.Q_gentle.median",
     "baselines.{m}.Q_gentle.median"),
    ("Q_tight", "New roads, sharper bends", S11, "arms.{m}.normal.Q_tight.median",
     "baselines.{m}.Q_tight.median"),
    ("R_noise", "Noisy sensors", S12, "arms.{m}.R_noise.median", "baselines.{b}.R_noise.median"),
    ("R_grip", "Less grip", S12, "arms.{m}.R_grip.median", "baselines.{b}.R_grip.median"),
    ("R_drag", "Other drag", S12, "arms.{m}.R_drag.median", "baselines.{b}.R_drag.median"),
    ("R_brakes", "Weaker brakes", S12, "arms.{m}.R_brakes.median", "baselines.{b}.R_brakes.median"),
    ("R_starts", "Odd starts", S12, "arms.{m}.R_starts.median", "baselines.{b}.R_starts.median"),
    ("B", "Eases off B", S12, "arms.{m}.B.median", "baselines.{b}.B.median"),
    ("n_S12", "Networks in S12", S12, "arms.{m}.R_all.n", None),
)  # fmt: skip
# In S12 the fair expert is the one that is *not told* about the change: the networks are not told
# either. The told expert scores 1 everywhere by construction.
S12_BASELINE = {
    "hand_neuron": "hand_neuron",
    "scripted_expert": "expert_not_told",
    "random_network": "random_network",
}

# The cost of a first working driver, one block per study. Each row: (method, path of the median,
# path of the number of seeds that got there). "first lap" = the first examined checkpoint that
# finishes all 10 training starts; "30 s lap" = the first that does so with a lap of at most 30 s.
COST_BLOCKS: tuple[dict[str, Any], ...] = (
    {
        "study": "S7", "file": "S7_results.json", "seeds": "10–19", "measure": "first lap",
        "budget": "40 M car-steps; imitation 300 epochs, DAgger 10 rounds",
        "rows": [(m, f"arms.{m}.x_lap.median", f"arms.{m}.x_lap.seeds_lapping")
                 for m in ("imitation", "dagger", "random_search", "ga")],
    },
    {
        "study": "S8a", "file": "S8a_results.json", "seeds": "20–29", "measure": "first lap",
        "budget": "40 M car-steps",
        "rows": [(m, f"arms.{m}.e_lap.median", f"arms.{m}.e_lap.seeds_lapping")
                 for m in ("ga", "es")],
    },
    {
        "study": "S8b", "file": "S8b_results.json", "seeds": "20–29", "measure": "first lap",
        "budget": "40 M car-steps; its GA arm is S8a's runs",
        "rows": [(m, f"arms.{m}.e_lap.median", f"arms.{m}.e_lap.seeds_lapping")
                 for m in ("neat", "ga_small")],
    },
    {
        "study": "S9", "file": "S9_results.json", "seeds": "10–19", "measure": "first lap",
        "budget": "10 M car-steps",
        "rows": [("ppo", "arms.default.x_lap.median", "arms.default.x_lap.seeds")],
    },
    {
        "study": "S10", "file": "S10_results.json", "seeds": "20–29", "measure": "30 s lap",
        "budget": "10 M experience over both stages",
        "rows": [(m, f"arms.{m}.x30.median", f"arms.{m}.x30.seeds")
                 for m in ("ppo", "imitation_ppo", "ga_ppo", "imitation_ga", "imitation", "ga",
                           "ga_student")],
    },
)  # fmt: skip

# Every other number of FINAL.md's prose and small tables: each decimal and each count ("79 of 90",
# "79 networks"), with the study report that states it, the exact words there, and its place: a few
# words of FINAL.md around it (spaces and line breaks counted as one space). A value that stands in
# two places has two entries. ``--check`` and the tests require each excerpt to be in its study
# report, each place to occur exactly once in FINAL.md, and every number of FINAL.md's prose to lie
# inside a place registered for it (limitation L12.11).
QUOTES: tuple[tuple[str, str, str, str], ...] = (
    ("79 of 90", "S12", "the 79 of 90 networks that finish all 10 starts",
     "nearly every trained network looked the same: 79 of 90 finished"),
    ("39,338", "S7", "median X_lap: imitation 39,338", "Imitation needed 39,338 frames"),
    ("6.65", "S7", "GA 6.65 M", "The GA needed a median 6.65 M car-steps"),
    ("2,000", "S2a", "1 brain in 2,000 finished the loop", "1 in 2,000 finishes."),
    ("22.5", "S11", "Training went down to 22.5 m.", "against the training loop's 22.5 m."),
    ("0.20", "S12", "imitation network takes 0.20 off the throttle",
     "too fast: 0.20 and 0.30 against 0.01 to 0.07 for the rest"),
    ("0.30", "S12", "| **1.00** [1.00, 1.00] | 0.62 [0.56, 0.77] | 1.00 [0.84, 1.00] | 0.30 |",
     "too fast: 0.20 and 0.30 against 0.01 to 0.07 for the rest"),
    ("0.01", "S12", "| 0.76 [0.60, 0.86] | 1.00 [1.00, 1.00] | 0.01 |",
     "too fast: 0.20 and 0.30 against 0.01 to 0.07 for the rest"),
    ("0.07", "S12", "| **0.97** [0.83, 1.00] | 0.63 [0.21, 1.00] | 0.07 |",
     "too fast: 0.20 and 0.30 against 0.01 to 0.07 for the rest"),
    ("32.0", "S10", "The scripted expert laps in 32.0 s", "the scripted expert, laps in 32.0 s"),
    ("39,338", "S7", "median X_lap: imitation 39,338",
     "39,338 frames against 6.65 M car-steps is a ratio of 0.0059 (1/169)"),
    ("6.65", "S7", "GA 6.65 M",
     "39,338 frames against 6.65 M car-steps is a ratio of 0.0059 (1/169)"),
    ("0.0059", "S7", "Ratios 0.0059 (1/169)",
     "39,338 frames against 6.65 M car-steps is a ratio of 0.0059 (1/169)"),
    ("5.8", "S8b", "5.8× fewer", "NEAT laps 5.8× sooner than the GA, and"),
    ("1.76", "S8a", "1.76 times as many", "ES needs 1.76 times the GA's steps"),
    ("6.65", "S7", "GA 6.65 M", "The GA's 6.65 M and 4.26 M are both right."),
    ("4.26", "S8a", "after a median of 4.26 M steps", "The GA's 6.65 M and 4.26 M are both right."),
    ("1.00", "S11", "| new roads, familiar bends | **1.00** | 0.94 |",
     "It drove new roads best: 1.00 on familiar bends, 0.46 on sharper ones"),
    ("0.46", "S11", "| new roads, sharper bends | **0.46** |",
     "It drove new roads best: 1.00 on familiar bends, 0.46 on sharper ones"),
    ("0.10", "S5a", "collapsed to about 0.10 median progress",
     "fell to about 0.10, below the hand-wired neuron's 0.234."),
    ("0.234", "S5a", "below the hand-wired neuron's 0.234",
     "fell to about 0.10, below the hand-wired neuron's 0.234."),
    ("0.70", "S5b", "finish a median **0.70** of the recoverable shifted starts",
     "finished only 0.70 of starts the expert recovers from"),
    ("0.73", "S7", "d steer / d ray is +0.73 for the −30° ray but −0.56 for the −60° ray",
     "Two ray sensitivities, +0.73 and −0.56, mostly cancelled."),
    ("0.56", "S7", "d steer / d ray is +0.73 for the −30° ray but −0.56 for the −60° ray",
     "Two ray sensitivities, +0.73 and −0.56, mostly cancelled."),
    ("0.29", "S7", "Their largest |steer| is **0.29**",
     "The dataset's largest steering was 0.29, so"),
    ("5.8", "S8b", "5.8× fewer",
     "started from the minimal network and laps 5.8× sooner than the GA"),
    ("0.254", "S8a", "held-out P 0.254 against 0.147",
     "held-out progress 0.254 against 0.147 for the GA"),
    ("0.147", "S8a", "held-out P 0.254 against 0.147",
     "held-out progress 0.254 against 0.147 for the GA"),
    ("2.1", "S6", "2.1 s per lap", "Its advantage over random search was 2.1 s per lap"),
    ("0.02", "S11", "The wall 1.2 m away on the far-right ray (−60°) has a sensitivity of 0.02",
     "with a sensitivity of 0.02 for a wall 1.2 m away."),
    ("1.2", "S11", "The wall 1.2 m away on the far-right ray (−60°) has a sensitivity of 0.02",
     "with a sensitivity of 0.02 for a wall 1.2 m away."),
    ("0.02", "S12", "The GA's takes off 0.02.",
     "The GA's networks take only 0.02 off the throttle"),
    ("0.11", "S8b", "every arm ends at P ≈ 0.11",
     "Every arm ends at held-out progress of about 0.11, whatever its size"),
    ("28.0", "S10", "PPO is faster still (28.0 against 29.6 s)",
     "the fastest training laps in S10, 28.0 s,"),
    ("1.8", "S9", "about 1.8 m closer to the middle",
     "moved the car about 1.8 m closer to the middle"),
    ("6.9", "S9", "It expects 6.9 more reward on the last step before the crash.",
     "the critic expected 6.9 more reward on the last step"),
    ("0.33", "S11", "| 0.60 to 0.74 | 0.33 to 0.56 | 0.94 |",
     "the weakest group: 0.33 to 0.56 on familiar bends"),
    ("0.56", "S11", "| 0.60 to 0.74 | 0.33 to 0.56 | 0.94 |",
     "the weakest group: 0.33 to 0.56 on familiar bends"),
    ("20 of 20", "S10", "made it worse on unseen tracks in 20 of 20 runs",
     "made it worse on unseen tracks in 20 of 20 runs"),
    ("0.72", "S10", "handed networks with a median P of 0.72 and ended near the 0.13",
     "from a median of 0.72 to near the 0.13"),
    ("0.13", "S10", "handed networks with a median P of 0.72 and ended near the 0.13",
     "from a median of 0.72 to near the 0.13"),
    ("0.119", "S5c", "A wide clone scores 0.119 or 0.753", "One wide clone scores 0.119 or 0.753"),
    ("0.753", "S5c", "A wide clone scores 0.119 or 0.753", "One wide clone scores 0.119 or 0.753"),
    ("0.40", "S7", "For imitation by a wide margin (+0.40)",
     "Stopping at the first lap gained +0.40 for imitation and +0.09 for the GA"),
    ("0.09", "S7", "small but clear (+0.09)",
     "Stopping at the first lap gained +0.40 for imitation and +0.09 for the GA"),
    ("0.48", "S12", "(rank correlation +0.48)", "rank correlation +0.48 ([S12](S12.md))"),
    ("79 networks", "S12", "the 79 of 90 networks that finish all 10 starts",
     "It is a correlation over 79 networks"),
    ("1,000", "S2b", "1,000 times weaker at the first of 5 layers",
     "weakens the learning signal 1,000 times"),
    ("0.813", "S4", "median curve peaked at 0.813, against 0.354 for all ten",
     "a median peak of 0.813 against 0.354"),
    ("0.354", "S4", "median curve peaked at 0.813, against 0.354 for all ten",
     "a median peak of 0.813 against 0.354"),
)  # fmt: skip
# Numbers in FINAL.md that are not measurements: the task's own number.
NOT_MEASUREMENTS = ("12.5",)
DECIMAL = re.compile(r"\d+(?:,\d{3})+|\d+\.\d+")
# The numbers the check reads (limitation L12.11): counts "N of M" and "N seeds", "N runs", "N
# networks" outside an "N of M", then decimals and numbers with thousands commas, as DECIMAL.
COUNT = r"\d+(?:,\d{3})* of \d+(?:,\d{3})*|(?<!of )\b\d+ (?:seeds|runs|networks)\b"
NUMBER = re.compile(COUNT + "|" + DECIMAL.pattern)


# ── reading ─────────────────────────────────────────────────────────────────────────────────────


def load_results(studies_dir: Path = STUDIES_DIR) -> dict[str, Any]:
    """Every results file the report reads, by file name."""
    names = {S11, S12} | {block["file"] for block in COST_BLOCKS}
    return {
        name: json.loads((studies_dir / name).read_text(encoding="utf-8")) for name in sorted(names)
    }


def read(results: dict[str, Any], file: str, path: str) -> Any:
    """The value at a dotted key path of one results file (a KeyError names the path)."""
    value = results[file]
    for key in path.split("."):
        try:
            value = value[int(key)] if isinstance(value, list) else value[key]
        except (KeyError, IndexError, ValueError) as error:
            raise KeyError(f"{file}: {path} (at {key!r})") from error
    return value


def number(results: dict[str, Any], file: str, path: str | None) -> dict[str, Any]:
    """A number with its source; a cell the source does not have is value None, source None."""
    if path is None:
        return {"value": None, "file": None, "path": None}
    return {"value": read(results, file, path), "file": file, "path": path}


# ── the tables ──────────────────────────────────────────────────────────────────────────────────


def scorecard(results: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per method, then the fixed drivers; each cell a number with its source."""
    rows = []
    for m in METHODS + BASELINES:
        cells = {}
        for key, _, file, method_path, baseline_path in SCORE_COLUMNS:
            if m in METHODS:
                path = method_path.format(m=m)
            elif baseline_path is None or (key == "B" and m == "scripted_expert"):
                path = None  # the expert has no network to ask about its speed
            else:
                path = baseline_path.format(m=m, b=S12_BASELINE[m])
            cells[key] = number(results, file, path)
        feedback = next((f for f, group in FEEDBACK.items() if m in group), "fixed driver")
        rows.append({"method": m, "name": NAMES[m], "feedback": feedback, "cells": cells})
    return rows


def cost_table(results: dict[str, Any]) -> list[dict[str, Any]]:
    """One block per study; within a block one row per method."""
    blocks = []
    for block in COST_BLOCKS:
        rows = [
            {
                "method": m,
                "name": NAMES[m],
                "median": number(results, block["file"], median_path),
                "seeds_there": number(results, block["file"], seeds_path),
            }
            for m, median_path, seeds_path in block["rows"]
        ]
        head = {k: block[k] for k in ("study", "file", "seeds", "measure", "budget")}
        blocks.append({**head, "rows": rows})
    return blocks


def build(results: dict[str, Any]) -> dict[str, Any]:
    """Everything the numbers file holds."""
    return {
        "made_from": sorted(results),
        "scorecard": {
            "columns": [{"key": k, "heading": h} for k, h, *_ in SCORE_COLUMNS],
            "rows": scorecard(results),
            "seeds": read(results, S12, "design.seeds"),
            "networks_from": read(results, S12, "design.networks_from"),
        },
        "cost": cost_table(results),
        "quotes": [
            {"value": v, "study": s, "excerpt": e, "place": place} for v, s, e, place in QUOTES
        ],
    }


def numbers_text(made: dict[str, Any]) -> str:
    """The numbers file's exact text (sorted keys, so two builds give the same bytes)."""
    return json.dumps(made, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


# ── Markdown ────────────────────────────────────────────────────────────────────────────────────


def fmt_progress(value: float | None) -> str:
    """Average progress and the like: two decimals; a missing cell is a dash."""
    return "–" if value is None else f"{value:.2f}".replace("-", "−")


def fmt_experience(value: float | None) -> str:
    """Experience: exact below 100,000 (39,338), else millions with two decimals (4.26 M)."""
    if value is None:
        return "never"
    if value < 100_000:
        return f"{value:,.0f}"
    return f"{value / 1e6:.2f} M"


def scorecard_markdown(made: dict[str, Any]) -> str:
    """The scorecard as a Markdown table, methods first, the fixed drivers after."""
    head = (
        "| Method | Feedback | Finish the loop | Experience X | Familiar bends | Sharper bends | "
        "Noisy sensors | Less grip | Other drag | Weaker brakes | Odd starts | Eases off B |"
    )
    lines = [head, "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in made["scorecard"]["rows"]:
        c = {k: v["value"] for k, v in row["cells"].items()}
        if row["method"] in METHODS:
            finish = f"{c['T']}/10"
            if c["n_S12"] != c["T"]:
                raise ValueError(f"{row['method']}: S12 counts {c['n_S12']} networks, not {c['T']}")
            experience = fmt_experience(c["X"])
        else:
            finish, experience = "yes" if row["method"] != "random_network" else "no", "–"
        name = row["name"] + (" (not told)" if row["method"] == "scripted_expert" else "")
        cells = [name, row["feedback"], finish, experience]
        cells += [fmt_progress(c[k]) for k in ("Q_gentle", "Q_tight")]
        cells += [fmt_progress(c[k]) for k in ("R_noise", "R_grip", "R_drag", "R_brakes")]
        cells += [fmt_progress(c["R_starts"]), fmt_progress(c["B"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cost_markdown(made: dict[str, Any]) -> str:
    """The cost table as a Markdown table, one block of rows per study."""
    lines = [
        "| Study | Seeds | Budget | Working driver | Method | Experience (median) | Seeds that got there |",  # noqa: E501
        "|---|---|---|---|---|---|---|",
    ]
    for block in made["cost"]:
        head = [f"[{block['study']}]({block['study']}.md)", block["seeds"], block["budget"]]
        for i, row in enumerate(block["rows"]):
            first = head + [block["measure"]] if i == 0 else ["", "", "", ""]
            cells = [row["name"], fmt_experience(row["median"]["value"])]
            cells.append(f"{row['seeds_there']['value']}/10")
            lines.append("| " + " | ".join(first + cells) + " |")
    return "\n".join(lines)


TABLES = {"scorecard": scorecard_markdown, "cost": cost_markdown}


def _marker(name: str) -> re.Pattern[str]:
    return re.compile(
        rf"(<!-- final_report:{name} -->\n)(.*?)(\n<!-- /final_report:{name} -->)", re.DOTALL
    )


def table_in_report(text: str, name: str) -> str:
    """The table between a pair of markers in the report's text."""
    found = _marker(name).search(text)
    if found is None:
        raise ValueError(f"FINAL.md has no final_report:{name} markers")
    return found.group(2)


def with_tables(text: str, made: dict[str, Any]) -> str:
    """The report's text with every marked table replaced by the rendered one."""
    for name, render in TABLES.items():
        table_in_report(text, name)  # the markers must be there
        table = render(made)
        text = _marker(name).sub(lambda found: found.group(1) + table + found.group(3), text)  # noqa: B023
    return text


def problems(text: str, made: dict[str, Any], studies_dir: Path = STUDIES_DIR) -> list[str]:
    """Every way the report's text disagrees with the numbers: a table that differs from the
    rendered one, a quote missing from its study report, a number of the report's prose not at a
    place registered for it (limitation L12.11), a dead link."""
    found = []
    for name, render in TABLES.items():
        if table_in_report(text, name) != render(made):
            found.append(f"the {name} table differs from the numbers file")
    for quote in made["quotes"]:
        source = (studies_dir / f"{quote['study']}.md").read_text(encoding="utf-8")
        if quote["excerpt"] not in source:
            found.append(f"{quote['study']}.md does not say: {quote['excerpt']!r}")
        if not all(n in quote["excerpt"] for n in numbers_in(quote["value"])):
            found.append(f"the excerpt for {quote['value']!r} does not hold it")
    found += misplaced(prose_of(text), made["quotes"])
    for target in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text):
        if "://" not in target and not exists_exactly(studies_dir, target):
            found.append(f"dead link: {target}")
    return found


def prose_of(text: str) -> str:
    """The report without its two generated tables, every run of spaces and line breaks made one
    space, so a place can be quoted across FINAL.md's line wrapping."""
    text = re.sub(r"<!-- final_report:(\w+) -->.*?<!-- /final_report:\1 -->", "", text, flags=re.S)
    return re.sub(r"\s+", " ", text)


def numbers_in(value: str) -> list[str]:
    """The plain numbers of a quoted value: "0.56" -> ["0.56"], "79 of 90" -> ["79", "90"]."""
    return re.findall(r"\d+(?:[.,]\d+)*", value)


def misplaced(
    prose: str,
    quotes: list[dict[str, Any]],
    pattern: re.Pattern[str] = NUMBER,
    skip: tuple[str, ...] = NOT_MEASUREMENTS,
    name: str = "FINAL.md",
) -> list[str]:
    """Every number of ``prose`` that lies inside no place registered for its value, and every
    registered place that is not in ``prose`` exactly once or does not hold its value.

    A number is a match of ``pattern`` (for FINAL.md: a count or a decimal; for the tour,
    TOUR_NUMBER: every number), unless it is in ``skip``. It is covered when some quote of the same
    value names a place that occurs once in ``prose`` and spans it. Example: "0.56" is registered
    for "Two ray sensitivities, +0.73 and −0.56, mostly cancelled." A sentence elsewhere that
    says "0.56 of the starts" lies inside no place for 0.56, so it is reported, although 0.56 is
    registered; "78 of 90" where "79 of 90" was registered has no quote at all. ``name`` is the
    text's name in the messages."""
    found: list[str] = []
    covered: dict[str, list[tuple[int, int]]] = {}
    for quote in quotes:
        value, place = quote["value"], quote["place"]
        count = prose.count(place)
        if count != 1:
            found.append(f"{name} has the place of {value!r} {count} times: {place!r}")
            continue
        if value not in {m.group() for m in pattern.finditer(place)}:
            found.append(f"the place of {value!r} does not hold it: {place!r}")
            continue
        start = prose.index(place)
        covered.setdefault(value, []).append((start, start + len(place)))
    for match in pattern.finditer(prose):
        value = match.group()
        if value in skip:
            continue
        spans = covered.get(value, [])
        if not any(a <= match.start() and match.end() <= b for a, b in spans):
            where = prose[max(0, match.start() - 40) : match.end() + 40]
            if not spans and value not in {q["value"] for q in quotes}:
                found.append(f"{name} quotes {value} without a registered source: {where!r}")
            else:
                found.append(f"{name} quotes {value} at a place not registered for it: {where!r}")
    return found


# ── the guided tour's numbers (limitation L12.12) ──────────────────────────────────────────────

TOUR_STOPS = ROOT / "web" / "src" / "tour" / "stops.ts"
TOUR_QUOTES = ROOT / "web" / "src" / "tour" / "quotes.json"
# Every number of the tour's text: digits with thousands commas and a decimal part, but not digits
# glued to a letter, a digit or a point ("S7", "s7" and "S5b" name studies). The tour's integers are
# findings too ("108 sigmoid settings", "434 weights"), so it reads more than FINAL.md's NUMBER.
TOUR_NUMBER = re.compile(r"(?<![\w.,])\d+(?:,\d{3})*(?:\.\d+)?")
# The keys of a stop whose strings are read as text, and those whose strings are not (ids, view
# names, run ids, commands, test ids). A string under any other key stops the check, so a new
# text field cannot slip past it.
TOUR_TEXT_KEYS = ("chapter", "title", "text", "watch", "tryIt")
TOUR_OTHER_KEYS = (
    "id", "view", "layout", "partner", "experimentTab", "kind", "method", "prefer", "train",
    "spot", "spotElse", "output", "trailColour",
)  # fmt: skip
_TS_TOKEN = re.compile(r'(?P<string>"(?:[^"\\\n]|\\.)*")|(?P<comment>//[^\n]*)|(?P<key>\b\w+)\s*:')


def tour_prose(source: str) -> str:
    """The text of the tour's stops: every string of ``STOPS`` in ``stops.ts`` under a text key,
    in order, joined by spaces and with every run of spaces made one.

    The file is read as a series of tokens: strings, comments and ``key:`` labels; a string
    belongs to the last label before it (``text: ["a", "b"]`` gives both to ``text``). Raises
    ValueError for a string under a key in neither list."""
    start = source.index("export const STOPS")
    parts: list[str] = []
    key: str | None = None
    for token in _TS_TOKEN.finditer(source, start):
        if token.group("key"):
            key = token.group("key")
        elif token.group("string"):
            if key in TOUR_TEXT_KEYS:
                parts.append(json.loads(token.group("string")))
            elif key not in TOUR_OTHER_KEYS:
                raise ValueError(f"stops.ts: a string under the unknown key {key!r}")
    return re.sub(r"\s+", " ", " ".join(parts))


def tour_problems(source: str, registry: dict[str, Any], root: Path = ROOT) -> list[str]:
    """Every way the tour's text disagrees with its registry ``quotes.json``: a quote whose source
    file does not hold its excerpt, an excerpt without the value, and every finding of
    ``misplaced`` over the stops' text, where settings (numbers that are instructions to the
    reader, such as "2 m") count as places without a source."""
    found = []
    for quote in registry["quotes"]:
        path = root / quote["source"]
        if not path.is_file():
            found.append(f"the tour's source {quote['source']} does not exist")
        elif quote["excerpt"] not in path.read_text(encoding="utf-8"):
            found.append(f"{quote['source']} does not say: {quote['excerpt']!r}")
        if not all(n in quote["excerpt"] for n in numbers_in(quote["value"])):
            found.append(f"the tour's excerpt for {quote['value']!r} does not hold it")
    places = registry["quotes"] + registry["settings"]
    return found + misplaced(tour_prose(source), places, TOUR_NUMBER, (), "the tour")


def exists_exactly(base: Path, target: str) -> bool:
    """Whether a relative link names an existing file with exactly this spelling. Windows finds
    ``S8B.md`` for ``S8b.md``; GitHub and Linux do not, so every name is compared with the
    folder's own listing."""
    here = base
    for part in target.split("/"):
        if part == "..":
            here = here.parent
            continue
        if not here.is_dir() or part not in {p.name for p in here.iterdir()}:
            return False
        here = here / part
    return True


# ── the figure ──────────────────────────────────────────────────────────────────────────────────

INK, INK_2 = "#1f1f1f", "#6b6b6b"
# The validated sequential blue ramp, steps 100 to 700 (light = little progress, dark = all of it).
BLUE_RAMP = (
    "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
    "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e",
)  # fmt: skip


def ramp_step(value: float) -> int:
    """The ramp step of an average progress in [0, 1]: 13 equal bins, 1.0 in the darkest."""
    return min(len(BLUE_RAMP) - 1, max(0, int(value * len(BLUE_RAMP))))


def draw_figures(made: dict[str, Any], out: Path = FIGURES_DIR) -> None:
    """FINAL_scorecard.png: the scorecard's seven progress columns as a heat table, one row per
    method grouped by feedback, the fixed drivers below; every cell carries its number."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = (
        ("Q_gentle", "familiar\nbends"), ("Q_tight", "sharper\nbends"),
        ("R_noise", "noisy\nsensors"), ("R_grip", "less\ngrip"), ("R_drag", "other\ndrag"),
        ("R_brakes", "weaker\nbrakes"), ("R_starts", "odd\nstarts"),
    )  # fmt: skip
    # S11's two columns, a gap, then S12's five
    left = [i + (0.35 if i >= 2 else 0.0) for i in range(len(columns))]
    group_labels = {
        "teacher label": "learn from a teacher's labels",
        "episode score": "learn from a score of the whole drive",
        "step reward": "learn from a reward at every step",
        "fixed driver": "fixed drivers (yardsticks)",
    }
    rows = made["scorecard"]["rows"]
    layout, y = [], 0.0
    for group in (*FEEDBACK, "fixed driver"):
        y += 1.1
        layout.append(("group", group, y))
        y += 0.15
        for row in rows:
            if row["feedback"] == group:
                y += 1.0
                layout.append(("row", row, y))
    fig, ax = plt.subplots(figsize=(9.0, 0.34 * y + 1.9), dpi=150)
    for kind, item, y_at in layout:
        if kind == "group":
            ax.text(-3.4, y_at, group_labels[item], ha="left", va="center", fontsize=8.5,
                    color=INK_2, style="italic")  # fmt: skip
            continue
        name = item["name"] + (" (not told)" if item["method"] == "scripted_expert" else "")
        ax.text(-0.25, y_at, name, ha="right", va="center", fontsize=9, color=INK)
        for x, (key, _) in zip(left, columns, strict=True):
            value = item["cells"][key]["value"]
            step = ramp_step(value)
            # a 2 px surface gap between cells: each cell is drawn 0.94 wide and 0.88 tall
            ax.add_patch(plt.Rectangle((x + 0.03, y_at - 0.44), 0.94, 0.88,
                                       facecolor=BLUE_RAMP[step], edgecolor="none"))  # fmt: skip
            ax.text(x + 0.5, y_at, f"{value:.2f}", ha="center", va="center", fontsize=8.5,
                    color="#ffffff" if step >= 7 else INK)  # fmt: skip
    for x, (_, heading) in zip(left, columns, strict=True):
        ax.text(x + 0.5, -0.1, heading, ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.text(1.0, -1.2, "S11: new roads", ha="center", va="bottom", fontsize=9, color=INK_2)
    ax.text(left[2] + 2.5, -1.2, "S12: the training loop, changed", ha="center", va="bottom",
            fontsize=9, color=INK_2)  # fmt: skip
    ax.text(-3.4, y + 1.0, "S12 columns: only the networks that finish the unchanged loop "
            "(the expert is not told about the change).", ha="left", va="top", fontsize=8,
            color=INK_2)  # fmt: skip
    ax.set_xlim(-3.45, left[-1] + 1.05)
    ax.set_ylim(y + 1.5, -1.5)
    ax.axis("off")
    ax.set_title(
        "Average progress, 1 = both laps finished every time (medians over seeds 20–29)",
        fontsize=10, color=INK, loc="left",
    )  # fmt: skip
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "FINAL_scorecard.png", metadata={"Software": None})
    plt.close(fig)


# ── main ────────────────────────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figures", action="store_true", help="draw the figure (matplotlib)")
    parser.add_argument("--write-tables", action="store_true", help="put the tables in FINAL.md")
    parser.add_argument("--check", action="store_true", help="compare FINAL.md with the numbers")
    args = parser.parse_args(argv)
    made = build(load_results())
    if args.check:
        found = problems(REPORT_FILE.read_text(encoding="utf-8"), made)
        if NUMBERS_FILE.read_text(encoding="utf-8") != numbers_text(made):
            found.append("FINAL_numbers.json is not what the results files give")
        registry = json.loads(TOUR_QUOTES.read_text(encoding="utf-8"))
        found += tour_problems(TOUR_STOPS.read_text(encoding="utf-8"), registry)
        for problem in found:
            print(problem)
        agree = "FINAL.md and the tour agree with the studies"
        print(agree if not found else f"{len(found)} problems")
        return 1 if found else 0
    NUMBERS_FILE.write_text(numbers_text(made), encoding="utf-8")
    print(f"wrote {NUMBERS_FILE.relative_to(ROOT).as_posix()}")
    if args.write_tables:
        text = REPORT_FILE.read_text(encoding="utf-8")
        REPORT_FILE.write_text(with_tables(text, made), encoding="utf-8")
        print(f"wrote the tables into {REPORT_FILE.relative_to(ROOT).as_posix()}")
    if args.figures:
        draw_figures(made)
        print(f"drew {(FIGURES_DIR / 'FINAL_scorecard.png').relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
