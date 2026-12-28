"""Write the training, validation and test road sets (limitation L5.1a, ADR-105).

Run from the repository root:  ``uv run python scripts/make_road_sets.py``

Three sets drawn by ``neurodrive.env.generate`` (task 12.1's recipe), each from its own fixed seed,
chosen before any network drove a road of them. Every road also comes as its mirror image.

* ``tracks/training/``: 3 gentle and 2 tight roads (10 files), split ``train``: the roads a
  multi-road run learns on.
* ``tracks/validation/``: 2 gentle and 2 tight (8 files), split ``validation``: never learned on,
  used to choose a checkpoint (limitation L5.2).
* ``tracks/test/``: 10 gentle and 10 tight (40 files), split ``heldout``: driven once, to report.
* ``tracks/final/`` (limitation L12.1, ADR-146): 10 gentle, 10 tight and 10 hairpin roads (sharpest
  bend 8 to 11 m; 60 files), seed 161, split ``heldout``: drawn after Study S11c's predictions were
  committed, when ``tracks/test/`` had been read by about twenty studies. Only to report.

The sets are never redrawn. The exam and the app read only ``tracks/`` itself;
``nd serve --tracks-dir tracks/test`` shows a set instead. A config names a road with its folder:
``training/train_gentle_01``.
"""

import importlib.util
from pathlib import Path
from typing import NamedTuple

from neurodrive.core.rng import make_rng
from neurodrive.env.generate import BANDS, HAIRPIN_BANDS, GeneratedRoad, generate_roads
from neurodrive.env.track import TRACK_VERSION

ROOT = Path(__file__).resolve().parent.parent
TRACKS_DIR = ROOT / "tracks"


class RoadSet(NamedTuple):
    folder: str  # under tracks/
    seed: int
    gentle: int
    tight: int
    split: str
    prefix: str  # of every road's name, so names never repeat across the sets
    hairpin: int = 0  # roads of the hairpin band (ADR-146); 0 draws with the two old bands


SETS = (
    RoadSet("training", 131, 3, 2, "train", "train_"),
    RoadSet("validation", 141, 2, 2, "validation", "val_"),
    RoadSet("test", 151, 10, 10, "heldout", "test_"),
    RoadSet("final", 161, 10, 10, "heldout", "final_", hairpin=10),
)


def set_roads(road_set: RoadSet) -> list[GeneratedRoad]:
    """One set's roads, in order: <prefix>gentle_01, <prefix>gentle_01_mirror, ... (then the
    hairpins, if the set has any)."""
    counts = {"gentle": road_set.gentle, "tight": road_set.tight}
    bands = BANDS
    if road_set.hairpin:
        counts["hairpin"], bands = road_set.hairpin, HAIRPIN_BANDS
    return generate_roads(
        make_rng(road_set.seed), counts, road_set.split, TRACK_VERSION, road_set.prefix, bands
    )


def build() -> dict[str, str]:
    """{path under tracks/: JSON text}, written as ``make_tracks.py`` writes its tracks."""
    path = Path(__file__).with_name("make_tracks.py")
    spec = importlib.util.spec_from_file_location("make_tracks", path)
    assert spec is not None and spec.loader is not None
    make_tracks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make_tracks)
    return {
        f"{road_set.folder}/{road.name}.json": make_tracks.render(road.track)
        for road_set in SETS
        for road in set_roads(road_set)
    }


def main() -> None:
    files = build()
    for name, text in files.items():
        target = TRACKS_DIR / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
    for road_set in SETS:
        count = sum(name.startswith(f"{road_set.folder}/") for name in files)
        print(f"wrote {count} roads to tracks/{road_set.folder}/")


if __name__ == "__main__":
    main()
