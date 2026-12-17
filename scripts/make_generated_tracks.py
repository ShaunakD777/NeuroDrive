"""Write the 40 generated roads of Study S11 to tracks/generated/ (task 12.1, ADR-092).

Run from the repository root:  ``uv run python scripts/make_generated_tracks.py``

10 gentle and 10 tight roads, each also as its mirror image, drawn by
``neurodrive.env.generate`` from one fixed seed, so every run writes the same files. The seed was
chosen before any trained network had driven a generated road, and the set is never redrawn.
The exam and the app read only tracks/ itself; ``nd serve --tracks-dir tracks/generated`` shows
these instead.
"""

import importlib.util
from pathlib import Path

from neurodrive.core.rng import make_rng
from neurodrive.env.generate import GeneratedRoad, generate_roads

ROOT = Path(__file__).resolve().parent.parent
GENERATED_DIR = ROOT / "tracks" / "generated"
SEED = 121
ROADS_PER_BAND = 10


def study_roads() -> list[GeneratedRoad]:
    """The set, in order: gentle_01, gentle_01_mirror, ..., tight_10_mirror."""
    return generate_roads(make_rng(SEED), ROADS_PER_BAND)


def build() -> dict[str, str]:
    """{file name: JSON text}, written as ``make_tracks.py`` writes the hand-made tracks."""
    path = Path(__file__).with_name("make_tracks.py")
    spec = importlib.util.spec_from_file_location("make_tracks", path)
    assert spec is not None and spec.loader is not None
    make_tracks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make_tracks)
    return {f"{road.name}.json": make_tracks.render(road.track) for road in study_roads()}


def main() -> None:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    files = build()
    for name, text in files.items():
        (GENERATED_DIR / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {len(files)} roads to {GENERATED_DIR.relative_to(ROOT).as_posix()}/")


if __name__ == "__main__":
    main()
