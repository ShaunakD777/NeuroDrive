"""Write the 23 real circuits to tracks/circuits/ from their GPS centrelines (limitation L5.1a,
ADR-107).

Run from the repository root:  ``uv run python scripts/make_circuits.py``

The sources are the GeoJSON files of ``bacinger/f1-circuits`` (MIT licence, commit ``fda4a2f``,
2026-11-23), stored unchanged in ``tracks/circuits/source/`` with their notice in
``tracks/circuits/NOTICE.md``. Every circuit is a test road only: split ``heldout``, never
trained on, tuned on or chosen with. Each file is made by the same steps, so every run writes the
same files:

1. **To metres.** A point of longitude lambda and latitude phi (degrees) becomes
   x = R cos(phi_0) (lambda - lambda_0), y = R (phi - phi_0), the differences in radians, with
   R = 6,371,000 m and (lambda_0, phi_0) the middle of the circuit's box. Over a few kilometres
   this flat map is off by far less than 0.1 %.
2. **Remove the GPS line's kinks.** The line is a polyline whose points are tens of metres apart,
   with a sharp kink at every point. It is resampled every 1 m and smoothed with a Gaussian of
   sigma = 3 m along the road (each point becomes a weighted mean of its neighbours within 12 m).
3. **Start and direction.** The source lines do not start on the start line, and Marina Bay's
   runs the wrong way round. Each circuit's start line (the chequered band across the road on its
   map) and racing direction (the arrow beside it) were read off the map; ``start_m`` is the
   distance along the 1 m line, in the racing direction, from its first point to that band, and
   ``reverse`` turns the line round first. The line is rolled so it starts there (ADR-107).
4. **Corner points every 5 m.** The track loader draws its smooth curve through them.
5. **Fix the spots a 12 m road cannot have**, moving only those spots, never dropping one:
   * *Two parts of the road too close* (closer than 14.5 m, but more than 100 m apart along
     the road; Baku's Turn 7 beside its final straight): each corner point of either part is
     pushed straight away from the other part by half of what is missing (plus 0.1 m), and its
     neighbours with it, the push fading to zero over 50 m along the road on each side (a point
     pushed from several places moves by the mean of those pushes).
   * *A bend tighter than 9.5 m* (a 12 m road folds below 6 m, and the expert needs room):
     every corner point within 20 m of a 1 m sample whose radius r = ds / |dh| is below 9.5 m
     moves a quarter of the way towards the midpoint of its two neighbours. Where a hairpin's
     legs are too close for that (Monaco's Loews hairpin), a circle is fitted to the corner
     points within 20 m of its tip first, and every point is kept outside a slightly larger
     circle of the same centre.

   Both are repeated, on the corner points rounded to 0.1 m and the loader's own fine curve,
   until no spot is left.
6. **Round to 0.1 m** and write a track v2 file: width 12 m, start s0 = 0, split ``heldout``.

``check(track)`` measures what the files must pass: the tightest bend (at least 9 m) and the
closest approach of two parts of the road more than 100 m apart along it (at least 14 m, so
2 m of wall stays between two 12 m roads).
"""

import importlib.util
import json
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from neurodrive.env.generate import tightest_radius
from neurodrive.env.track import (
    _DENSE_PER_CORNER,
    DEFAULT_WIDTH,
    TRACK_VERSION,
    Track,
    _catmull_rom_closed,
    _resample_closed,
)

Array = NDArray[np.float64]

ROOT = Path(__file__).resolve().parent.parent
CIRCUITS_DIR = ROOT / "tracks" / "circuits"
SOURCE_DIR = CIRCUITS_DIR / "source"
SOURCE = "bacinger/f1-circuits, commit fda4a2f74728fa033c81ba8d3b628966a4a095d2 (MIT licence)"

EARTH_RADIUS = 6_371_000.0  # metres
SIGMA = 3.0  # metres: the Gaussian that removes the GPS line's kinks (step 2)
SPACING = 5.0  # metres between corner points (step 4)
TARGET_RADIUS = 9.5  # metres: bends are opened to at least this (step 5)
REACH = 20.0  # metres: corner points this close to a too-tight sample move (step 5)
TARGET_GAP = 14.5  # metres: two parts of the road are pushed at least this far apart (step 5)
FADE = 50.0  # metres along the road over which a push fades to zero (step 5)
MAX_PASSES = 300
MIN_RADIUS = 9.0  # metres: the check every file must pass
MIN_GAP = 14.0  # metres between two parts of the road ...
GAP_ALONG = 100.0  # ... that are more than this far apart along it


class Circuit(NamedTuple):
    slug: str  # the file is tracks/circuits/circuit_<slug>.json
    source: str  # the GeoJSON id in tracks/circuits/source/
    image: str  # the map it was checked against (local only, never committed)
    start_m: int  # metres along the 1 m line, racing direction, from its first point (step 3)
    reverse: bool = False  # the source line runs the wrong way round (step 3)
    hairpins: tuple[tuple[float, float, float], ...] = ()  # (x, y) near the tip, circle radius


CIRCUITS = (
    Circuit("austin", "us-2012", "autin", 5227),
    Circuit("bahrain", "bh-2002", "bahrain", 5204),
    Circuit("baku", "az-2016", "baku", 5887),
    Circuit("barcelona", "es-1991", "barcelona", 4540),
    Circuit("hungaroring", "hu-1986", "hungaroring", 4076),
    Circuit("interlagos", "br-1940", "interlagos", 4254),
    Circuit("jeddah", "sa-2021", "jeddah", 6132),
    Circuit("las_vegas", "us-2023", "las_vegas", 5988),
    Circuit("losail", "qa-2004", "losail", 5184),
    Circuit("madrid", "es-2026", "madrid", 5182),
    Circuit("marina_bay", "sg-2008", "marina_bay", 4821, reverse=True),
    Circuit("melbourne", "au-1953", "melbourne", 5220),
    Circuit("mexico_city", "mx-1962", "mexico", 4250),
    Circuit("miami", "us-2022", "miami", 5242),
    Circuit("monaco", "mc-1929", "monaco", 2410, hairpins=((305.0, 388.0, 11.5),)),
    Circuit("montreal", "ca-1978", "montreal", 201),
    Circuit("red_bull_ring", "at-1969", "red_bull_ring", 4185),
    Circuit("sepang", "my-1999", "sepang", 5226),
    Circuit("shanghai", "cn-2004", "shanghai", 5007),
    Circuit("silverstone", "gb-1948", "silverstone", 2990),
    Circuit("spa", "be-1925", "spa", 6815),
    Circuit("yas_marina", "ae-2009", "yas_marina", 5155),
    Circuit("zandvoort", "nl-1948", "zandvoort", 53),
)


class Made(NamedTuple):
    """One circuit as made: its track fields and what step 5 changed."""

    circuit: Circuit
    fields: dict[str, Any]
    stated_length: float  # metres, as the source states it
    gps_length: float  # metres, of the GPS line in step 1
    moved_max: float  # metres: the largest move of a corner point in step 5
    moved_at: list[float]  # metres along the lap where a corner point moved more than 0.5 m


def source_line(circuit: Circuit) -> tuple[Array, float]:
    """The GPS line in metres (step 1), closed, and the length the source states."""
    data = json.loads((SOURCE_DIR / f"{circuit.source}.geojson").read_text(encoding="utf-8"))
    feature = data["features"][0]
    lon, lat = np.radians(np.asarray(feature["geometry"]["coordinates"], dtype=np.float64)).T
    lon0, lat0 = (lon.min() + lon.max()) / 2.0, (lat.min() + lat.max()) / 2.0
    xy = np.column_stack([EARTH_RADIUS * np.cos(lat0) * (lon - lon0), EARTH_RADIUS * (lat - lat0)])
    return xy, float(feature["properties"]["length"])


def resample(line: Array, spacing: float) -> tuple[Array, float]:
    """Points every ``spacing`` metres (about) along a closed line, and the line's length."""
    closed = line if np.allclose(line[0], line[-1]) else np.vstack([line, line[:1]])
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    n = int(round(cum[-1] / spacing))
    at = np.arange(n) * (cum[-1] / n)
    return np.column_stack([np.interp(at, cum, closed[:, 0]), np.interp(at, cum, closed[:, 1])]), (
        float(cum[-1])
    )


def gaussian(points: Array, sigma: float) -> Array:
    """Each point of a closed line becomes the Gaussian-weighted mean of its neighbours."""
    offsets = np.arange(-int(4 * sigma), int(4 * sigma) + 1)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights /= weights.sum()
    out = np.zeros_like(points)
    for weight, offset in zip(weights, offsets, strict=True):
        out += weight * np.roll(points, -offset, axis=0)
    return out


def sample_radii(corners: Array) -> tuple[Array, Array]:
    """The loader's 1 m samples of the curve through ``corners`` and the radius at each."""
    points = _resample_closed(_catmull_rom_closed(corners, _DENSE_PER_CORNER), 1.0)
    after, before = np.roll(points, -1, axis=0), np.roll(points, 1, axis=0)
    chord = after - before
    heading = np.arctan2(chord[:, 1], chord[:, 0])
    turn = np.abs(np.angle(np.exp(1j * np.diff(np.append(heading, heading[0])))))
    return np.linalg.norm(after - points, axis=1) / np.maximum(turn, 1e-12), points


def _outside(corners: Array, circles: list[tuple[Array, float]]) -> Array:
    for centre, radius in circles:
        distance = np.linalg.norm(corners - centre, axis=1)
        inside = distance < radius
        corners[inside] = centre + (corners[inside] - centre) * (radius / distance[inside])[:, None]
    return corners


def _along(n: int, spacing: float) -> Array:
    """Distance along the road between every two of n corner points, the short way round."""
    index = np.arange(n)
    steps = np.abs(index[:, None] - index[None, :])
    return np.minimum(steps, n - steps) * spacing


def push_apart(c: Array, along: Array) -> bool:
    """One pass of the push (step 5); True if some part was too close."""
    distance = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=2)
    distance[along <= GAP_ALONG] = np.inf
    nearest = distance.argmin(axis=1)
    short = TARGET_GAP - distance[np.arange(len(c)), nearest]
    if not np.any(short > 0):
        return False
    push, weight = np.zeros_like(c), np.zeros(len(c))
    for i in np.flatnonzero(short > 0):
        away = c[i] - c[nearest[i]]
        away /= np.linalg.norm(away)
        fade = np.clip(1.0 - along[i] / FADE, 0.0, 1.0)
        push += (0.5 * (short[i] + 0.2) * fade)[:, None] * away  # 0.2 m past, so it ends
        weight += fade
    c += push / np.maximum(weight, 1.0)[:, None]  # a mean of the pushes, never their sum
    return True


def fix_spots(corners: Array, hairpins: tuple[tuple[float, float, float], ...]) -> Array:
    """Step 5: move only the spots that are too close or too tight until none is left."""
    c = corners.copy()
    along = _along(len(c), float(np.linalg.norm(np.diff(c, axis=0), axis=1).mean()))
    circles = []
    for x, y, radius in hairpins:
        near = np.linalg.norm(c - [x, y], axis=1) < REACH
        rows = c[near]
        a = np.column_stack([2.0 * rows, np.ones(len(rows))])
        (cx, cy, _), *_ = np.linalg.lstsq(a, (rows**2).sum(axis=1), rcond=None)
        circles.append((np.array([cx, cy]), radius))
    c = _outside(c, circles)
    for _ in range(MAX_PASSES):
        pushed = push_apart(c, along)
        radii, samples = sample_radii(np.round(c, 1))
        tight = samples[radii < TARGET_RADIUS]
        if len(tight) == 0 and not pushed:
            return c
        if len(tight):
            distance = np.linalg.norm(c[:, None, :] - tight[None, :, :], axis=2).min(axis=1)
            move = distance < REACH
            middle = 0.5 * (np.roll(c, 1, axis=0) + np.roll(c, -1, axis=0))
            c[move] += 0.25 * (middle[move] - c[move])
        c = _outside(c, circles)
    raise RuntimeError(f"spots still too close or too tight after {MAX_PASSES} passes")


def make(circuit: Circuit) -> Made:
    """Steps 1 to 6 for one circuit."""
    line, stated = source_line(circuit)
    dense, gps_length = resample(line, 1.0)
    if circuit.reverse:
        dense = np.roll(dense[::-1], 1, axis=0)  # the same first point, the other way round
    dense = np.roll(dense, -circuit.start_m, axis=0)  # step 3: begin on the start line
    corners, _ = resample(gaussian(dense, SIGMA), SPACING)
    opened = fix_spots(corners, circuit.hairpins)
    moved = np.linalg.norm(opened - corners, axis=1)
    along = np.arange(len(corners)) * (gps_length / len(corners))
    fields = {
        "name": f"circuit_{circuit.slug}",
        "version": TRACK_VERSION,
        "split": "heldout",
        "width": int(DEFAULT_WIDTH),
        "start": {"s0": 0.0, "direction": 1},
        "centerline": [[float(x) + 0.0, float(y) + 0.0] for x, y in np.round(opened, 1)],
    }
    return Made(
        circuit,
        fields,
        stated,
        gps_length,
        float(moved.max()),
        [float(round(s)) for s in along[moved > 0.5]],
    )


def check(track: Track) -> tuple[float, float]:
    """(tightest bend, closest approach of two parts more than GAP_ALONG apart along the road)."""
    points, s, length = track.points, track.s, track.length
    closest = np.inf
    for i in range(0, len(points), 256):
        rows = slice(i, i + 256)
        distance = np.linalg.norm(points[rows, None, :] - points[None, :, :], axis=2)
        along = np.abs(s[rows, None] - s[None, :])
        distance[np.minimum(along, length - along) <= GAP_ALONG] = np.inf
        closest = min(closest, float(distance.min()))
    return tightest_radius(track), closest


def build() -> dict[str, str]:
    """{file name: JSON text}, written as ``make_tracks.py`` writes its tracks."""
    path = Path(__file__).with_name("make_tracks.py")
    spec = importlib.util.spec_from_file_location("make_tracks", path)
    assert spec is not None and spec.loader is not None
    make_tracks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make_tracks)
    return {f"circuit_{c.slug}.json": make_tracks.render(make(c).fields) for c in CIRCUITS}


def main() -> None:
    CIRCUITS_DIR.mkdir(parents=True, exist_ok=True)
    files = build()
    for name, text in files.items():
        (CIRCUITS_DIR / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {len(files)} circuits to tracks/circuits/ from {SOURCE}")
    for circuit in CIRCUITS:
        track = Track.from_json(CIRCUITS_DIR / f"circuit_{circuit.slug}.json")
        radius, gap = check(track)
        ok = radius >= MIN_RADIUS and gap >= MIN_GAP
        print(
            f"  {circuit.slug:14s} {track.length:7.0f} m  tightest bend {radius:5.1f} m  "
            f"closest parts {gap:6.1f} m  {'ok' if ok else 'FAILS'}"
        )


if __name__ == "__main__":
    main()
