"""Random closed roads, sorted by how sharp their sharpest bend is (task 12.1, ADR-092).

A hand-drawn test track shows how a driver does on *that* track. To ask how it does on roads it
has never seen, we need many, drawn by a fixed recipe that no driver influences:

1. Choose K corner points, K from 8 to 14, one in each of K equal slices of a circle. Corner i
   gets the angle 2 pi (i + u) / K, with u drawn from -0.35 to 0.35, and a distance from the
   centre drawn from 0.45 to 1 (of a size fixed in step 2). The angles always increase, so the
   road goes round counter-clockwise, as the training loop does.
2. Scale the points so that the straight lines joining them add up to a length drawn from 600 to
   1,200 m, and round them to 0.1 m. The track loader draws its smooth curve through them.
3. Keep the road only if the loader accepts it (its edges neither fold nor cross), the finished
   curve is 600 to 1,200 m long and its sharpest bend lies in a *band* that still needs roads.

**Sharpest bend.** Over one sample (about 1 m) of road of length ds the direction turns by an
angle dh, so the radius there is r = ds / |dh|. Example: the sharpest metre of ``train_loop_01``
turns by 0.0444 rad, so r = 1 / 0.0444 = 22.5 m. The bands are *gentle*, 22.5 to 35 m (no bend
sharper than in training), and *tight*, 11 to 18 m.

**Mirror images.** Every road also comes reflected left to right: the same length and the same
bends in the same order, each turning the other way.

**Road sets** (limitation L5.1a, ADR-105). The same recipe fills each band with its own count, so
one seed can give, say, 3 gentle and 2 tight roads; the files then carry the set's split and a
name prefix. The defaults (one count for both bands, split ``heldout``, track v1, no prefix) give
Study S11's roads exactly.

**Hairpins** (limitation L12.1, ADR-146). ``HAIRPIN_BANDS`` adds a third band, *hairpin*, 8 to
11 m: sharper than any bend a method trained on. The fastest a car takes a bend of radius r is
v = sqrt(a r) with a = 9 m/s^2 the grip limit, so 9.9 m/s at 11 m but 8.5 m/s at 8 m. Passing
``bands=HAIRPIN_BANDS`` keeps the draws exactly as before; it only keeps roads the two old bands
threw away. Without ``bands`` every earlier set is drawn as it always was.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from neurodrive.core.rng import Rng
from neurodrive.env.track import DEFAULT_WIDTH, TRACK_SPLITS, Array, Track

LENGTH_RANGE = (600.0, 1200.0)  # metres
CORNERS_RANGE = (8, 14)  # corner points, both ends included
DISTANCE_RANGE = (0.45, 1.0)  # of a corner from the centre, before scaling
ANGLE_JITTER = 0.35  # of a slice of the circle, to either side
BANDS: dict[str, tuple[float, float]] = {"gentle": (22.5, 35.0), "tight": (11.0, 18.0)}  # metres
HAIRPIN_BANDS: dict[str, tuple[float, float]] = {**BANDS, "hairpin": (8.0, 11.0)}  # ADR-146
MAX_DRAWS = 10_000  # a band nobody can fill must not loop for ever


@dataclass(frozen=True)
class GeneratedRoad:
    """One road: its band, whether it is the mirror image, and its track v1 fields. A road and its
    mirror image share ``road_id``, the name of the original."""

    road_id: str
    band: str
    mirrored: bool
    track: dict[str, Any]

    @property
    def name(self) -> str:
        return self.track["name"]


def tightest_radius(track: Track) -> float:
    """Radius of the sharpest bend, metres: the smallest ds / |dh| over the samples."""
    turn = np.angle(np.exp(1j * np.diff(np.append(track.heading, track.heading[0]))))
    return float(1.0 / np.max(np.abs(turn) / track._seg_len))


def draw_corners(rng: Rng) -> Array:
    """Steps 1 and 2 of the recipe: K corner points in metres, shape (K, 2)."""
    k = int(rng.integers(CORNERS_RANGE[0], CORNERS_RANGE[1] + 1))
    angle = 2.0 * np.pi * (np.arange(k) + rng.uniform(-ANGLE_JITTER, ANGLE_JITTER, k)) / k
    distance = rng.uniform(*DISTANCE_RANGE, k)
    corners = np.column_stack([distance * np.cos(angle), distance * np.sin(angle)])
    outline = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1).sum()
    return np.round(corners * rng.uniform(*LENGTH_RANGE) / outline, 1)


def check_bands(bands: Mapping[str, tuple[float, float]]) -> None:
    """Refuse bands that are empty or overlap: a road must fall in at most one band."""
    spans = sorted(bands.values())
    if not spans or any(low >= high for low, high in spans):
        raise ValueError(f"every band needs a lower end below its upper end, got {dict(bands)}")
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:], strict=False)):
        raise ValueError(f"bands must not overlap, got {dict(bands)}")


def band_of(radius: float, bands: Mapping[str, tuple[float, float]] = BANDS) -> str | None:
    """The band a sharpest bend of ``radius`` metres falls in (lower end included), or None."""
    for band, (low, high) in bands.items():
        if low <= radius < high:
            return band
    return None


def track_fields(
    name: str, corners: Array, mirror: bool = False, split: str = "heldout", version: int = 1
) -> dict[str, Any]:
    """Track fields of the road through ``corners``; ``mirror`` turns x into -x. By default split
    ``heldout`` and track v1, as S11 wrote them. ``+ 0.0`` turns -0.0 into 0.0."""
    if version not in TRACK_SPLITS or split not in TRACK_SPLITS[version]:
        raise ValueError(f"a track v{version} cannot have split {split!r}")
    sign = -1.0 if mirror else 1.0
    return {
        "name": name,
        "version": version,
        "split": split,
        "width": int(DEFAULT_WIDTH),
        "start": {"s0": 0.0, "direction": 1},
        "centerline": [[sign * float(x) + 0.0, float(y) + 0.0] for x, y in corners],
    }


def band_counts(
    per_band: int | Mapping[str, int], bands: Mapping[str, tuple[float, float]] = BANDS
) -> dict[str, int]:
    """How many roads each band needs: one number for every band, or a number per band."""
    counts = {band: per_band for band in bands} if isinstance(per_band, int) else dict(per_band)
    if set(counts) != set(bands):
        raise ValueError(f"give a count for each band: {', '.join(bands)}")
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in counts.values()):
        raise ValueError(f"every band needs at least 1 road, got {counts}")
    return counts


def generate_roads(
    rng: Rng,
    per_band: int | Mapping[str, int],
    split: str = "heldout",
    version: int = 1,
    prefix: str = "",
    bands: Mapping[str, tuple[float, float]] = BANDS,
) -> list[GeneratedRoad]:
    """Draw roads until every band has its count, each followed by its mirror image.

    ``per_band`` is one count for every band, or ``{"gentle": g, "tight": t}`` (and ``"hairpin"``
    with ``bands=HAIRPIN_BANDS``). Roads are numbered
    in the order they were found: ``<prefix>gentle_01``, ``<prefix>gentle_01_mirror``, ... then
    the next band. Every file gets ``split`` and ``version``. The same generator state gives the
    same roads; which draws are kept depends only on the counts.
    """
    check_bands(bands)
    counts = band_counts(per_band, bands)
    found: dict[str, list[Array]] = {band: [] for band in bands}
    for _ in range(MAX_DRAWS):
        if all(len(found[band]) == counts[band] for band in bands):
            break
        corners = draw_corners(rng)
        try:
            track = Track.from_dict(track_fields("candidate", corners))
        except ValueError:  # the edges fold or cross
            continue
        band = band_of(tightest_radius(track), bands)
        if not LENGTH_RANGE[0] <= track.length <= LENGTH_RANGE[1]:
            continue
        if band is not None and len(found[band]) < counts[band]:
            found[band].append(corners)
    else:
        raise RuntimeError(f"no {counts} roads per band in {MAX_DRAWS} draws")
    return [
        GeneratedRoad(road, band, mirror, track_fields(name, corners, mirror, split, version))
        for band, roads in found.items()
        for i, corners in enumerate(roads, start=1)
        for road in (f"{prefix}{band}_{i:02d}",)
        for mirror, name in ((False, road), (True, f"{road}_mirror"))
    ]
