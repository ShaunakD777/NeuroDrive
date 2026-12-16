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
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from neurodrive.core.rng import Rng
from neurodrive.env.track import DEFAULT_WIDTH, TRACK_VERSION, Array, Track

LENGTH_RANGE = (600.0, 1200.0)  # metres
CORNERS_RANGE = (8, 14)  # corner points, both ends included
DISTANCE_RANGE = (0.45, 1.0)  # of a corner from the centre, before scaling
ANGLE_JITTER = 0.35  # of a slice of the circle, to either side
BANDS: dict[str, tuple[float, float]] = {"gentle": (22.5, 35.0), "tight": (11.0, 18.0)}  # metres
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


def band_of(radius: float) -> str | None:
    """The band a sharpest bend of ``radius`` metres falls in (lower end included), or None."""
    for band, (low, high) in BANDS.items():
        if low <= radius < high:
            return band
    return None


def track_fields(name: str, corners: Array, mirror: bool = False) -> dict[str, Any]:
    """Track v1 fields of the road through ``corners``; ``mirror`` turns x into -x. Split
    ``heldout``: a generated road is never trained on. ``+ 0.0`` turns -0.0 into 0.0."""
    sign = -1.0 if mirror else 1.0
    return {
        "name": name,
        "version": TRACK_VERSION,
        "split": "heldout",
        "width": int(DEFAULT_WIDTH),
        "start": {"s0": 0.0, "direction": 1},
        "centerline": [[sign * float(x) + 0.0, float(y) + 0.0] for x, y in corners],
    }


def generate_roads(rng: Rng, per_band: int) -> list[GeneratedRoad]:
    """Draw roads until every band has ``per_band``, each followed by its mirror image.

    Roads are numbered in the order they were found: ``gentle_01``, ``gentle_01_mirror``,
    ``gentle_02``, ... then the next band. The same generator state gives the same roads.
    """
    if per_band < 1:
        raise ValueError(f"per_band must be at least 1, got {per_band}")
    found: dict[str, list[Array]] = {band: [] for band in BANDS}
    for _ in range(MAX_DRAWS):
        if all(len(roads) == per_band for roads in found.values()):
            break
        corners = draw_corners(rng)
        try:
            track = Track.from_dict(track_fields("candidate", corners))
        except ValueError:  # the edges fold or cross
            continue
        band = band_of(tightest_radius(track))
        if not LENGTH_RANGE[0] <= track.length <= LENGTH_RANGE[1]:
            continue
        if band is not None and len(found[band]) < per_band:
            found[band].append(corners)
    else:
        raise RuntimeError(f"no {per_band} roads per band in {MAX_DRAWS} draws")
    return [
        GeneratedRoad(road, band, mirror, track_fields(name, corners, mirror))
        for band, roads in found.items()
        for i, corners in enumerate(roads, start=1)
        for road in (f"{band}_{i:02d}",)
        for mirror, name in ((False, road), (True, f"{road}_mirror"))
    ]
