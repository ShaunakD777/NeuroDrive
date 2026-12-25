"""Track model: a closed road described by a centreline and a width (track v2, ARCHITECTURE §6.2).

Track format versions: v1 has the splits ``train`` (may be trained on) and ``heldout`` (never
trained on, tuned on or chosen with). v2 (limitation L5.1a, ADR-105) adds ``validation``: never
trained on, but used to choose (which checkpoint, which setting). Every v1 file still loads.

A track file lists a few *corner points* of the road's centreline. Loading it does this:

* A smooth closed curve is drawn through the corner points (centripetal Catmull-Rom).
* The curve is resampled into points exactly (about) 1 m apart along the road.
* For each sample we compute the *arc length* ``s`` (distance travelled along the road from the
  first sample), the unit *tangent* (direction of travel) and its angle, and the left-pointing
  unit *normal* (the tangent turned 90 degrees counter-clockwise).
* The road edges are the centreline pushed sideways by half the width ``w`` along the normal:
  left edge = p + (w/2)*n, right edge = p - (w/2)*n. They are stored as line segments, ready for
  the raycast sensors of task 1.4.

World coordinates are metres, x to the right and y up; angles are radians, 0 along +x and
counter-clockwise positive. The *lateral offset* ``e`` of a point is its signed sideways
distance from the centreline: positive on the left of the direction of travel.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]

TRACK_VERSION = 2  # the newest track format; v1 files still load (ADR-105)
TRACK_SPLITS: dict[int, tuple[str, ...]] = {
    1: ("train", "heldout"),
    2: ("train", "validation", "heldout"),
}
SPACING = 1.0  # target distance between neighbouring centreline samples, metres
DEFAULT_WIDTH = 12.0  # metres
_DENSE_PER_CORNER = 200  # fine samples per corner-to-corner piece before resampling
_ALPHA = 0.5  # centripetal Catmull-Rom (knot spacing = distance ** 0.5)
_CROSSING_BLOCK = 64  # segments of one edge compared at once by the edge check


def _catmull_rom_closed(corners: Array, per_piece: int) -> Array:
    """Return a dense closed curve through ``corners`` (shape (K, 2)).

    Each piece between corner i and corner i+1 is evaluated from the four corners around it
    (Barry-Goldman form: repeated linear blends). The *centripetal* knot spacing, the square
    root of the distance between corners, stops the curve from looping or bulging when corners
    are unevenly spaced.
    """
    k = len(corners)
    pieces = []
    for i in range(k):
        p0, p1, p2, p3 = (corners[(i + j) % k] for j in (-1, 0, 1, 2))
        t0 = 0.0
        t1 = t0 + np.linalg.norm(p1 - p0) ** _ALPHA
        t2 = t1 + np.linalg.norm(p2 - p1) ** _ALPHA
        t3 = t2 + np.linalg.norm(p3 - p2) ** _ALPHA
        t = np.linspace(t1, t2, per_piece, endpoint=False)[:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        pieces.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    return np.vstack(pieces)


def _resample_closed(curve: Array, spacing: float) -> Array:
    """Resample a dense closed polyline at equal distances along it.

    The number of samples is the loop length divided by ``spacing``, rounded, so the spacing is
    adjusted very slightly (never by more than half a sample's worth over the loop) to make the
    loop close exactly. The first sample is the first point of ``curve``.
    """
    closed = np.vstack([curve, curve[:1]])
    chord = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(chord)])
    n = max(int(round(cum[-1] / spacing)), 4)
    targets = np.arange(n) * (cum[-1] / n)
    x = np.interp(targets, cum, closed[:, 0])
    y = np.interp(targets, cum, closed[:, 1])
    return np.stack([x, y], axis=1)


def _segments_cross(a: Array, b: Array, c: Array, d: Array) -> Array:
    """True where segment a-b properly crosses segment c-d (arrays broadcast together).

    Two segments cross when c and d lie on opposite sides of the line through a-b *and* a and b
    lie on opposite sides of the line through c-d. "Side" is the sign of a 2-D cross product.
    """

    def side(p: Array, q: Array, r: Array) -> Array:
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (
            r[..., 0] - p[..., 0]
        )

    return (side(a, b, c) * side(a, b, d) < 0) & (side(c, d, a) * side(c, d, b) < 0)


def _crossing_pair(first: Array, second: Array, same_loop: bool) -> tuple[int, int] | None:
    """Find a pair (i, j) of crossing segments between two closed polylines, or None.

    ``first`` and ``second`` are vertex arrays (n, 2). Segment i joins vertex i to vertex i+1
    (wrapping round). When both are the same loop, a segment is not compared with itself or its
    two neighbours, which touch it at an end point without crossing it.

    The segments of ``first`` are taken a block at a time. Two segments can only cross if their
    bounding boxes overlap, so each block is compared only with the segments of ``second`` whose
    boxes overlap the block's box: on a long track that skips almost every pair.
    """
    n = len(first)
    a, b = first, np.roll(first, -1, axis=0)
    c, d = second, np.roll(second, -1, axis=0)
    lo2, hi2 = np.minimum(c, d), np.maximum(c, d)  # bounding box of each segment of `second`
    for start in range(0, n, _CROSSING_BLOCK):
        rows = np.arange(start, min(start + _CROSSING_BLOCK, n))
        lo = np.minimum(a[rows], b[rows]).min(axis=0)
        hi = np.maximum(a[rows], b[rows]).max(axis=0)
        cols = np.flatnonzero(np.all((lo2 <= hi) & (hi2 >= lo), axis=1))
        if len(cols) == 0:
            continue
        hits = _segments_cross(a[rows, None], b[rows, None], c[None, cols], d[None, cols])
        if same_loop:
            gap = np.abs(rows[:, None] - cols[None, :])
            hits &= np.minimum(gap, n - gap) > 1
        found = np.argwhere(hits)
        if len(found):
            return int(rows[found[0, 0]]), int(cols[found[0, 1]])
    return None


@dataclass(frozen=True)
class Projection:
    """Where a batch of points sits relative to the road (arrays of length M)."""

    s: Array  # arc length of the nearest centreline point, in [0, L_track)
    e: Array  # lateral offset, metres; positive = left of the direction of travel
    heading: Array  # road direction (tangent angle, radians) at the nearest point
    index: NDArray[np.intp]  # index of the centreline segment that contained the nearest point


class Track:
    """A closed road. Build one with :meth:`from_dict` or :meth:`from_json`.

    Attributes (all NumPy arrays with N centreline samples, about 1 m apart):

    * ``points`` (N, 2): centreline samples; ``s`` (N,): arc length of each, starting at 0.
    * ``length``: total loop length ``L_track`` in metres.
    * ``tangent`` (N, 2) and ``heading`` (N,): unit direction of travel and its angle.
    * ``normal`` (N, 2): left-pointing unit normal, ``(-t_y, t_x)``.
    * ``left`` and ``right`` (N, 2): road edge points; ``left_segments`` and ``right_segments``
      (N, 2, 2): the edges as segments (start point, end point), wrapping round at the end.
    """

    def __init__(
        self,
        name: str,
        split: str,
        corners: ArrayLike,
        width: float = DEFAULT_WIDTH,
        start_s0: float = 0.0,
        start_direction: int = 1,
        version: int = TRACK_VERSION,
    ) -> None:
        if version not in TRACK_SPLITS:
            raise ValueError(
                f"unsupported track version {version}; expected one of {sorted(TRACK_SPLITS)}"
            )
        if split not in TRACK_SPLITS[version]:
            raise ValueError(
                f"split of a track v{version} must be one of {', '.join(TRACK_SPLITS[version])}, "
                f"got {split!r}"
            )
        corners_arr = np.array(corners, dtype=np.float64)
        if corners_arr.ndim != 2 or corners_arr.shape[1] != 2 or len(corners_arr) < 4:
            raise ValueError("centerline needs at least 4 corner points, each [x, y]")
        gaps = np.linalg.norm(corners_arr - np.roll(corners_arr, -1, axis=0), axis=1)
        if np.any(gaps < 1e-9):
            raise ValueError("centerline has repeated consecutive points (or repeats the first)")
        if not width > 0:
            raise ValueError(f"width must be positive, got {width}")
        if start_direction != 1:
            raise ValueError("start direction must be +1 (along the centreline order)")

        self.name = name
        self.split = split
        self.version = version
        self.width = float(width)
        self.corners = corners_arr

        dense = _catmull_rom_closed(corners_arr, _DENSE_PER_CORNER)
        self.points: Array = _resample_closed(dense, SPACING)
        n = len(self.points)
        nxt = np.roll(self.points, -1, axis=0)
        self._seg = nxt - self.points  # vector from sample i to sample i+1
        self._seg_len = np.linalg.norm(self._seg, axis=1)
        # What the projection reads of every segment: a_x, a_y, v_x, v_y (start point a, vector v)
        # and |v|^2, each row contiguous in memory; _windows keeps the rows cut into windows.
        self._segment_rows: Array = np.stack([*self.points.T, *self._seg.T, self._seg_len**2])
        self._windows: dict[int, Array] = {}
        self.s: Array = np.concatenate([[0.0], np.cumsum(self._seg_len)[:-1]])
        self.length = float(self._seg_len.sum())

        # Tangent at sample i: from the previous sample to the next one, scaled to length 1.
        chord = nxt - np.roll(self.points, 1, axis=0)
        self.tangent: Array = chord / np.linalg.norm(chord, axis=1, keepdims=True)
        self.heading: Array = np.arctan2(self.tangent[:, 1], self.tangent[:, 0])
        self.normal: Array = np.stack([-self.tangent[:, 1], self.tangent[:, 0]], axis=1)

        half = self.width / 2.0
        self.left: Array = self.points + half * self.normal
        self.right: Array = self.points - half * self.normal
        self.left_segments: Array = np.stack([self.left, np.roll(self.left, -1, axis=0)], axis=1)
        self.right_segments: Array = np.stack([self.right, np.roll(self.right, -1, axis=0)], axis=1)

        if not 0.0 <= start_s0 < self.length:
            raise ValueError(f"start s0 must be in [0, {self.length:.1f}), got {start_s0}")
        self.start_s0 = float(start_s0)
        self.start_direction = int(start_direction)
        self._check_edges(n)

    def _check_edges(self, n: int) -> None:
        """Reject a road whose edges fold over or cross (a bend tighter than half the width).

        First test: the local bend radius ``r = step length / turn angle`` must exceed half the
        width, otherwise the inside edge is pushed past the bend's centre and flips direction.
        Second test: no edge segment may cross another edge segment (or the opposite edge).
        """
        turn = np.angle(np.exp(1j * np.diff(np.append(self.heading, self.heading[0]))))
        tightest = float(np.abs(turn).max() / self._seg_len.mean())  # 1 / radius, per metre
        if tightest * self.width / 2.0 >= 1.0:
            raise ValueError(
                f"track {self.name!r}: a bend of radius {1.0 / tightest:.1f} m is too tight for"
                f" a road {self.width:g} m wide (edge crosses itself)"
            )
        for label, edge, other in (
            ("left", self.left, None),
            ("right", self.right, None),
            ("left/right", self.left, self.right),
        ):
            pair = _crossing_pair(edge, edge if other is None else other, other is None)
            if pair is not None:
                raise ValueError(
                    f"track {self.name!r}: {label} edge crosses itself near samples {pair} of {n};"
                    " a bend is tighter than half the road width allows"
                )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Track":
        """Build a track from the parsed JSON dictionary of a track v1 or v2 file."""
        required = ("name", "version", "split", "centerline", "start")
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"track file is missing field(s): {', '.join(missing)}")
        start = data["start"]
        if not isinstance(start, dict) or "s0" not in start or "direction" not in start:
            raise ValueError("track 'start' must contain 's0' and 'direction'")
        return cls(
            name=data["name"],
            split=data["split"],
            corners=data["centerline"],
            width=data.get("width", DEFAULT_WIDTH),
            start_s0=start["s0"],
            start_direction=start["direction"],
            version=data["version"],
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "Track":
        """Load a track v1 or v2 JSON file."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def project(self, query: ArrayLike) -> Projection:
        """Find the nearest centreline point to each query point (global search).

        ``query`` has shape (2,) or (M, 2); the result always holds M values. Every centreline
        segment is tried; see :meth:`_project_among` for what is computed for each one. Use this
        when the car's previous position is unknown (at reset); otherwise
        :meth:`project_window` is faster.
        """
        q = self._as_points(query)
        return self._project_among(q, self._segment_rows[:, None, :], np.zeros(len(q), np.intp))

    def project_window(
        self, query: ArrayLike, near: ArrayLike, half_window: int = 15
    ) -> Projection:
        """Like :meth:`project`, but only try segments close to the car's previous segment.

        ``near`` holds, for each query point, the segment index found last time (the
        ``index`` field of an earlier :class:`Projection`). Only the ``2 * half_window + 1``
        segments around it (wrapping round the loop) are tried. A car moves at most about 1 m per
        step, roughly one segment, so the nearest point is always inside the window; and a car
        can never be matched to a distant stretch of road that happens to pass close by, which
        keeps progress from jumping.
        """
        q = self._as_points(query)
        near_idx = np.broadcast_to(np.asarray(near, dtype=np.intp), (len(q),)) % len(self.points)
        windows = self._windows.get(half_window)
        if windows is None:
            windows = self._windows[half_window] = self._make_windows(half_window)
        # Row i of windows[k] is row k of the segments i - half_window .. i + half_window.
        return self._project_among(q, windows[:, near_idx], near_idx - half_window)

    def _make_windows(self, half_window: int) -> Array:
        """Every segment's window, as a (5, N, 2 * half_window + 1) view of the segment rows.

        The rows are laid out once with ``half_window`` segments repeated at each end, so a
        window that wraps round the loop is also one contiguous stretch (task 12.3).
        """
        n = len(self.points)
        wrapped = self._segment_rows[:, np.arange(-half_window, n + half_window) % n]
        return np.lib.stride_tricks.sliding_window_view(wrapped, 2 * half_window + 1, axis=1)

    def point_at(self, s: ArrayLike) -> tuple[Array, Array, Array]:
        """Position and road heading at arc length ``s`` (any real numbers; wraps round the loop).

        Returns ``(x, y, heading)`` arrays. The point is found by moving a fraction
        ``u = (s - s_i) / |segment i|`` of the way along the segment that contains ``s``; the
        heading blends the tangents at its two ends in the same proportion.
        """
        s_ = np.atleast_1d(np.asarray(s, dtype=np.float64)) % self.length
        i = np.clip(np.searchsorted(self.s, s_, side="right") - 1, 0, len(self.points) - 1)
        u = (s_ - self.s[i]) / self._seg_len[i]
        pos = self.points[i] + u[:, None] * self._seg[i]
        heading = self._blend_heading(i, u)
        return pos[:, 0], pos[:, 1], heading

    @staticmethod
    def _as_points(query: ArrayLike) -> Array:
        q = np.atleast_2d(np.asarray(query, dtype=np.float64))
        if q.ndim != 2 or q.shape[1] != 2:
            raise ValueError(f"query must have shape (2,) or (M, 2), got {np.shape(query)}")
        return q

    def _blend_heading(self, idx: NDArray[np.intp], u: Array) -> Array:
        """Road heading a fraction ``u`` of the way along segment ``idx`` (tangents blended)."""
        t = (1.0 - u)[:, None] * self.tangent[idx] + u[:, None] * self.tangent[
            (idx + 1) % len(self.points)
        ]
        return np.arctan2(t[:, 1], t[:, 0])

    def _project_among(self, q: Array, rows: Array, first: NDArray[np.intp]) -> Projection:
        """Nearest centreline point for each of the M rows of ``q`` among its candidate segments
        (:func:`_project_rows` on this one track)."""
        return _project_rows(
            q,
            rows,
            first,
            len(self.points),
            0,
            self._seg,
            self.s,
            self._seg_len,
            self.tangent,
            self.length,
        )


def load_tracks(names: Sequence[str], tracks_dir: str | Path) -> tuple[Track, ...]:
    """The tracks ``names`` (each a file name without ``.json``, relative to ``tracks_dir``, such
    as ``train_loop_01`` or ``training/train_gentle_01``), loaded in the order given."""
    return tuple(Track.from_json(Path(tracks_dir) / f"{name}.json") for name in names)


def _project_rows(
    q: Array,
    rows: Array,
    first: NDArray[np.intp],
    n_points: int | NDArray[np.intp],
    base: int | NDArray[np.intp],
    seg: Array,
    s: Array,
    seg_len: Array,
    tangent: Array,
    length: float | Array,
) -> Projection:
    """Nearest centreline point for each of the M rows of ``q`` among its candidate segments.

    ``rows`` (5, M or 1, K) holds a_x, a_y, v_x, v_y and |v|^2 of the K candidates of each
    point, and ``first`` (M,) the index of each point's first candidate (the others follow
    it round the loop). For each query point q and candidate segment (from sample ``a`` to
    the next sample ``b``, v = b - a):

    1. How far along the segment is q? ``u = dot(q - a, v) / |v|^2``, clamped to [0, 1] so
       the nearest point stays on the segment.
    2. The nearest point is ``a + u v``; its distance to q is measured.

    The segment with the smallest distance wins. The result gives arc length
    ``s = s_a + u * |v|``; the lateral offset ``e`` (that distance, positive when q is
    left of the direction of travel, decided by the sign of the 2-D cross product of the
    segment direction with ``q - a``); and the road heading, a blend of the tangents at a
    and b.

    ``n_points`` (samples of the loop), ``base`` (where the loop's samples begin in ``seg``,
    ``s``, ``seg_len`` and ``tangent``) and ``length`` are one number for one track, or one per
    point for points on several tracks laid end to end (:class:`RoadSet`, limitation L7.6):
    every step is the same arithmetic on each point, so both give the same numbers.
    """
    a_x, a_y, v_x, v_y, squared = rows
    r_x, r_y = q[:, 0, None] - a_x, q[:, 1, None] - a_y  # q - a for every candidate
    u = np.clip((r_x * v_x + r_y * v_y) / squared, 0.0, 1.0)
    off_x, off_y = r_x - u * v_x, r_y - u * v_y  # from the nearest point to q
    dist = np.sqrt(off_x * off_x + off_y * off_y)
    best = np.argmin(dist, axis=1)
    pick = np.arange(len(q)), best
    idx = (first + best) % n_points
    u_best, d_best = u[pick], dist[pick]
    at = base + idx

    cross = seg[at, 0] * r_y[pick] - seg[at, 1] * r_x[pick]
    e = np.where(cross >= 0.0, d_best, -d_best)
    arc = s[at] + u_best * seg_len[at]
    blend = (1.0 - u_best)[:, None] * tangent[at] + u_best[:, None] * tangent[
        base + (idx + 1) % n_points
    ]
    return Projection(s=arc % length, e=e, heading=np.arctan2(blend[:, 1], blend[:, 0]), index=idx)


class RoadSet:
    """The centrelines of several tracks laid end to end, so that cars on different roads are
    projected onto their own road in one call (limitation L7.6).

    Track r's samples become rows ``base[r]`` to ``base[r] + n_r - 1`` of the joined arrays.
    For the windowed search, each track's segment rows are laid out with ``half_window``
    segments repeated at each end (as :meth:`Track._make_windows` does), one track after the
    other; window i of track r starts at ``window_base[r] + i``. A point on road r then sees
    exactly the candidates :meth:`Track.project_window` gives it, and :func:`_project_rows` does
    the same arithmetic, so every number equals the per-track one bit for bit.
    """

    def __init__(self, tracks: Sequence["Track"], half_window: int) -> None:
        self.tracks = tuple(tracks)
        if not self.tracks:
            raise ValueError("need at least one track")
        self.half_window = half_window
        n = np.array([len(t.points) for t in self.tracks], dtype=np.intp)
        self.n_points = n
        self.base = np.concatenate([[0], np.cumsum(n)[:-1]]).astype(np.intp)
        self.length = np.array([t.length for t in self.tracks])
        self._seg = np.concatenate([t._seg for t in self.tracks])
        self._seg_len = np.concatenate([t._seg_len for t in self.tracks])
        self.s = np.concatenate([t.s for t in self.tracks])
        self.tangent = np.concatenate([t.tangent for t in self.tracks])
        wrapped = [
            t._segment_rows[:, np.arange(-half_window, len(t.points) + half_window) % len(t.points)]
            for t in self.tracks
        ]
        widths = np.array([w.shape[1] for w in wrapped], dtype=np.intp)
        self.window_base = np.concatenate([[0], np.cumsum(widths)[:-1]]).astype(np.intp)
        self._windows = np.lib.stride_tricks.sliding_window_view(
            np.concatenate(wrapped, axis=1), 2 * half_window + 1, axis=1
        )

    def project_window(
        self, road: NDArray[np.intp], query: ArrayLike, near: ArrayLike
    ) -> Projection:
        """:meth:`Track.project_window` for points on several roads: point i lies on track
        ``road[i]`` and was last on its segment ``near[i]``."""
        q = Track._as_points(query)
        n = self.n_points[road]
        near_idx = np.broadcast_to(np.asarray(near, dtype=np.intp), (len(q),)) % n
        rows = self._windows[:, self.window_base[road] + near_idx]
        return _project_rows(
            q,
            rows,
            near_idx - self.half_window,
            n,
            self.base[road],
            self._seg,
            self.s,
            self._seg_len,
            self.tangent,
            self.length[road],
        )
