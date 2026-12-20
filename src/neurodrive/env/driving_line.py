"""The racing line: the straightest path round a track inside the road (limitation L5.3, ADR-112).

A car's grip limits its speed in a bend of radius r to v = sqrt(g * a_lat * r), so a path that
bends less is faster. The centreline uses none of the road's width; this module finds the path
that uses it. The racing experts (``env/experts.py``) drive along it. How far a *drive* really
went from the centreline is measured elsewhere (``experiment/racing_line.py``).

Symbols:

* p_i: centreline sample i (``Track.points``, about 1 m apart), n_i its unit normal to the left;
* e_i: the line's sideways *offset* at sample i, metres, positive = left, kept in [-h, +h];
* q_i = p_i + e_i n_i: the line;
* b_i = q_(i-1) - 2 q_i + q_(i+1): the *bend* at sample i, twice the distance of q_i from the
  midpoint of its neighbours (0 on a straight piece);
* J = sum of |b_i|^2 over the lap: the number made as small as possible.

Why squares: turning by the same amount in one bend of size 1 costs J = 1, spread over two bends
of size 0.5 it costs 0.5^2 + 0.5^2 = 0.5. So the smallest J spreads every bend over as many
metres as the road allows: a wide entry, the inside at the apex, a wide exit.

How it is found, projected gradient descent with momentum, coarse to fine:

1. Start on the centreline, e = 0, on points 8 m apart.
2. The slope of J with respect to e_i is 2 n_i . (b_(i-1) - 2 b_i + b_(i+1)): how J changes when
   the point moves to the left.
3. Move every offset against its slope. The step 1 / 32 is the largest that can never
   overshoot: J's curvature is at most 2 * 16, since one bend mixes its points with weights
   1, -2, 1 and (1 + 2 + 1)^2 = 16.
4. Clip every offset to [-h, +h]: the line stays inside the road.
5. Carry on a little in the direction of the last move (momentum), and drop the momentum
   whenever it points against the slope. Repeat until nothing moves more than ``TOLERANCE`` or
   ``MAX_ROUNDS`` rounds are done.
6. Repeat on points 4 m, 2 m and 1 m apart, each time starting from the last result.

It uses no random numbers, so one track and one h always give the same line.
"""

from weakref import WeakKeyDictionary

import numpy as np
from numpy.typing import NDArray

from neurodrive.env.track import Track

Array = NDArray[np.float64]

SPACINGS = (8, 4, 2, 1)  # in centreline samples (about metres), coarse to fine
MAX_ROUNDS = 4000  # per spacing
MIN_ROUNDS = 50  # the first rounds can move little before the momentum builds up
TOLERANCE = 1e-5  # metres: no offset moved more than this in a round
MIN_POINTS = 16  # a loop is never described by fewer points
STEP = 1.0 / 16.0  # on half the slope, so 1 / 32 on the slope of J

# The line of every track object still in use, by h: DAgger builds a new expert every round.
_FOUND: WeakKeyDictionary[Track, dict[float, Array]] = WeakKeyDictionary()


def bends(path: Array) -> Array:
    """b_i = q_(i-1) - 2 q_i + q_(i+1) for every point of a closed path, shape (N, 2).

    Example: the points (0, 0), (1, 0), (2, 1) give b = (0 - 2 + 2, 0 - 0 + 1) = (0, 1) at the
    middle one.
    """
    return np.roll(path, -1, axis=0) - 2.0 * path + np.roll(path, 1, axis=0)


def total_bend(path: Array) -> float:
    """J, the sum of |b_i|^2 over a closed path: what the racing line makes small."""
    return float(np.sum(bends(path) ** 2))


def _descend(points: Array, normals: Array, offsets: Array, h: float) -> Array:
    """Steps 2-5 of the module docstring at one spacing, from ``offsets``."""
    e, ahead, pace = offsets, offsets, 1.0
    for count in range(1, MAX_ROUNDS + 1):
        path = points + ahead[:, None] * normals
        slope = np.sum(bends(bends(path)) * normals, axis=1)  # half the slope of J
        new = np.clip(ahead - STEP * slope, -h, h)
        if np.sum((ahead - new) * (new - e)) > 0.0:
            pace = 1.0  # the momentum pushes uphill: start it again
        faster = (1.0 + np.sqrt(1.0 + 4.0 * pace * pace)) / 2.0
        ahead = new + (pace - 1.0) / faster * (new - e)
        moved = float(np.abs(new - e).max())
        e, pace = new, faster
        if moved < TOLERANCE and count >= MIN_ROUNDS:
            break
    return e


def racing_offsets(track: Track, max_offset: float) -> Array:
    """The racing line's offsets e_i (metres, left positive), one per centreline sample.

    ``max_offset`` is h >= 0; h = 0 gives the centreline. The result is read-only and remembered
    for as long as the track object exists.
    """
    h = float(max_offset)
    if not 0.0 <= h < track.width / 2.0:
        raise ValueError(f"max_offset must be in [0, {track.width / 2.0:g}) m, got {max_offset}")
    known = _FOUND.setdefault(track, {})
    if h not in known:
        n = len(track.points)
        offsets, at = np.zeros(1), np.zeros(1)
        for spacing in SPACINGS if h > 0.0 else (1,):
            if spacing > 1:
                count = max(n // spacing, MIN_POINTS)
                s = np.arange(count) * (track.length / count)
                x, y, heading = track.point_at(s)
                points = np.stack([x, y], axis=1)
                normals = np.stack([-np.sin(heading), np.cos(heading)], axis=1)
            else:
                s, points, normals = track.s, track.points, track.normal
            # The last result read at the new points, going once round the closed loop.
            start = np.interp(s, np.append(at, track.length), np.append(offsets, offsets[0]))
            offsets, at = (_descend(points, normals, start, h) if h > 0.0 else start), s
        offsets.flags.writeable = False
        known[h] = offsets
    return known[h]


def racing_line(track: Track, max_offset: float) -> Array:
    """The racing line's points q_i = p_i + e_i n_i, shape (N, 2), one per centreline sample."""
    return track.points + racing_offsets(track, max_offset)[:, None] * track.normal
