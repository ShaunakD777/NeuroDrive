"""Raycast sensors: how far is the nearest road edge in each of five directions?

Each car fires 5 rays from its centre, at +60, +30, 0, -30 and -60 degrees from its heading
(order: far-left to far-right; positive angles are to the left, counter-clockwise). A ray's
*reading* is the distance to the first road edge it hits, capped at ``RAY_RANGE`` = 50 m and
divided by 50, so every reading lies in [0, 1]: 0 means a wall right at the car, 1 means nothing
within range. Dividing by the range (*normalising*) keeps every network input on the same small
scale, whatever the units of the world.

Ray against segment, in words. A ray starts at point o and goes in unit direction d, so its points
are o + t*d for distance t >= 0. A wall segment runs from point a to point b; its points are
a + u*e for e = b - a and u between 0 and 1. They meet where o + t*d = a + u*e. With the 2-D cross
product cross(p, q) = p_x*q_y - p_y*q_x, solving gives

    t = cross(a - o, e) / cross(d, e)        u = cross(a - o, d) / cross(d, e)

and the ray hits the segment when t >= 0 and 0 <= u <= 1. If cross(d, e) is (nearly) zero the ray
is parallel to the wall and never hits it. The reading uses the smallest t over all segments.

Two numerical safeguards: u is allowed a tiny slack (``U_SLACK``) so a ray that passes exactly
through the shared corner of two neighbouring segments cannot slip between them, and "parallel"
means ``|cross(d, e)| < PARALLEL_EPS``.

All N cars are processed together as NumPy arrays (a single car is N = 1).

Only nearby walls, in the ray's direction (a speed-up that changes no reading). Testing every ray
against every wall costs N x 5 x S checks per step, and S is about 5,800 on a 2.9 km track. A
:class:`WallGrid` cuts that down in two ways, as a *broad phase* that throws away walls no ray can
reach before the exact *narrow phase* above runs on the rest:

* **Cells.** Square cells of side c (``GRID_CELL``, 10 m) cover the track. A ray starts at the
  car, so a car in a cell can only reach walls within ``RAY_RANGE`` (R = 50 m) of that cell.
* **Directions** (task 7.0b). The full turn is cut into H bins (``GRID_BINS``, 16, so
  delta = 22.5 degrees each); a ray with direction angle phi (the car's heading plus the ray's own
  angle, taken between 0 and 2 pi) belongs to bin floor(phi / delta). The *region* of a cell and
  a bin is every point that a ray of that bin, starting anywhere in the cell, can reach: the
  square smeared along a wedge of radius R between the bin's two edge angles (their Minkowski
  sum: every "square point + wedge point"). The wedge's arc is enclosed by the two lines that
  touch it at the edges, which meet at distance R / cos(delta / 2) on the middle angle, so the
  region is enclosed by a convex polygon.

Each (cell, bin) pair keeps its own list: every wall the polygon may touch. A wall is left off
only when a *separating axis* proves a gap: along one of the polygon's edge directions or the
wall's own direction, the "shadows" (projections) of wall and polygon are more than
``_GRID_MARGIN`` apart. Each bin is also widened by ``_BIN_SLACK`` on both sides. The two margins
keep a car exactly on a cell edge and a ray exactly on a bin edge safe from rounding. Every wall a
ray can hit is on its list (*conservative culling*), and every check that remains is the same
arithmetic as the full search, in the same order, so the readings are bit-for-bit those of the
full search (tests compare the two on every track). ``bins=1`` gives one list per cell with no
direction, the grid before task 7.0b (slightly tighter). A car outside the grid is more than 50 m
from every wall and sees nothing. Each ray then tests exactly the walls on its own list, and keeps
its smallest t. The rays are taken in blocks whose (ray, wall) tests form one flat array (no
padding to the longest list), and t is worked out only where u says the wall is hit (task 12.3).
"""

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from neurodrive.env.track import Track

if TYPE_CHECKING:  # only for the type hint of observe(); world.py is not imported at run time
    from neurodrive.env.world import World

Array = NDArray[np.float64]

RAY_ANGLES: Array = np.radians([60.0, 30.0, 0.0, -30.0, -60.0])  # relative to heading, radians
RAY_RANGE = 50.0  # metres; farther hits read as "nothing"
U_SLACK = 1e-9
PARALLEL_EPS = 1e-12
GRID_CELL = 10.0  # metres: side of a WallGrid cell (25 m before task 7.0b)
GRID_BINS = 16  # ray-direction bins of a WallGrid, 22.5 degrees each (task 7.0b)
_GRID_MARGIN = 1e-6  # metres: the smallest gap that lets a wall be left off a list
_BIN_SLACK = 1e-9  # radians added to both edges of every bin, against rounding of the angle
_RAY_BLOCK = 512  # rays tested together (task 12.3: 128; 512 since the bands of L7.6)
# Distance bands of an edge grid (limitation L7.6): (inner, outer, cell side) in metres. A ray
# searches the first band, and only if it hit nothing there the next one, and so on.
EDGE_BANDS: tuple[tuple[float, float, float], ...] = (
    (0.0, 20.0, 5.0),
    (20.0, RAY_RANGE, 10.0),
)
_INNER_SLACK = 1e-3  # metres: a band's inner edge is drawn this much closer, against rounding
_EDGE_GRID_CACHE_SIZE = 32  # tracks whose edge grids edge_grid() keeps per process


def _read_only(a: NDArray) -> NDArray:
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class WallGrid:
    """Walls sorted into (cell, ray-direction bin) lists, so each ray only tests reachable walls.

    ``starts`` and ``vectors`` hold every wall's start point a and vector e = b - a, plus one
    zero-length dummy wall at index S that no ray can hit (it is "parallel" to every ray). The
    cell of a car at (x, y) is column floor((x - x0) / c) and row floor((y - y0) / c) of a grid of
    ``nx`` by ``ny`` cells whose corner is ``origin`` = (x0, y0); list number
    (column * ny + row) * bins + bin belongs to that cell and a ray direction bin, and the last
    list (always empty) to cars outside the grid. The lists are stored one after another in
    ``walls``; list k is ``walls[offsets[k]:offsets[k + 1]]`` (a ragged list: no padding).
    ``reach`` is the longest ray the grid was built for. All arrays are read-only.
    """

    starts: Array
    vectors: Array
    origin: Array
    cell: float
    nx: int
    ny: int
    bins: int
    offsets: NDArray[np.intp]
    walls: NDArray[np.intp]
    reach: float
    columns: Array  # (4, S + 1): a_x, a_y, e_x, e_y of every wall, each row contiguous in memory
    inner: float = 0.0  # metres: only walls a ray can hit at least this far away are listed
    bands: "tuple[WallGrid, ...]" = ()  # the same walls in distance bands (limitation L7.6)

    @property
    def n_walls(self) -> int:
        """Number of real walls (the dummy not counted)."""
        return len(self.starts) - 1

    @property
    def list_lengths(self) -> NDArray[np.intp]:
        """How many walls each (cell, bin) list holds, the outside list last."""
        return np.diff(self.offsets)

    @property
    def longest_list(self) -> int:
        """The most walls any single ray can have to test."""
        return int(self.list_lengths.max(initial=0))

    def lists(self, x: Array, y: Array, heading: Array) -> NDArray[np.intp]:
        """List number of every ray, shape (N, R): its car's cell and its direction's bin.

        ``x`` and ``y`` have shape (N,), ``heading`` (N, R) holds absolute ray angles in radians.
        """
        col = np.floor((x - self.origin[0]) / self.cell)
        row = np.floor((y - self.origin[1]) / self.cell)
        inside = (col >= 0) & (col < self.nx) & (row >= 0) & (row < self.ny)
        cell = np.where(inside, col * self.ny + row, 0).astype(np.intp)
        width = 2.0 * np.pi / self.bins
        # mod gives [0, 2 pi]; a value rounded up to 2 pi wraps to bin 0, whose edges are widened
        b = np.floor(np.mod(heading, 2.0 * np.pi) / width).astype(np.intp) % self.bins
        outside = self.nx * self.ny * self.bins
        return np.where(inside[:, None], cell[:, None] * self.bins + b, outside)

    def nearest(self, x: Array, y: Array, heading: Array) -> Array:
        """Distance from every car along every ray to the nearest listed wall, shape (N, R).

        Infinity where a ray hits no wall of its list. Rays are numbered row by row over (N, R)
        and taken ``_RAY_BLOCK`` at a time; a block's (ray, wall) tests form one flat array,
        grouped by ray. For each test, with d the ray's unit direction, o the car's position and
        a and e the wall's start and vector:

        1. u = cross(a - o, d) / cross(d, e): where along the wall the ray's line passes.
        2. Only the few tests with u on the wall (about 1 in 20) go on: parallel walls are
           dropped, and t = cross(a - o, e) / cross(d, e) is the distance.
        3. Each ray keeps its smallest t >= 0.

        The numbers come from the same operations in the same order as :func:`_hit_distance`, so
        every reading equals the full search's bit for bit; only the order of the tests differs
        (task 12.3: computing t for every test and masking afterwards took 2-3 times as long).
        """
        return _by_bands(self, lambda grid: grid.lists(x, y, heading), x, y, heading)


def _by_bands(
    grid: Any, lists_of: Callable[[Any], NDArray[np.intp]], x: Array, y: Array, heading: Array
) -> Array:
    """Nearest wall of every ray, shape (N, R), searched band by band (limitation L7.6).

    ``grid`` is a :class:`WallGrid` or a :class:`RoadGrids`; ``lists_of(g)`` gives the (N, R)
    list numbers of grid g. Without bands it is one search of ``grid``'s own lists. With bands
    r_0 = 0 < r_1 < ... < r_B (each band k a grid listing every wall a ray can hit at a distance
    between r_(k-1) and r_k):

    1. Every ray searches band 1's list.
    2. A ray whose shortest hit t is at most r_1 is done; the others search band 2, and so on.

    Why the answer is the full search's number, bit for bit: a ray hits a straight wall at most
    once, at one distance t. A ray reaches band k only if no wall hit it within r_(k-1) (all of
    those were on the earlier lists). Every wall it hits between r_(k-1) and r_k is on band k's
    list, so if band k's shortest hit is at most r_k, it is the shortest of all, worked out with
    the same arithmetic on the same wall. A ray that finds nothing within the last band's reach
    sees nothing within range, which :func:`ray_distances` caps to the range anyway. Most rays
    hit a road edge within 10 m (51 % in a ten-road generation) and short bands hold few walls,
    so far fewer tests are made.
    """
    o_x, o_y = np.repeat(x, heading.shape[1]), np.repeat(y, heading.shape[1])
    flat = heading.ravel()
    if not grid.bands:
        key = lists_of(grid).ravel()
        return _nearest_on_lists(
            key, grid.offsets, grid.walls, grid.columns, o_x, o_y, flat
        ).reshape(heading.shape)
    out = np.full(len(flat), np.inf)
    left = np.arange(len(flat))
    for band in grid.bands:
        key = lists_of(band).ravel()[left]
        t = _nearest_on_lists(
            key, band.offsets, band.walls, grid.columns, o_x[left], o_y[left], flat[left]
        )
        out[left] = t
        left = left[~(t <= band.reach)]
        if not len(left):
            break
    return out.reshape(heading.shape)


def _nearest_on_lists(
    key: NDArray[np.intp],
    offsets: NDArray[np.intp],
    walls: NDArray[np.intp],
    columns: Array,
    o_x: Array,
    o_y: Array,
    heading: Array,
) -> Array:
    """The narrow phase of :meth:`WallGrid.nearest` for M rays whose list numbers are known.

    Ray m starts at (``o_x[m]``, ``o_y[m]``) with direction angle ``heading[m]`` and tests list
    ``key[m]`` of ``offsets`` / ``walls``, whose wall numbers index the columns a_x, a_y, e_x,
    e_y of ``columns``. Returns shape (M,). Shared by :class:`WallGrid` and :class:`RoadGrids`
    and by both passes (limitation L7.6), so all do the same arithmetic.
    """
    begin = offsets[key]
    count = offsets[key + 1] - begin
    d_x, d_y = np.cos(heading), np.sin(heading)
    a_x, a_y, e_x, e_y = columns
    nearest = np.full(len(key), np.inf)
    for at in range(0, len(key), _RAY_BLOCK):
        rays = slice(at, at + _RAY_BLOCK)
        n = count[rays]  # walls on each ray's list
        end = np.cumsum(n)  # one past each ray's last test
        if end[-1] == 0:
            continue
        wall = np.repeat(begin[rays] - (end - n), n)
        wall += np.arange(end[-1])
        wall = walls.take(wall)
        dx, dy = np.repeat(d_x[rays], n), np.repeat(d_y[rays], n)
        wx, wy = a_x.take(wall), a_y.take(wall)
        wx -= np.repeat(o_x[rays], n)  # w = a - o
        wy -= np.repeat(o_y[rays], n)
        ex, ey = e_x.take(wall), e_y.take(wall)
        denom = dx * ey - dy * ex
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            u = (wx * dy - wy * dx) / denom  # inf or nan for a parallel wall
        hit = np.flatnonzero((u >= -U_SLACK) & (u <= 1.0 + U_SLACK))
        hit = hit[np.abs(denom[hit]) >= PARALLEL_EPS]
        t = (wx[hit] * ey[hit] - wy[hit] * ex[hit]) / denom[hit]
        ahead = t >= 0.0
        ray = at + np.searchsorted(end, hit[ahead], side="right")
        np.minimum.at(nearest, ray, t[ahead])
    return nearest


def _cross(p: Array, q: Array) -> float:
    return float(p[0] * q[1] - p[1] * q[0])


def _hull(points: Array) -> Array:
    """The convex hull of 2-D points, corners counter-clockwise (Andrew's monotone chain)."""
    pts = points[np.lexsort((points[:, 1], points[:, 0]))]

    def chain(seq: Array) -> list[Array]:
        out: list[Array] = []
        for q in seq:
            while len(out) >= 2 and _cross(out[-1] - out[-2], q - out[-2]) <= 0:
                out.pop()
            out.append(q)
        return out

    lower, upper = chain(pts), chain(pts[::-1])
    return np.array(lower[:-1] + upper[:-1])


def _region(cell: float, reach: float, bins: int, h: int, inner: float = 0.0) -> Array:
    """Corners of a convex polygon holding every point a ray of bin ``h`` reaches from the cell.

    The cell is the square from (0, 0) to (c, c). With ``bins=1`` the rays go anywhere, and the
    polygon is the square widened by ``reach`` on every side. Otherwise the wedge of bin ``h``
    (edge angles lo and hi, each pushed out by ``_BIN_SLACK``) is enclosed by the quadrilateral
    0, R(cos lo, sin lo), R / cos((hi - lo) / 2) (cos mid, sin mid), R(cos hi, sin hi), and the
    polygon is the hull of every square corner plus every quadrilateral corner. With ``inner``
    r_0 > 0 only the points from r_0 to R matter (a band, limitation L7.6): the corner 0 becomes
    the two points r_0 (cos lo, sin lo) and r_0 (cos hi, sin hi), with r_0 drawn
    ``_INNER_SLACK`` closer; the straight line between them passes inside the inner arc.
    """
    square = np.array([[0.0, 0.0], [cell, 0.0], [cell, cell], [0.0, cell]])
    if bins == 1:
        r = reach
        fan = np.array([[-r, -r], [r, -r], [r, r], [-r, r]])
    else:
        width = 2.0 * np.pi / bins
        lo, hi = h * width - _BIN_SLACK, (h + 1) * width + _BIN_SLACK
        mid, far = (lo + hi) / 2.0, reach / np.cos((hi - lo) / 2.0)
        near = max(inner - _INNER_SLACK, 0.0)
        start = (
            [[0.0, 0.0]]
            if near == 0.0
            else [[near * np.cos(lo), near * np.sin(lo)], [near * np.cos(hi), near * np.sin(hi)]]
        )
        fan = np.array(
            start
            + [
                [reach * np.cos(lo), reach * np.sin(lo)],
                [far * np.cos(mid), far * np.sin(mid)],
                [reach * np.cos(hi), reach * np.sin(hi)],
            ]
        )
    return _hull((square[:, None, :] + fan[None, :, :]).reshape(-1, 2))


def wall_grid(
    segments: ArrayLike,
    reach: float = RAY_RANGE,
    cell: float = GRID_CELL,
    bins: int = GRID_BINS,
    inner: float = 0.0,
) -> WallGrid:
    """Build a :class:`WallGrid` for walls of shape (S, 2, 2) and rays up to ``reach`` metres.

    With ``inner`` > 0 (a distance band, limitation L7.6) a wall is listed only if a ray could hit
    it at a distance between ``inner`` and ``reach``; the regions of step 3 leave out what lies
    nearer (:func:`_region`).

    1. Cover the walls' bounding box, widened by ``reach`` on every side, with square cells of
       side ``cell``.
    2. Pair every wall with each cell whose square, widened by ``reach``, overlaps the wall's
       bounding box (only those cells can reach it).
    3. For every bin, take the region polygon of a cell at (0, 0) (:func:`_region`); the region
       of any other cell is the same polygon moved by that cell's corner.
    4. Keep a (wall, cell) pair in the bin's list unless a separating axis shows a gap of more
       than ``_GRID_MARGIN``: the wall's own direction, then each of the polygon's edge
       directions. Each test looks only at the pairs the earlier ones left (task 12.3).
    5. Sort the kept pairs by list number and wall number into one ragged list.

    ``bins`` is 1 (no directions) or at least 4 (a wedge of 90 degrees or less); a band needs
    bins.
    """
    seg = np.asarray(segments, dtype=np.float64)
    if seg.ndim != 3 or seg.shape[1:] != (2, 2):
        raise ValueError(f"segments must have shape (S, 2, 2), got {seg.shape}")
    if not (reach > 0 and cell > 0):
        raise ValueError("reach and cell must be positive")
    if isinstance(bins, bool) or not isinstance(bins, int) or not (bins == 1 or bins >= 4):
        raise ValueError(f"bins must be 1 or a whole number >= 4, got {bins!r}")
    if not 0.0 <= inner < reach or (inner > 0 and bins == 1):
        raise ValueError("inner must lie in [0, reach), and a band (inner > 0) needs bins >= 4")
    n_seg = len(seg)
    lo = seg.min(axis=1) if n_seg else np.zeros((0, 2))  # (S, 2) box corners
    hi = seg.max(axis=1) if n_seg else np.zeros((0, 2))
    origin = (lo.min(axis=0) if n_seg else np.zeros(2)) - reach
    top = (hi.max(axis=0) if n_seg else np.zeros(2)) + reach
    nx, ny = (max(1, int(np.ceil(span / cell))) for span in top - origin)
    n_lists = nx * ny * bins + 1  # the last list: outside the grid

    # 2. (wall, cell) pairs: for each wall the block of cells its widened box touches.
    widen = reach + _GRID_MARGIN

    def cell_index(v: Array, axis: int, size: int) -> NDArray[np.intp]:
        return np.clip(np.floor((v - origin[axis]) / cell), 0, size - 1).astype(np.intp)

    first_col, last_col = cell_index(lo[:, 0] - widen, 0, nx), cell_index(hi[:, 0] + widen, 0, nx)
    first_row, last_row = cell_index(lo[:, 1] - widen, 1, ny), cell_index(hi[:, 1] + widen, 1, ny)
    n_rows = last_row - first_row + 1
    per_wall = (last_col - first_col + 1) * n_rows
    wall = np.repeat(np.arange(n_seg), per_wall)
    local = np.arange(len(wall)) - np.repeat(np.cumsum(per_wall) - per_wall, per_wall)
    col = first_col[wall] + local // n_rows[wall]
    row = first_row[wall] + local % n_rows[wall]
    corner_x, corner_y = origin[0] + col * cell, origin[1] + row * cell
    ax, ay = seg[wall, 0, 0] - corner_x, seg[wall, 0, 1] - corner_y  # ends, relative to the cell
    bx, by = seg[wall, 1, 0] - corner_x, seg[wall, 1, 1] - corner_y
    ex, ey = seg[:, 1, 0] - seg[:, 0, 0], seg[:, 1, 1] - seg[:, 0, 1]
    length = np.hypot(ex, ey)
    safe = np.where(length > 0, length, 1.0)
    wall_nx, wall_ny = -ey / safe, ex / safe  # each wall's unit normal
    wall_proj = ax * wall_nx[wall] + ay * wall_ny[wall]
    has_axis = (length > 0)[wall]  # a zero-length wall has no direction of its own

    keys, kept = [], []
    for h in range(bins):
        poly = _region(cell, reach, bins, h, inner)
        p = np.outer(wall_nx, poly[:, 0]) + np.outer(wall_ny, poly[:, 1])  # 4a. the wall's normal
        separated = has_axis & (p.min(axis=1)[wall] > wall_proj + _GRID_MARGIN)
        separated |= has_axis & (p.max(axis=1)[wall] < wall_proj - _GRID_MARGIN)
        left = np.flatnonzero(~separated)
        for e_x, e_y in np.roll(poly, -1, axis=0) - poly:  # 4b. the polygon's edge normals
            norm = np.hypot(e_x, e_y)
            n_x, n_y = e_y / norm, -e_x / norm
            p = poly @ np.array([n_x, n_y])
            pa = ax[left] * n_x + ay[left] * n_y
            pb = bx[left] * n_x + by[left] * n_y
            separated = np.minimum(pa, pb) > p.max() + _GRID_MARGIN
            separated |= np.maximum(pa, pb) < p.min() - _GRID_MARGIN
            left = left[~separated]
        keys.append((col[left] * ny + row[left]) * bins + h)
        kept.append(wall[left])
    key = np.concatenate(keys).astype(np.intp)
    walls = np.concatenate(kept).astype(np.intp)
    order = np.lexsort((walls, key))  # 5. by list, then by wall number
    counts = np.bincount(key[order], minlength=n_lists)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.intp)

    dummy = np.zeros((1, 2))
    starts = np.concatenate([seg[:, 0, :], dummy])
    vectors = np.concatenate([seg[:, 1, :] - seg[:, 0, :], dummy])
    return WallGrid(
        starts=_read_only(starts),
        vectors=_read_only(vectors),
        origin=_read_only(origin),
        cell=float(cell),
        nx=nx,
        ny=ny,
        bins=bins,
        offsets=_read_only(offsets),
        walls=_read_only(walls[order]),
        reach=float(reach),
        inner=float(inner),
        columns=_read_only(np.ascontiguousarray(np.concatenate([starts, vectors], axis=1).T)),
    )


def edge_segments(track: Track) -> Array:
    """All road-edge segments of ``track`` as one array of shape (S, 2, 2): (start, end) points."""
    return np.concatenate([track.left_segments, track.right_segments], axis=0)


_EDGE_GRIDS: dict[bytes, WallGrid] = {}


def _grid_key(track: Track) -> bytes:
    """SHA-256 checksum of ``track``'s edge coordinates, the key of its kept grid."""
    segments = np.ascontiguousarray(edge_segments(track))
    return hashlib.sha256(segments.tobytes() + str(segments.shape).encode()).digest()


def edge_grid(track: Track) -> WallGrid:
    """The road edges of ``track`` as a :class:`WallGrid`, the fast form for ray casting.

    Building one takes about a second (several for a 2.9 km track), and the episode runner,
    random search and the live session ask for one each time they start, so the grid of each
    track is built once per process and kept: the key is a SHA-256 checksum of the edge
    coordinates, so a changed track gets a new grid. At most ``_EDGE_GRID_CACHE_SIZE`` grids are
    kept (the oldest is dropped first). The grid's arrays are read-only, so sharing it is safe.
    Since limitation L7.6 it also holds the same walls in the distance bands of ``EDGE_BANDS``,
    which give the same readings with far fewer tests (:func:`_by_bands`).
    """
    key = _grid_key(track)
    grid = _EDGE_GRIDS.get(key)
    if grid is None:
        grid = _build_edge_grid(track)
        if len(_EDGE_GRIDS) >= _EDGE_GRID_CACHE_SIZE:
            _EDGE_GRIDS.pop(next(iter(_EDGE_GRIDS)))
        _EDGE_GRIDS[key] = grid
    return grid


@dataclass(frozen=True)
class RoadGrids:
    """The wall grids of K roads joined into one, so the rays of cars on different roads are
    cast in one call (limitation L7.6).

    A GA generation on ten roads used to cast its rays road by road: ten small calls per step,
    each paying the same fixed cost. Here the K grids' lists and walls are laid end to end:
    road r's list k becomes list ``list_base[r] + k``, and its wall j becomes column
    ``wall_base[r] + j``. A car on road r finds its list exactly as :meth:`WallGrid.lists` does,
    with that road's grid corner and size, and tests exactly the same walls with the same
    arithmetic (:func:`_nearest_on_lists`), so every reading equals the per-road one bit for bit.
    Every grid must have the same cell size and number of bins. When every grid has the same
    distance bands, only the bands' lists are joined: the full lists are never searched then, and
    leaving them out saves memory (the top level keeps no lists of its own). All arrays are
    read-only.
    """

    origin_x: Array  # (K,): x0 of each road's grid
    origin_y: Array  # (K,)
    nx: NDArray[np.intp]  # (K,)
    ny: NDArray[np.intp]  # (K,)
    list_base: NDArray[np.intp]  # (K,): number of road r's first list in the joined lists
    offsets: NDArray[np.intp]
    walls: NDArray[np.intp]
    columns: Array  # (4, total walls including every grid's dummy)
    cell: float
    bins: int
    reach: float
    bands: "tuple[RoadGrids, ...]" = ()  # the joined distance bands, if every grid has the same

    @classmethod
    def join(cls, grids: Sequence[WallGrid]) -> "RoadGrids":
        """Lay the K grids end to end (see the class docstring)."""
        grids = tuple(grids)
        if not grids:
            raise ValueError("need at least one grid")
        first = grids[0]
        if any(g.cell != first.cell or g.bins != first.bins for g in grids):
            raise ValueError("every grid must have the same cell size and number of bins")
        banded = all(g.bands for g in grids) and all(
            len(g.bands) == len(first.bands) for g in grids
        )
        bands = (
            tuple(cls.join(same) for same in zip(*(g.bands for g in grids), strict=True))
            if banded
            else ()
        )
        n_columns = np.array([g.columns.shape[1] for g in grids], dtype=np.intp)
        wall_base = np.concatenate([[0], np.cumsum(n_columns)[:-1]]).astype(np.intp)
        if banded:  # the bands hold every list a search reads
            n_lists = np.zeros(len(grids), dtype=np.intp)
            offsets, walls = np.zeros(1, dtype=np.intp), np.zeros(0, dtype=np.intp)
        else:
            n_lists = np.array([len(g.offsets) - 1 for g in grids], dtype=np.intp)
            test_base = np.concatenate([[0], np.cumsum([len(g.walls) for g in grids])[:-1]])
            offsets = np.concatenate(
                [g.offsets[:-1] + b for g, b in zip(grids, test_base, strict=True)]
                + [[sum(len(g.walls) for g in grids)]]
            ).astype(np.intp)
            walls = np.concatenate(
                [g.walls + b for g, b in zip(grids, wall_base, strict=True)]
            ).astype(np.intp)
        list_base = np.concatenate([[0], np.cumsum(n_lists)[:-1]]).astype(np.intp)
        return cls(
            origin_x=_read_only(np.array([g.origin[0] for g in grids])),
            origin_y=_read_only(np.array([g.origin[1] for g in grids])),
            nx=_read_only(np.array([g.nx for g in grids], dtype=np.intp)),
            ny=_read_only(np.array([g.ny for g in grids], dtype=np.intp)),
            list_base=_read_only(list_base),
            offsets=_read_only(offsets),
            walls=_read_only(walls),
            columns=_read_only(np.ascontiguousarray(np.concatenate([g.columns for g in grids], 1))),
            cell=first.cell,
            bins=first.bins,
            reach=min(g.reach for g in grids),
            bands=bands,
        )

    def lists(self, road: NDArray[np.intp], x: Array, y: Array, heading: Array) -> NDArray[np.intp]:
        """Joined list number of every ray, shape (N, R): :meth:`WallGrid.lists` on each car's
        own road ``road[i]``, plus that road's ``list_base``."""
        col = np.floor((x - self.origin_x[road]) / self.cell)
        row = np.floor((y - self.origin_y[road]) / self.cell)
        nx, ny = self.nx[road], self.ny[road]
        inside = (col >= 0) & (col < nx) & (row >= 0) & (row < ny)
        cell = np.where(inside, col * ny + row, 0).astype(np.intp)
        width = 2.0 * np.pi / self.bins
        b = np.floor(np.mod(heading, 2.0 * np.pi) / width).astype(np.intp) % self.bins
        outside = nx * ny * self.bins
        local = np.where(inside[:, None], cell[:, None] * self.bins + b, outside[:, None])
        return local + self.list_base[road][:, None]

    def nearest(self, road: NDArray[np.intp], x: Array, y: Array, heading: Array) -> Array:
        """Distance from every car along every ray to the nearest wall of its own road's list,
        shape (N, R); infinity where none is hit. The same as :meth:`WallGrid.nearest`."""
        return _by_bands(self, lambda grids: grids.lists(road, x, y, heading), x, y, heading)


def _build_edge_grid(track: Track) -> WallGrid:
    """The full grid of ``track``'s edges with its distance bands (``EDGE_BANDS``)."""
    segments = np.ascontiguousarray(edge_segments(track))
    bands = tuple(
        wall_grid(segments, reach=outer, cell=side, inner=inner)
        for inner, outer, side in EDGE_BANDS
    )
    return replace(wall_grid(segments), bands=bands)


_ROAD_GRIDS: dict[tuple[bytes, ...], RoadGrids] = {}


def road_grids(roads: Sequence[Track]) -> RoadGrids:
    """The edge grids of ``roads`` joined into one :class:`RoadGrids`, kept per process like
    :func:`edge_grid` (the key is the roads' edge checksums, in order). A road's own grid is
    taken from :func:`edge_grid`'s store when it is there; otherwise it is built only to be
    joined and not kept, so the walls are held once."""
    keys = tuple(_grid_key(road) for road in roads)
    joined = _ROAD_GRIDS.get(keys)
    if joined is None:
        grids = [
            _EDGE_GRIDS.get(k) or _build_edge_grid(r) for k, r in zip(keys, roads, strict=True)
        ]
        joined = RoadGrids.join(grids)
        if len(_ROAD_GRIDS) >= _EDGE_GRID_CACHE_SIZE:
            _ROAD_GRIDS.pop(next(iter(_ROAD_GRIDS)))
        _ROAD_GRIDS[keys] = joined
    return joined


def ray_distances(
    segments: ArrayLike | WallGrid | RoadGrids,
    x: ArrayLike,
    y: ArrayLike,
    psi: ArrayLike,
    angles: ArrayLike = RAY_ANGLES,
    max_range: float = RAY_RANGE,
    road: ArrayLike | None = None,
) -> Array:
    """Distance in metres from each car along each ray to the nearest wall, capped at ``max_range``.

    ``segments`` has shape (S, 2, 2) (start and end point of each wall), or is a :class:`WallGrid`
    of them, which gives the same numbers faster, or a :class:`RoadGrids` of several roads, for
    which ``road`` (N,) names each car's road. ``x``, ``y`` and ``psi`` (heading, radians) hold
    the N cars' poses (scalars allowed). ``angles`` are the ray angles relative to the heading.
    The result has shape (N, number of rays); a ray that hits nothing within range returns
    ``max_range``.
    """
    grid = segments if isinstance(segments, WallGrid | RoadGrids) else None
    if grid is None:
        seg = np.asarray(segments, dtype=np.float64)
        if seg.ndim != 3 or seg.shape[1:] != (2, 2):
            raise ValueError(f"segments must have shape (S, 2, 2), got {seg.shape}")
    elif max_range > grid.reach:
        raise ValueError(f"the WallGrid was built for rays up to {grid.reach} m, not {max_range}")
    if isinstance(grid, RoadGrids) and road is None:
        raise ValueError("RoadGrids need the road of every car")
    x_, y_, psi_ = np.broadcast_arrays(*(np.atleast_1d(np.asarray(a, float)) for a in (x, y, psi)))
    if x_.ndim != 1:
        raise ValueError("x, y and psi must be scalars or 1-D")
    rays = np.asarray(angles, dtype=np.float64)

    heading = psi_[:, None] + rays[None, :]  # (N, R) absolute ray angles

    if isinstance(grid, RoadGrids):  # every ray tests its own road's list only
        roads_ = np.broadcast_to(np.asarray(road, dtype=np.intp), x_.shape)
        nearest = grid.nearest(roads_, x_, y_, heading)
    elif grid is None:  # every car tests every wall: (N, R, 1) rays against (1, 1, S) walls
        a = seg[:, 0, :]  # segment start points (S, 2)
        e = seg[:, 1, :] - a  # segment vectors (S, 2)
        a_x, a_y, e_x, e_y = (v[None, None, :] for v in (a[:, 0], a[:, 1], e[:, 0], e[:, 1]))
        d_x, d_y = np.cos(heading)[..., None], np.sin(heading)[..., None]
        w_x, w_y = a_x - x_[:, None, None], a_y - y_[:, None, None]  # a - o, shape (N, 1, S)
        t = _hit_distance(d_x, d_y, w_x, w_y, e_x, e_y)  # (N, R, S)
        nearest = t.min(axis=2) if t.shape[2] else np.full(heading.shape, np.inf)
    else:  # each ray tests its own list only
        nearest = grid.nearest(x_, y_, heading)
    # + 0.0 turns a distance of -0.0 into +0.0 and leaves every other number as it is. A car whose
    # origin lies exactly on two walls gets t = -0.0 from one and +0.0 from the other, and which
    # one the minimum keeps depended on the order the walls were tested in, so the grid and the
    # full search could differ in the sign bit of a zero.
    return np.minimum(nearest, max_range) + 0.0


def _hit_distance(d_x: Array, d_y: Array, w_x: Array, w_y: Array, e_x: Array, e_y: Array) -> Array:
    """t for every ray-wall pair that hits, infinity for every miss (any matching shapes).

    d is the ray's unit direction, w = a - o the wall's start seen from the ray's origin, e the
    wall's vector. The full search calls it; :meth:`WallGrid.nearest` does the same operations in
    the same order, but computes t only for the walls whose u fits, so their numbers are equal
    (the tests compare them bit for bit).
    """
    denom = d_x * e_y - d_y * e_x  # cross(d, e)
    parallel = np.abs(denom) < PARALLEL_EPS
    safe = np.where(parallel, 1.0, denom)
    t = (w_x * e_y - w_y * e_x) / safe  # cross(a - o, e) / cross(d, e)
    u = (w_x * d_y - w_y * d_x) / safe  # cross(a - o, d) / cross(d, e)
    hit = ~parallel & (t >= 0.0) & (u >= -U_SLACK) & (u <= 1.0 + U_SLACK)
    return np.where(hit, t, np.inf)


def ray_readings(
    segments: ArrayLike | WallGrid | RoadGrids,
    x: ArrayLike,
    y: ArrayLike,
    psi: ArrayLike,
    angles: ArrayLike = RAY_ANGLES,
    max_range: float = RAY_RANGE,
    road: ArrayLike | None = None,
) -> Array:
    """Normalised sensor readings in [0, 1]: :func:`ray_distances` divided by ``max_range``."""
    return ray_distances(segments, x, y, psi, angles, max_range, road) / max_range


# The observation contract, frozen at task 2.5 (ADR-005, ARCHITECTURE §6.4). Changing the number,
# order, meaning or scaling of these inputs needs a new ADR and a new version.
OBSERVATION_VERSION = "v1"
OBSERVATION_NAMES = (
    "ray_far_left",  # o1: +60 degrees
    "ray_left",  # o2: +30 degrees
    "ray_centre",  # o3: straight ahead
    "ray_right",  # o4: -30 degrees
    "ray_far_right",  # o5: -60 degrees
    "speed",  # o6: v / v_max
    "heading_error",  # o7: wrap(psi - road heading) / pi
)
OBSERVATION_SIZE = len(OBSERVATION_NAMES)  # 5 ray readings + normalised speed and heading error


def wrap_angle(angle: ArrayLike) -> Array:
    """Wrap angles (radians) into (-pi, pi]: add or subtract whole turns of 2*pi as needed."""
    a = np.asarray(angle, dtype=np.float64)
    return np.pi - np.mod(np.pi - a, 2.0 * np.pi)


def build_observation(
    segments: ArrayLike | WallGrid | RoadGrids,
    x: ArrayLike,
    y: ArrayLike,
    psi: ArrayLike,
    v: ArrayLike,
    road_heading: ArrayLike,
    v_max: float,
    road: ArrayLike | None = None,
) -> Array:
    """The 7-number observation of every car (observation v1, ARCHITECTURE §6.4), shape (N, 7).

    Symbols: ``psi`` is the car's heading, ``road_heading`` the road direction at the car's
    nearest centreline point, ``v`` the speed and ``v_max`` the top speed.

    * o1 .. o5: the five ray readings in [0, 1], ordered far-left to far-right.
    * o6 = v / v_max, in [0, 1].
    * o7 = wrap(psi - road_heading) / pi, in (-1, 1]; positive means the car points to the left
      of the road direction.

    With a :class:`RoadGrids` of several roads, ``road`` names each car's road (limitation L7.6).
    """
    readings = ray_readings(segments, x, y, psi, road=road)
    n = readings.shape[0]
    speed = np.broadcast_to(np.asarray(v, dtype=np.float64), (n,)) / v_max
    heading_error = wrap_angle(np.asarray(psi) - np.asarray(road_heading)) / np.pi
    return np.column_stack([readings, speed, np.broadcast_to(heading_error, (n,))])


def observe(world: "World", segments: ArrayLike | WallGrid) -> Array:
    """The (N, 7) observation of every car of ``world`` right now.

    The one place that reads a world's car state into :func:`build_observation`, so the episode
    runner and the live session cannot drift apart. ``segments`` is the track's wall grid
    (:func:`edge_grid`), built once and reused every step.
    """
    cars = world.cars
    return build_observation(
        segments, cars.x, cars.y, cars.psi, cars.v, world.road_heading, world.params.v_max
    )
