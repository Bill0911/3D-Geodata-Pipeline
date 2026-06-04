"""Headless room-polygon editing + area recompute for the ``_rooms.json`` contract.

This module is the backend half of the interactive room-editing feature. The
platform renders each room's ``boundary_2d`` as an editable Potree *Area*
measurement (closed, ``showArea=true``); the user drags / inserts / removes
vertices or merges adjacent rooms, and the area must update to match the
outline they see. This module performs the same geometry operations
server-side and recomputes areas so the stored contract stays in sync with the
viewer.

Design notes
------------
* **Area parity with Potree.** :func:`polygon_area` reproduces Potree's
  ``Measure.getArea()`` formula byte-for-byte (X/Y shoelace, ``|.|/2``), so the
  number we persist equals the number the viewer displays live after an edit.
  Potree's area tool does *not* model interior holes, so the headline room area
  is the **outer ring only** by default; hole area is available separately via
  :func:`room_area` for callers that want the true floor area.
* **Pure-Python core.** Area + vertex ops need no third-party deps so this
  imports in the dep-light service venv. ``merge_rooms`` / ``split_room`` /
  ``is_simple`` lazily import :mod:`shapely` (already a transitive dep).
* **Frame.** ``boundary_2d`` is the raw-scan native frame (``native = centered
  + world_offset``) — the same frame the Potree octree is built in, so a vertex
  ``[x, y]`` maps directly to a marker ``[x, y, floor_z]`` with no transform.

See the ``area-measurement`` SKILL for how ``boundary_2d`` is produced.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

Point = Sequence[float]          # [x, y]
Ring = List[List[float]]         # [[x, y], ...]
Room = Dict                      # a schema-2.1 room dict


# --------------------------------------------------------------------------- #
# Geometry primitives                                                         #
# --------------------------------------------------------------------------- #
def polygon_area(ring: Sequence[Point]) -> float:
    """Absolute 2D area of a polygon ring via the shoelace formula.

    Reproduces Potree ``Measure.getArea()`` exactly (``src/utils/Measure.js``):

        area += (p2.x + p1.x) * (p1.y - p2.y)   with j trailing i
        return |area / 2|

    The ring may be open (last != first); the formula closes it implicitly.
    Orientation-independent (CW and CCW give the same value). Returns ``0.0``
    for degenerate rings (< 3 vertices).
    """
    n = len(ring)
    if n < 3:
        return 0.0
    area = 0.0
    j = n - 1
    for i in range(n):
        x1, y1 = ring[i][0], ring[i][1]
        x2, y2 = ring[j][0], ring[j][1]
        area += (x2 + x1) * (y1 - y2)
        j = i
    return abs(area / 2.0)


def signed_area(ring: Sequence[Point]) -> float:
    """Signed shoelace area; > 0 for counter-clockwise rings.

    Uses the standard forward (i, i+1) cross-product sum, so it shares the same
    sign convention as :func:`ring_centroid`.
    """
    n = len(ring)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = ring[i][0], ring[i][1]
        x2, y2 = ring[(i + 1) % n][0], ring[(i + 1) % n][1]
        s += x1 * y2 - x2 * y1
    return s / 2.0


def ring_centroid(ring: Sequence[Point]) -> List[float]:
    """Area-weighted polygon centroid; falls back to the vertex mean when the
    ring is degenerate (zero area)."""
    n = len(ring)
    if n == 0:
        return [0.0, 0.0]
    a = signed_area(ring)
    if abs(a) < 1e-12:
        cx = sum(p[0] for p in ring) / n
        cy = sum(p[1] for p in ring) / n
        return [round(cx, 3), round(cy, 3)]
    cx = cy = 0.0
    for i in range(n):
        x1, y1 = ring[i][0], ring[i][1]
        x2, y2 = ring[(i + 1) % n][0], ring[(i + 1) % n][1]
        cross = x1 * y2 - x2 * y1
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross
    factor = 1.0 / (6.0 * a)
    return [round(cx * factor, 3), round(cy * factor, 3)]


# --------------------------------------------------------------------------- #
# Room-level helpers                                                          #
# --------------------------------------------------------------------------- #
def _outer(room: Room) -> Ring:
    """Return the outer ring as a list of [x, y], supporting both the 2D
    (``boundary_2d``) and legacy 3D (``boundary_3d``) emit modes."""
    if room.get("boundary_2d") is not None:
        return room["boundary_2d"]
    if room.get("boundary_3d") is not None:
        return [[p[0], p[1]] for p in room["boundary_3d"]]
    return []


def _holes(room: Room) -> List[Ring]:
    if room.get("holes_2d") is not None:
        return room["holes_2d"]
    if room.get("holes_3d") is not None:
        return [[[p[0], p[1]] for p in h] for h in room["holes_3d"]]
    return []


def room_area(room: Room, subtract_holes: bool = False) -> float:
    """Area of a room from its polygon.

    ``subtract_holes=False`` (default) matches what the Potree area tool shows
    (outer ring only). Set ``True`` for the true floor area net of holes.
    """
    a = polygon_area(_outer(room))
    if subtract_holes:
        a -= sum(polygon_area(h) for h in _holes(room))
    return max(a, 0.0)


def recompute_room(room: Room, subtract_holes: bool = False,
                   ndigits: int = 2) -> Room:
    """Refresh ``area_m2`` and ``centroid`` from the current ``boundary_2d``.

    Mutates and returns ``room``. Call after any vertex edit.
    """
    room["area_m2"] = round(room_area(room, subtract_holes), ndigits)
    room["centroid"] = ring_centroid(_outer(room))
    return room


# --------------------------------------------------------------------------- #
# Vertex edits (pure-Python, no extra deps)                                   #
# --------------------------------------------------------------------------- #
def move_vertex(room: Room, index: int, x: float, y: float,
                recompute: bool = True) -> Room:
    """Move the vertex at ``index`` of the outer ring to ``(x, y)``."""
    ring = _outer(room)
    if not -len(ring) <= index < len(ring):
        raise IndexError(f"vertex index {index} out of range for {len(ring)} vertices")
    ring[index] = [float(x), float(y)]
    if recompute:
        recompute_room(room)
    return room


def insert_vertex(room: Room, index: int, x: float, y: float,
                  recompute: bool = True) -> Room:
    """Insert a new vertex ``(x, y)`` at position ``index`` of the outer ring.

    To add a point on the edge between vertices ``i`` and ``i+1``, pass
    ``index = i + 1``.
    """
    ring = _outer(room)
    ring.insert(index, [float(x), float(y)])
    if recompute:
        recompute_room(room)
    return room


def delete_vertex(room: Room, index: int, recompute: bool = True) -> Room:
    """Remove the vertex at ``index``. Refuses to drop below 3 vertices."""
    ring = _outer(room)
    if len(ring) <= 3:
        raise ValueError("cannot delete: a polygon needs at least 3 vertices")
    del ring[index]
    if recompute:
        recompute_room(room)
    return room


# --------------------------------------------------------------------------- #
# Validation + boolean ops (shapely-backed)                                   #
# --------------------------------------------------------------------------- #
def _require_shapely():
    try:
        import shapely.geometry as sg  # noqa: F401
        import shapely  # noqa: F401
        return sg
    except ImportError as exc:  # pragma: no cover - env-dependent
        raise RuntimeError(
            "merge_rooms / split_room / is_simple need 'shapely' "
            "(pip install shapely)"
        ) from exc


def is_simple(ring: Sequence[Point]) -> bool:
    """True if the ring is a simple (non-self-intersecting), valid polygon."""
    sg = _require_shapely()
    if len(ring) < 3:
        return False
    lr = sg.LinearRing([(p[0], p[1]) for p in ring])
    if not lr.is_simple:
        return False
    return sg.Polygon(lr).is_valid


def validate_room(room: Room) -> List[str]:
    """Return a list of human-readable problems with a room polygon
    (empty list == OK). Uses shapely when available; degrades gracefully."""
    issues: List[str] = []
    ring = _outer(room)
    if len(ring) < 3:
        issues.append(f"outer ring has only {len(ring)} vertices (need >= 3)")
        return issues
    if polygon_area(ring) <= 0:
        issues.append("outer ring has zero area")
    try:
        if not is_simple(ring):
            issues.append("outer ring is self-intersecting or invalid")
    except RuntimeError:
        pass  # shapely unavailable; skip the topological check
    return issues


def _room_polygon(room: Room):
    sg = _require_shapely()
    outer = [(p[0], p[1]) for p in _outer(room)]
    holes = [[(p[0], p[1]) for p in h] for h in _holes(room)]
    poly = sg.Polygon(outer, holes)
    if not poly.is_valid:
        poly = poly.buffer(0)  # repair minor self-touch / orientation
    return poly


def _polygon_to_room(poly, template: Room, room_id: int,
                     subtract_holes: bool = False) -> Room:
    """Build a schema-2.1 room dict from a shapely (Multi)Polygon, copying
    scalar metadata from ``template``."""
    sg = _require_shapely()
    if poly.geom_type == "MultiPolygon":
        # Keep the largest part; merge should normally yield a single polygon.
        poly = max(poly.geoms, key=lambda g: g.area)
    outer = [[round(x, 3), round(y, 3)] for x, y in poly.exterior.coords[:-1]]
    holes = [[[round(x, 3), round(y, 3)] for x, y in ring.coords[:-1]]
             for ring in poly.interiors]
    room: Room = {
        "room_id": room_id,
        "area_m2": 0.0,
        "centroid": [0.0, 0.0],
        "floor_z": template.get("floor_z", 0.0),
        "boundary_2d": outer,
        "holes_2d": holes,
    }
    recompute_room(room, subtract_holes)
    return room


def merge_rooms(room_a: Room, room_b: Room, snap_tol_m: float = 0.05,
                subtract_holes: bool = False) -> Room:
    """Union two adjacent rooms into one (drops the shared wall).

    ``snap_tol_m`` closes hairline gaps between the two polygons (the wall
    thickness left between region-grown rooms) before union so they actually
    fuse. The result keeps the smaller ``room_id`` of the two.
    """
    _require_shapely()
    pa, pb = _room_polygon(room_a), _room_polygon(room_b)
    if snap_tol_m > 0:
        # Outward buffer to bridge the gap, union, then shrink back by the same
        # amount so the outer extent is preserved (morphological close).
        merged = pa.buffer(snap_tol_m).union(pb.buffer(snap_tol_m)) \
                   .buffer(-snap_tol_m)
    else:
        merged = pa.union(pb)
    if merged.is_empty:
        raise ValueError("merge produced an empty polygon")
    new_id = min(int(room_a.get("room_id", 1)), int(room_b.get("room_id", 1)))
    return _polygon_to_room(merged, room_a, new_id, subtract_holes)


def split_room(room: Room, p0: Point, p1: Point,
               subtract_holes: bool = False) -> Tuple[Room, Room]:
    """Split a room into two along the infinite-ish line through ``p0``-``p1``.

    The segment is extended well past the polygon so it cuts fully across.
    Returns two room dicts (``room_id`` and ``room_id`` + a large offset) ordered
    largest-area first. Raises if the line does not split the polygon in two.
    """
    sg = _require_shapely()
    from shapely.ops import split as shp_split

    poly = _room_polygon(room)
    (x0, y0), (x1, y1) = (p0[0], p0[1]), (p1[0], p1[1])
    dx, dy = x1 - x0, y1 - y0
    norm = (dx * dx + dy * dy) ** 0.5
    if norm < 1e-9:
        raise ValueError("split line endpoints are coincident")
    # Extend the segment far beyond the polygon bounds in both directions.
    minx, miny, maxx, maxy = poly.bounds
    reach = 2.0 * (((maxx - minx) ** 2 + (maxy - miny) ** 2) ** 0.5 + 1.0)
    ux, uy = dx / norm, dy / norm
    line = sg.LineString([
        (x0 - ux * reach, y0 - uy * reach),
        (x1 + ux * reach, y1 + uy * reach),
    ])
    parts = [g for g in shp_split(poly, line).geoms if g.area > 1e-9]
    if len(parts) < 2:
        raise ValueError("split line does not cross the room into two parts")
    parts.sort(key=lambda g: g.area, reverse=True)
    base_id = int(room.get("room_id", 1))
    a = _polygon_to_room(parts[0], room, base_id, subtract_holes)
    b = _polygon_to_room(parts[1], room, base_id + 1000, subtract_holes)
    return a, b


# --------------------------------------------------------------------------- #
# Whole-document recompute                                                    #
# --------------------------------------------------------------------------- #
def recompute_totals(rooms_json: Dict, subtract_holes: bool = False,
                     ndigits: int = 2) -> Dict:
    """Recompute every room area and roll up per-storey + document totals.

    Mutates and returns the parsed ``_rooms.json`` document. Call after any set
    of edits so ``area_m2`` (per room), ``area_m2`` (per storey),
    ``total_area_m2`` and ``total_rooms`` are consistent.
    """
    grand_total = 0.0
    grand_rooms = 0
    for storey in rooms_json.get("storeys", []):
        s_total = 0.0
        rooms = storey.get("rooms", [])
        for room in rooms:
            recompute_room(room, subtract_holes, ndigits)
            s_total += room["area_m2"]
        storey["area_m2"] = round(s_total, ndigits)
        storey["n_rooms"] = len(rooms)
        grand_total += s_total
        grand_rooms += len(rooms)
    rooms_json["total_area_m2"] = round(grand_total, ndigits)
    rooms_json["total_rooms"] = grand_rooms
    return rooms_json
