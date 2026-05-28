"""Validate boundary_3d / holes_3d / bbox_3d in a _rooms.json output.

Test 1 — sanity checks per room:
  * boundary_3d exists with >= 4 vertices
  * Ring is closed (first vertex == last, within grid tolerance)
  * All vertices lie on the floor plane (one axis == floor_z for every point)
  * Vertical axis is consistent inside a room and across rooms in a storey
  * Horizontal coords fall inside the room's own bbox (with small slack
    for the half-cell offset find_contours introduces at the mask edge)
  * holes_3d count is sensible (warn but don't fail if >0)

Test 2 — independent area cross-check:
  * Compute polygon area via the shoelace formula on the horizontal coords
  * Subtract any hole rings the same way
  * Compare against area_grid_m2 (mask-derived, should match closely)
    and area_alpha_m2 (point-cloud-derived, looser tolerance)

Usage:
    python3 tests/validate_boundary_3d.py <path-to-rooms.json>
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path


# --- helpers ----------------------------------------------------------------


def detect_vertical_axis(ring, floor_z, tol=1e-6):
    """Return the index (0, 1, or 2) whose value equals floor_z for every
    vertex in the ring. Raises ValueError if no such axis exists or if
    multiple axes qualify (which would mean a degenerate ring)."""
    candidates = []
    for axis in (0, 1, 2):
        if all(abs(p[axis] - floor_z) <= tol for p in ring):
            candidates.append(axis)
    if not candidates:
        raise ValueError(f"no axis matches floor_z={floor_z}")
    if len(candidates) > 1:
        # Could happen for a degenerate ring collapsed to a line; treat as error
        raise ValueError(
            f"multiple axes match floor_z (degenerate ring?): {candidates}"
        )
    return candidates[0]


def horizontal_coords(ring, vertical_axis):
    """Project a 3D ring onto its two horizontal axes, returning a list of
    (h0, h1) tuples in the original axis order (e.g. if vertical=2 we keep
    (x, y); if vertical=1 we keep (x, z))."""
    h_axes = [a for a in (0, 1, 2) if a != vertical_axis]
    return [(p[h_axes[0]], p[h_axes[1]]) for p in ring]


def shoelace_area(xy):
    """Unsigned area of a closed (or open — we close it implicitly) polygon
    via the shoelace formula. Returns 0 for degenerate inputs."""
    n = len(xy)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x0, y0 = xy[i]
        x1, y1 = xy[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return abs(s) * 0.5


def ring_is_closed(ring, tol):
    if len(ring) < 2:
        return False
    a, b = ring[0], ring[-1]
    d = math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))
    return d <= tol


# --- tests ------------------------------------------------------------------


def infer_grid_res(boundary, vertical_axis):
    """Estimate the pipeline's grid resolution from a boundary ring.
    find_contours emits one vertex per cell-edge crossing, so the modal
    (most-frequent) horizontal distance between consecutive vertices is
    exactly one grid cell. Falls back to a generous default if the ring
    is too short to be informative."""
    if len(boundary) < 4:
        return 0.10  # pipeline max from auto_grid_resolution()
    hs = horizontal_coords(boundary, vertical_axis)
    deltas = []
    for i in range(len(hs) - 1):
        dx = hs[i + 1][0] - hs[i][0]
        dy = hs[i + 1][1] - hs[i][1]
        d = math.sqrt(dx * dx + dy * dy)
        if d > 0:
            deltas.append(d)
    if not deltas:
        return 0.10
    # Use the median: robust to occasional diagonal stair-steps (sqrt(2)*res)
    deltas.sort()
    return deltas[len(deltas) // 2]


def run_tests(doc):
    """Run Test 1 + Test 2 over every room in the document.

    grid_res is inferred per-room from the vertex spacing of its boundary
    (the pipeline auto-selects it from floor-point spacing; no constant)."""
    fails = 0
    warns = 0

    storeys = doc.get("storeys", [])
    print(f"Document: {doc.get('scan_name', '?')}  "
          f"storeys={len(storeys)}  total_rooms={doc.get('total_rooms', '?')}")

    for storey in storeys:
        s_idx = storey.get("storey_index", "?")
        rooms = storey.get("rooms", [])
        print(f"\n--- Storey {s_idx} ({len(rooms)} rooms) ---")
        storey_vertical_axes = set()

        # All rooms in a storey share one grid_res (the pipeline picks it
        # once via auto_grid_resolution). Estimate it as the max of per-room
        # inferred values — that excludes rings dominated by diagonal stair-
        # steps (which under-estimate by ~1/sqrt(2)).
        per_room_gr = []
        for r in rooms:
            b = r.get("boundary_3d") or []
            if len(b) >= 4:
                try:
                    va = detect_vertical_axis(b, r["floor_z"], tol=1e-3)
                    per_room_gr.append(infer_grid_res(b, va))
                except ValueError:
                    pass
        storey_grid_res = max(per_room_gr) if per_room_gr else 0.10
        print(f"  storey grid_res estimate: {storey_grid_res:.3f} m")

        for room in rooms:
            rid = room["room_id"]
            print(f"\nRoom {rid}:")

            # --- pull fields ---
            boundary = room.get("boundary_3d")
            holes = room.get("holes_3d", [])
            floor_z = room["floor_z"]
            bbox_min = room["bbox_min"]
            bbox_max = room["bbox_max"]
            area_grid = room["area_grid_m2"]
            area_alpha = room["area_alpha_m2"]
            area_final = room["area_m2"]

            # ---------- Test 1 ----------
            if boundary is None:
                print("  [FAIL] boundary_3d missing")
                fails += 1
                continue
            if not isinstance(boundary, list) or len(boundary) < 4:
                print(f"  [FAIL] boundary_3d has only {len(boundary or [])} vertices (need >= 4)")
                fails += 1
                continue

            print(f"  vertices: {len(boundary)}")

            # find_contours always produces closed contours; tolerate a small slack
            if not ring_is_closed(boundary, tol=1e-3):
                print("  [FAIL] ring not closed: first != last")
                fails += 1

            try:
                v_axis = detect_vertical_axis(boundary, floor_z, tol=1e-3)
            except ValueError as e:
                print(f"  [FAIL] vertical-axis detection: {e}")
                fails += 1
                continue
            storey_vertical_axes.add(v_axis)
            axis_name = {0: "x", 1: "y", 2: "z"}[v_axis]
            print(f"  vertical axis: {axis_name} ({v_axis})  floor_z={floor_z}")

            # Infer per-room grid_res from the boundary's vertex spacing
            # and use it as the bbox-alignment tolerance. The geometric
            # expectation: boundary cell-edges extend up to grid_res/2 beyond
            # bbox cell-centers on each side; one full cell of slack also
            # absorbs JSON rounding and any cell-corner-vs-center skew.
            # Use storey-wide grid_res (rooms in a storey share one). Add
            # 2 mm to absorb 3-decimal JSON rounding.
            bbox_slack = storey_grid_res + 0.002

            hs = horizontal_coords(boundary, v_axis)
            h0_min = min(p[0] for p in hs)
            h0_max = max(p[0] for p in hs)
            h1_min = min(p[1] for p in hs)
            h1_max = max(p[1] for p in hs)

            inside_bbox = (
                h0_min >= bbox_min[0] - bbox_slack
                and h0_max <= bbox_max[0] + bbox_slack
                and h1_min >= bbox_min[1] - bbox_slack
                and h1_max <= bbox_max[1] + bbox_slack
            )
            if not inside_bbox:
                print(f"  [FAIL] boundary extends outside reported bbox")
                print(f"         bbox     ({bbox_min[0]:.3f}, {bbox_min[1]:.3f}) "
                      f"-> ({bbox_max[0]:.3f}, {bbox_max[1]:.3f})")
                print(f"         boundary ({h0_min:.3f}, {h1_min:.3f}) "
                      f"-> ({h0_max:.3f}, {h1_max:.3f})")
                fails += 1

            if holes:
                # No hard failure — just informational; holes can legitimately
                # occur (interior columns). For this scan we expect 0; flag any
                # presence as a warning so the user can eyeball.
                print(f"  [warn] holes_3d has {len(holes)} ring(s) "
                      f"(unexpected for typical rooms — visual check recommended)")
                warns += 1

            # ---------- Test 2 ----------
            outer_area = shoelace_area(hs)
            hole_area = 0.0
            for h in holes:
                hxy = horizontal_coords(h, v_axis)
                hole_area += shoelace_area(hxy)
            poly_area = outer_area - hole_area

            # Grid-derived area should match mask polygon closely. We allow
            # 5% relative tolerance OR 1 m^2 absolute (whichever is larger);
            # the perimeter-vs-cell-count quantization can push it ~2 cells
            # off for small rooms.
            rel = abs(poly_area - area_grid) / max(area_grid, 1e-6)
            tol_grid_ok = rel <= 0.05 or abs(poly_area - area_grid) <= 1.0
            print(f"  area:    poly={poly_area:.2f}  grid={area_grid:.2f}  "
                  f"alpha={area_alpha:.2f}  final={area_final:.2f}")
            print(f"           |poly-grid|/grid = {rel*100:.2f}%  "
                  f"({'OK' if tol_grid_ok else 'FAIL'})")
            if not tol_grid_ok:
                fails += 1

            # Loose check against alpha — alpha uses point-cloud cell centers
            # and a circumradius filter, so it can differ by a few %.
            rel_alpha = abs(poly_area - area_alpha) / max(area_alpha, 1e-6)
            if rel_alpha > 0.10:
                print(f"  [warn] poly vs alpha disagree by {rel_alpha*100:.1f}% "
                      f"— review if this is unexpected")
                warns += 1

        if len(storey_vertical_axes) > 1:
            print(f"\n[FAIL] storey {s_idx}: rooms disagree on vertical axis "
                  f"{storey_vertical_axes}")
            fails += 1

    print("\n" + "=" * 60)
    print(f"RESULT: {fails} failure(s), {warns} warning(s)")
    return fails


# --- entry point ------------------------------------------------------------


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    path = Path(sys.argv[1])
    doc = json.loads(path.read_text(encoding="utf-8"))

    report_path = path.with_name(path.stem + "_validate_boundary_3d.txt")
    original_stdout = sys.stdout
    with report_path.open("w", encoding="utf-8") as report_file:
        sys.stdout = _Tee(original_stdout, report_file)
        try:
            fails = run_tests(doc)
            print("\n" + "=" * 60)
            print("Generating boundary overlay visualizations...")
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            try:
                from visualize_boundary_3d import render_storey
                scan_name = doc.get("scan_name", "scan")
                for storey in doc.get("storeys", []):
                    render_storey(storey, scan_name, path)
            except Exception as e:
                print(f"[warn] visualization step failed: {e}")
        finally:
            sys.stdout = original_stdout
    print(f"\nReport written to: {report_path}")
    sys.exit(0 if fails == 0 else 1)


if __name__ == "__main__":
    main()
