# Editable room polygons in the Potree viewer

This is the integration guide for making pipeline rooms **editable** on the
platform — the end-user can drag, insert, or remove the 2D vertices around a
room, merge two rooms, and the area updates live, exactly like Potree's built-in
*Area* measurement tool. No bespoke editor UI is required: the platform's
existing Potree viewer already provides the interaction.

## How it works

The pipeline emits `<scan>_rooms.json` (schema 2.1). Each room's `boundary_2d`
is an ordered list of `[x, y]` vertices in the **raw-scan native frame**
(`native = centered + world_offset`) — the same frame the Potree octree is
built in. So a vertex `[x, y]` maps directly to a Potree marker
`[x, y, floor_z]` with **no coordinate transform** (verified against the raw
scan; the polygons land exactly on the cloud).

Two adapters bridge our JSON contract and Potree's `SaveProject`/`LoadProject`
measurement format:

```
 _rooms.json ──rooms_to_potree.py──▶ Potree measurements ──▶ [viewer: user edits]
      ▲                                                              │
      └──────────────── potree_to_rooms.py ◀── saved project ◀───────┘
```

## Forward: rooms → editable measurements

```bash
python tools/rooms_to_potree.py <scan>_rooms.json -o project.json
# variants:
python tools/rooms_to_potree.py <scan>_rooms.json --measurements-only -o meas.json
python tools/rooms_to_potree.py <scan>_rooms.json --into existing_project.json -o out.json
```

Each room becomes one Potree `Measure` with `closed=true`, `showArea=true`,
markers = boundary vertices at `floor_z`, a stable per-room `uuid`, a per-room
color, and a name like `Room 3 — 11.82 m²`. These objects match Potree's own
`createMeasurementData()` output, so the platform consumes them either way:

- **Per-measurement:** loop and call `loadMeasurement(viewer, m)` (see
  `src/viewer/LoadProject.js`), or
- **Whole project:** splice the `measurements` array into a saved `.json`
  project and `loadProject`.

Once loaded, the markers are draggable, right-click adds/removes vertices, and
`Measure.getArea()` shows the live area. **That is the entire editing UX — it
already exists in Potree.**

## Reverse: edited measurements → rooms

After the user edits and the platform saves the project (or just the
measurements array), fold the changes back into the contract:

```bash
python tools/potree_to_rooms.py \
    --template <scan>_rooms.json \
    --edited   saved_project.json \
    -o         <scan>_rooms.edited.json
```

Edited measurements are matched to template rooms by their stable `uuid`:

| Case | Result |
|------|--------|
| measurement edited   | room's `boundary_2d` / `floor_z` updated |
| measurement deleted  | room removed |
| measurement added    | new room appended (storey from `Sx` name prefix) |

Areas, centroids and per-storey / document totals are recomputed and `room_id`
is renumbered by area (matching `region_growing`'s convention).

## Area semantics (important)

The headline `area_m2` is the **shoelace area of `boundary_2d`** — identical to
Potree's `Measure.getArea()` formula
(`|Σ(p2.x+p1.x)(p1.y−p2.y)|/2`, `src/utils/Measure.js`). This guarantees the
number the pipeline writes, the number Potree shows live during editing, and the
number the reverse adapter persists are **all the same**, and always match the
outline the user sees. (Prior to this change the headline used an alpha-shape
area decoupled from the drawn polygon.)

Caveat: Potree's area tool does not model interior holes, so `holes_2d` rings
are not represented as measurements and are not subtracted from the area. Rooms
in practice have no meaningful holes; if that changes, holes need separate
handling on the viewer side.

## Server-side geometry helpers

`segmentation/room_edit.py` provides the same operations headlessly (for a
backend that edits without the viewer, or validates user input):

- `move_vertex / insert_vertex / delete_vertex(room, ...)`
- `merge_rooms(a, b)` — unions two adjacent rooms, bridges the wall gap
  (shapely)
- `split_room(room, p0, p1)` — splits along a line (shapely)
- `polygon_area`, `recompute_room`, `recompute_totals`, `is_simple`,
  `validate_room`

Core area + vertex ops are pure-Python (no extra deps); merge/split/validation
use `shapely`.

## Tests

```bash
pytest tests/test_room_edit.py tests/test_potree_roundtrip.py
```

Covers Potree area-formula parity (200 random polygons + a real room), every
edit op, merge/split, and a full rooms→potree→edit→rooms round trip including a
real-dataset check.
