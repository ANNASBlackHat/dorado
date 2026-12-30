# Dorado: Architecture, Pipeline Flow & Handoff Guide

This document explains how **Dorado** (Strava-art text-to-route prototype) works, how the v2 pipeline is structured, and where the remaining visual/algorithmic gaps are so another AI agent can take over and iterate.

---

## 1. End-to-End Pipeline Flow

```
Target Text ("2027")
  │
  ▼
[1. Strokes] src/dorado/strokes.py
  │  Single-line blocky/rounded strokes -> scaled, tilted, resampled (50 m)
  │  Outputs: TargetText (dense samples + tangents + key digit_corners)
  │
  ▼
[2. Street Network] src/dorado/network.py
  │  OSMnx walkable graph -> UTM projection -> prune_dead_ends() -> apply_highway_weights()
  │  Outputs: G_proj (144k nodes, 403k edges for Yogyakarta) + (E, 2, 2) edges + edge_weights
  │
  ▼
[3. Geometric Funnel] src/dorado/funnel.py
  │  Rasterize streets (10 m/px) -> scipy distance_transform_edt (distance + nearest street tangent)
  │  Sweep (x, y, height, angle) -> rough score -> greedy NMS -> top K distinct placements
  │
  ▼
[4. Corner-Only DP Router] src/dorado/router.py
  │  For each placement & digit: snap key corners to degree>=3 intersections (top M=6 each)
  │  State-expanded Dijkstra (prev_node, curr_node) + DP across corners + spur removal
  │  Route single street connector between end(digit i) -> start(digit i+1)
  │
  ▼
[5. Scoring & Ranking] src/dorado/scoring.py
  │  4-component shape score (Coverage 30%, Excess 30%, Direction+Straightness 20%, Worst 20%)
  │  Per-digit rejection gate + distance tie-breaker inside [3.5 km, 15 km]
  │
  ▼
[6. Preview & Export] src/dorado/render.py
     Route-only Strava PNG + zoomed neighborhood debug overlay + continuous GPX 1.1
```

Orchestrated by [`scripts/run_prototype.py`](../scripts/run_prototype.py).

---

## 2. Module-by-Module Logic

### 2.1 Target Strokes (`src/dorado/strokes.py`)
- **Definitions:** Single-line polylines in normalized `[0, 0.65] x [0, 1]` space for `0–9` and `A–Z` (`blocky` orthogonal default, plus `rounded` Bezier variants for `0`, `2`, `7`).
- **`build_target_text(...)`:**
  - Lays out characters left-to-right with `char_spacing=0.35`, scales by `digit_height_m`, rotates by `angle_deg` around `(center_x, center_y)`.
  - Produces two representations in `TargetText` (`src/dorado/models.py`):
    1. `digit_strokes` / `all_points` / `tangent_vectors`: densely resampled at `sample_step_m=50.0` for funnel matching and scoring.
    2. `digit_corners`: key corner/end vertices per digit (4–9 points) used by the router.

### 2.2 Street Network & Cleanup (`src/dorado/network.py`)
- **`create_synthetic_grid(...)`:** Builds a clean orthogonal metric grid (e.g., 100 m blocks) for deterministic sanity checks.
- **`load_osm_walk_network(...)`:** Downloads `network_type="walk"` via `osmnx`, caches GraphML in `cache/`, projects to UTM (`EPSG:32749` for Yogyakarta), and runs two cleanup steps when `clean=True`:
  1. **`prune_dead_ends(G)`:** Iteratively peels degree-1 cul-de-sac nodes so the router cannot enter tiny dead-end *gang* (alleys) and backtrack out.
  2. **`apply_highway_weights(G)`:** Sets `run_multiplier` and `run_weight = length * run_multiplier`:
     - `access=private`, `foot=no`, `motorway*`, `trunk*` $\rightarrow$ `1e6` (effectively excluded)
     - `residential`, `tertiary`, `secondary`, `unclassified`, `living_street` $\rightarrow$ `1.0`
     - `primary` $\rightarrow$ `1.3`
     - `service`, `track` $\rightarrow$ `1.8`
     - `footway`, `path`, `pedestrian`, `steps` $\rightarrow$ `2.2`
- **`graph_to_edges_with_weights(G)`:** Exports `(E, 2, 2)` metric segment array + `(E,)` `run_multipliers`.

### 2.3 Fast Geometric Funnel (`src/dorado/funnel.py`)
- **`build_street_field(edges_m, pixel_size_m=10.0, edge_weights=...)`:**
  - Rasterizes all street segments onto a 2D grid (`10 m/px`), storing the unit tangent `(dx, dy)` of the street at each occupied pixel (and optionally `edge_weights` penalty).
  - Runs `scipy.ndimage.distance_transform_edt(..., return_indices=True)` so every pixel stores:
    - `dist_transform`: Euclidean distance (meters) to the nearest street pixel (plus soft weight penalty for alleys).
    - `dir_cos`, `dir_sin`: orientation of that nearest street pixel.
- **`search_candidates(...)`:**
  - Default v2 sweep: `sizes_m = (250, 350, 450, 600)`, `angles_deg = (-12, -9, -6, -3, 0, 3, 6, 9, 12)`, `step_m = 100` (CLI uses `120 m`).
  - Vectorized evaluation of `rough_score = 0.75 * distance_score + 0.25 * direction_score`.
  - Greedy non-maximum suppression (`nms_radius_m = 250.0`) returns the top `K` spatially distinct placements.

### 2.4 Corner-Only DP Router (`src/dorado/router.py`)
Instead of snapping 50 m breadcrumbs (which caused zigzags in v1), v2 routes **corner-to-corner**:
1. **Local subgraph:** Extracts nodes within each digit's bounding box + `detour_radius_m=250.0`.
2. **Intersection snapping:** For each vertex in `target.digit_corners[i]`, finds up to `M=6` nearby **intersection nodes** (`unique_neighbor_degree >= 3`, falling back to any node if none nearby) within `max(120.0, 0.35 * digit_height_m)`.
3. **State-expanded Dijkstra (`(prev_node, curr_node)`):**
   - Forbids immediate U-turns (`next_node == prev_node`).
   - Edge cost between corner `k` and `k+1`:
     ```
     cost = length * run_multiplier * (1 + k * dist_from_segment + 0.8 * angle_diff)
            + turn_penalty + reuse_penalty
     ```
     where `angle_diff = 1 - |cos(edge_dir, segment_dir)|`, `turn_penalty = 1.5 * max(0, turn_deg - 35°)`, and `reuse_penalty = 1.5` discourages re-treading edges.
4. **Dynamic programming across corners:** Picks the sequence of `M` candidate intersections per corner minimizing `sum(segment_costs) + snap_penalty`.
5. **Spur removal:** Post-processes `node_ids` to strip immediate `a -> b -> a` out-and-back spurs (unless `b` is a chosen corner).
6. **Inter-digit connectors:** Routes from the end node of digit `i` to the start node of digit `i+1` on the local subgraph and stores them separately in `RouteCandidate.connector_coords_m`.

### 2.5 Scoring & Ranking (`src/dorado/scoring.py`)
- **`score_route(target, routed_digits)`** (digits only, connectors excluded):
  - `coverage` (**0.30**): fraction of target samples within `60 m` of routed digits.
  - `excess` (**0.30**): fraction of resampled routed digit points within `60 m` of target strokes.
  - `direction` (**0.20**): `0.7 * mean |dot(route_tangent, target_tangent)| + 0.3 * straightness` (penalizes turns `> 25°`).
  - `worst_digit` (**0.20**): minimum per-digit score across all digits.
  - **Rejection gate:** If any digit has `coverage < 0.5` or `length_m > 2.5 * target_digit_length`, `total_score` is halved (`* 0.5`).
- **`rank_candidates(...)`:** Sorts primarily by `total_score`, using distance within `[3.5 km, 15.0 km]` as a tie-breaker when scores are within `0.02`.

### 2.6 Rendering & GPX (`src/dorado/render.py`)
- `render_strava_preview`: Dark background, `#FC4C02` digits, `#B85A2A` connectors, green start / black finish markers.
- `render_debug_overlay`: Zoomed to route bbox + `max(200 m, 0.25 * span)` margin, showing local streets in light gray, blue dashed target, `#FC4C02` digits, amber connectors.
- `export_gpx`: Interleaves digits + connectors into a single continuous GPX 1.1 `<trkseg>`.

---

## 3. Current Results & Baseline Comparison

| Run | Top Shape Score | Cov | Exc | Dir | Worst | Dist | Height / Tilt | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Synthetic v2 (`2027`)** | `0.952` | `0.91` | `1.00` | `0.95` | `0.94` | `5.80 km` | `600 m / 0°` | Clean baseline |
| **Jogja v1 (`baseline_v1`)** | `0.910` | `1.00` | `0.91` | `0.74` | `0.89` | `13.19 km` | `700 m / +6°` | Wiggly *gang* detours + air-gap jumps |
| **Jogja v2 (`#3`, best shape)** | `0.916` | `0.93` | `1.00` | `0.83` | `0.85` | `2.12 km` | `250 m / -12°` | Crisp straight digits, zero spurs |

---

## 4. Why It's "Almost There" (Open Problems for Next Iteration)

1. **Connectors cut across digits (biggest visual flaw in v2):**
   - Look at `outputs/jogja/top_3_debug.png`: digit `0` starts & ends at bottom-left, while `2` starts at top-left, so the street connector climbs vertically *through the middle of `0`* (making `0` look like `8`/`日` on Strava). Similarly, the connector from `2` (bottom-right) to `7` (top-left) climbs up beside `7`.
   - **Ideas to fix:**
     - **Digit stroke direction/entry-exit optimization:** Allow each digit stroke to be traversed **forward or reversed** (or have multiple entry/exit variants, e.g., `0` starting/ending at bottom-right or top-right) chosen by DP across the whole word so adjacent digits meet naturally along a **single shared baseline or topline street**.
     - **Connector exclusion zone & scoring:** Penalize connectors that enter any digit's interior bounding box or cross existing routed edges, and include connector cleanliness in `score_route`.
2. **250 m scale bias in the funnel:**
   - Smaller `250 m` boxes fit more easily into dense 100 m blocks, so `top_k_rough=25` got filled with `250 m` candidates (`~2.1 km` total), whereas the cleanest human-made `"2027"` in Yogyakarta (`drawmyloop.com` reference) is ~`350–450 m` tall (`~4.9 km`).
   - **Ideas to fix:** Run funnel per size bucket (keep top 6–8 candidates *per* `digit_height_m` before routing) so `350 m` and `450 m` candidates aren't crowded out by `250 m`.
3. **Rigid per-digit aspect ratio / shared baseline:**
   - Human Strava art lets `0` be narrower and `7` stretch wider to lock onto major roads (`Jalan Harsono`, `Jalan Timoho`), while keeping all digits on one shared baseline street.
   - **Ideas to fix:** Joint multi-digit DP or post-placement snapping of shared top/bottom horizontal lines onto the strongest straight east-west arterial streets first ("streets shape the digits").

---

## 5. How to Run & Test

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"

# Full test suite (51 tests; OSM cache test runs if cache/ exists)
.venv/bin/pytest -v

# Run synthetic + Yogyakarta "2027"
.venv/bin/python scripts/run_prototype.py --text 2027
```
