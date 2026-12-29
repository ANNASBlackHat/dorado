# Dorado — Strava Art Text-to-Route Prototype

Find runnable Strava-art routes shaped like text (e.g., `"2027"`) on real OpenStreetMap street networks using a fast geometric funnel, shape-penalized street routing, and multi-factor legibility scoring.

## Sample Output

### Yogyakarta Walkable Network (`"2027"`, 13.19 km, score `0.910`)

![Yogyakarta 2027 Strava-style route](docs/images/jogja_2027_top1.png)

### Synthetic 100 m Grid Verification (`"2027"`, 9.40 km, score `0.990`)

| Strava-Style Preview | Debug Overlay (Target + Routed) |
| --- | --- |
| ![Synthetic 2027 Strava-style route](docs/images/synthetic_2027_top1.png) | ![Synthetic 2027 debug overlay](docs/images/synthetic_2027_debug.png) |

## How It Works

1. **Target Strokes (`src/dorado/strokes.py`)**: Single-line vector strokes for digits `0`–`9` (`blocky` grid-friendly default + `rounded` variants), laid out left-to-right, rotated, and resampled at ~50 m intervals with unit tangent vectors.
2. **Street Network (`src/dorado/network.py`)**:
   - `create_synthetic_grid`: Configurable metric street grid for stage-by-stage verification.
   - `load_osm_walk_network`: Downloads and caches walkable OSM networks via `osmnx` (GraphML + UTM projection + `pyproj` lat/lon transformer).
3. **Funnel Stages 1–3 (`src/dorado/funnel.py`)**: Rasterizes street edges, computes Euclidean distance transform + nearest-street orientation via `scipy.ndimage.distance_transform_edt`, sweeps `(x, y, size, angle)`, and deduplicates with greedy non-maximum suppression (NMS).
4. **Shape-Penalized Routing (`src/dorado/router.py`)**: Routes each digit on a local subgraph using Dijkstra with edge cost `length * (1 + k * dist_to_target)` and mild repeat-edge penalties to avoid shortcuts and spurs.
5. **Scoring & Ranking (`src/dorado/scoring.py`)**: Ranks candidates primarily by shape (`coverage` 35%, `excess` 25%, `direction` 15%, `worst_digit` 25%) with distance inside `[6 km, 16 km]` as a tie-breaker.
6. **Previews & GPX Export (`src/dorado/render.py`)**: Exports route-only Strava-style PNGs, debug overlays, and GPX 1.1 files with one `<trkseg>` per digit (for watch pause/resume between digits).

## Quickstart

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"

# Run unit & integration tests
.venv/bin/pytest -v

# Run synthetic grid + Yogyakarta "2027" pipeline
.venv/bin/python scripts/run_prototype.py
```

Outputs (Strava PNGs, debug overlays, GPX 1.1 tracks, and `summary.txt`) are written to `outputs/synthetic/` and `outputs/jogja/`.

### CLI Options

```bash
.venv/bin/python scripts/run_prototype.py --text 2027 --place "Yogyakarta, Indonesia"
.venv/bin/python scripts/run_prototype.py --skip-jogja   # synthetic grid only
```
