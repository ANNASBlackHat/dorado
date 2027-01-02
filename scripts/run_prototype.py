"""End-to-end prototype runner for Strava-art text-to-route ('2027').

Runs two stages:
1. Synthetic 100 m street grid sanity check (verifies pipeline end-to-end).
2. Real Yogyakarta walkable street network funnel -> route -> score -> rank -> PNG/GPX.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import time

import numpy as np

from dorado.funnel import build_street_field, search_candidates
from dorado.models import RouteCandidate
from dorado.network import (
    create_synthetic_grid,
    graph_to_edges_with_weights,
    load_osm_walk_network,
)
from dorado.render import export_gpx, render_debug_overlay, render_strava_preview
from dorado.router import route_target_on_graph
from dorado.scoring import rank_candidates
from dorado.search import search_expanding_radius
from dorado.strokes import build_target_text


def _attach_latlon(candidate: RouteCandidate, transformer) -> RouteCandidate:
    """Convert routed digit + connector metric coordinates to (lat, lon) for GPX export."""
    if transformer is None or not candidate.routed_digits:
        return candidate
    parts: list[np.ndarray] = []
    conn_idx = 0
    first_digit = True
    for rd in candidate.routed_digits:
        if rd.coords_m.size == 0:
            continue
        if not first_digit and conn_idx < len(candidate.connector_coords_m):
            c = candidate.connector_coords_m[conn_idx]
            conn_idx += 1
            if c.size > 0:
                parts.append(c)
        parts.append(rd.coords_m)
        first_digit = False
    if not parts:
        return candidate
    all_xy = np.vstack(parts)
    lon, lat = transformer.transform(all_xy[:, 0], all_xy[:, 1])
    latlon = np.column_stack([lat, lon])
    return replace(candidate, coords_latlon=latlon)


def run_pipeline(
    G,
    edges_m: np.ndarray,
    out_dir: Path,
    edge_weights: np.ndarray | None = None,
    text: str = "2027",
    sizes_m: tuple[float, ...] = (400.0, 500.0, 600.0),
    angles_deg: tuple[float, ...] = (-12.0, -9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0, 12.0),
    step_m: float = 120.0,
    top_k_rough: int = 25,
    top_k_final: int = 5,
    transformer=None,
    label: str = "run",
) -> list[RouteCandidate]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    field = build_street_field(edges_m, pixel_size_m=10.0, edge_weights=edge_weights)
    t_field = time.perf_counter() - t0
    print(f"[{label}] Built street field ({field.dist_transform.shape}) in {t_field:.2f}s")

    t1 = time.perf_counter()
    placements = search_candidates(
        field,
        text=text,
        build_target_fn=build_target_text,
        sizes_m=sizes_m,
        angles_deg=angles_deg,
        step_m=step_m,
        top_k=top_k_rough,
        nms_radius_m=300.0,
    )
    print(
        f"[{label}] Funnel found {len(placements)} distinct candidates in {time.perf_counter() - t1:.2f}s"
    )

    t2 = time.perf_counter()
    routed: list[RouteCandidate] = []
    targets_by_idx: dict[int, object] = {}
    for p in placements:
        target = build_target_text(
            text=text,
            center_x=p.center_x,
            center_y=p.center_y,
            digit_height_m=p.digit_height_m,
            angle_deg=p.angle_deg,
            sample_step_m=50.0,
        )
        cand = route_target_on_graph(G, target, p, penalty_k=0.02, detour_radius_m=250.0)
        cand = _attach_latlon(cand, transformer)
        targets_by_idx[id(cand)] = target
        routed.append(cand)

    ranked = rank_candidates(routed, min_dist_m=3500.0, max_dist_m=15000.0)
    print(
        f"[{label}] Routed & ranked {len(ranked)} candidates in {time.perf_counter() - t2:.2f}s"
    )

    lines = [
        f"Summary for {label} (text={text!r})",
        "rank | total  | cov  | exc  | dir  | worst | dist_km | height_m | angle | center_xy",
        "-" * 88,
    ]
    for rank, cand in enumerate(ranked[:top_k_final], start=1):
        s = cand.score
        p = cand.placement
        dist_km = s.total_distance_m / 1000.0
        line = (
            f"{rank:>4} | {s.total_score:.3f} | {s.coverage:.2f} | {s.excess:.2f} | "
            f"{s.direction:.2f} | {s.worst_digit:.2f}  | {dist_km:7.2f} | "
            f"{p.digit_height_m:8.1f} | {p.angle_deg:5.1f} | ({p.center_x:.0f}, {p.center_y:.0f})"
        )
        print(f"[{label}] #{line}")
        lines.append(line)

        render_strava_preview(cand, str(out_dir / f"top_{rank}_strava.png"))
        render_debug_overlay(
            edges_m,
            targets_by_idx[id(cand)],
            cand,
            str(out_dir / f"top_{rank}_debug.png"),
        )
        if cand.coords_latlon is not None:
            export_gpx(cand, str(out_dir / f"top_{rank}.gpx"), name=f"{text}-{label}-{rank}")

    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ranked


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Dorado Strava-art text-to-route prototype.")
    parser.add_argument("--text", default="2027", help="Target text (default: 2027)")
    parser.add_argument(
        "--skip-jogja",
        action="store_true",
        help="Run only the synthetic grid verification",
    )
    parser.add_argument(
        "--place",
        default="Yogyakarta, Indonesia",
        help="OSM place name (default: Yogyakarta, Indonesia)",
    )
    parser.add_argument("--lat", type=float, default=None, help="Center latitude for expanding-radius search")
    parser.add_argument("--lon", type=float, default=None, help="Center longitude for expanding-radius search")
    parser.add_argument("--start-radius-km", type=float, default=7.0, help="Initial search radius in km (default: 7.0)")
    parser.add_argument("--step-radius-km", type=float, default=3.0, help="Radius expansion step in km (default: 3.0)")
    parser.add_argument("--max-radius-km", type=float, default=None, help="Optional maximum radius in km (default cap: 25 km)")
    parser.add_argument("--min-score", type=float, default=0.78, help="Target shape score for early stop (default: 0.78)")
    parser.add_argument("--target-count", type=int, default=3, help="Good candidates needed for early stop (default: 3)")
    args = parser.parse_args()

    slug = "".join(c if c.isalnum() else "_" for c in args.text)

    if (args.lat is None) != (args.lon is None):
        parser.error("--lat and --lon must be provided together")

    if args.lat is not None and args.lon is not None:
        out_dir = Path(f"outputs/near_{args.lat:.4f}_{args.lon:.4f}_{slug}")
        search_expanding_radius(
            lat=args.lat,
            lon=args.lon,
            text=args.text,
            out_dir=out_dir,
            start_radius_km=args.start_radius_km,
            step_radius_km=args.step_radius_km,
            max_radius_km=args.max_radius_km,
            min_score=args.min_score,
            target_count=args.target_count,
        )
        return

    syn_dir = Path("outputs/synthetic") if args.text == "2027" else Path(f"outputs/synthetic_{slug}")
    jogja_dir = Path("outputs/jogja") if args.text == "2027" else Path(f"outputs/jogja_{slug}")

    # 1. Synthetic grid test
    G_syn = create_synthetic_grid(width_m=5500.0, height_m=2500.0, block_size_m=100.0)
    edges_syn, weights_syn = graph_to_edges_with_weights(G_syn)
    run_pipeline(
        G_syn,
        edges_syn,
        out_dir=syn_dir,
        edge_weights=weights_syn,
        text=args.text,
        sizes_m=(400.0, 600.0),
        angles_deg=(0.0,),
        step_m=100.0,
        top_k_rough=5,
        top_k_final=2,
        label="synthetic",
    )

    if args.skip_jogja:
        return

    # 2. Yogyakarta walkable network
    G_jogja, meta = load_osm_walk_network(place_name=args.place, cache_dir="cache")
    print(
        f"[jogja] Loaded {meta['n_nodes']} nodes, {meta['n_edges']} edges (source={meta['source']})"
    )
    edges_jogja, weights_jogja = graph_to_edges_with_weights(G_jogja)
    run_pipeline(
        G_jogja,
        edges_jogja,
        out_dir=jogja_dir,
        edge_weights=weights_jogja,
        text=args.text,
        sizes_m=(400.0, 500.0, 600.0),
        angles_deg=(-12.0, -9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0, 12.0),
        step_m=120.0,
        top_k_rough=25,
        top_k_final=5,
        transformer=meta["transformer_to_latlon"],
        label="jogja",
    )


if __name__ == "__main__":
    main()
