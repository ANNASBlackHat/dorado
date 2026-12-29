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
    graph_to_edges_array,
    load_osm_walk_network,
)
from dorado.render import export_gpx, render_debug_overlay, render_strava_preview
from dorado.router import route_target_on_graph
from dorado.scoring import rank_candidates
from dorado.strokes import build_target_text


def _attach_latlon(candidate: RouteCandidate, transformer) -> RouteCandidate:
    """Convert routed digit metric coordinates to (lat, lon) for GPX export."""
    if transformer is None or not candidate.routed_digits:
        return candidate
    all_xy = np.vstack([rd.coords_m for rd in candidate.routed_digits if rd.coords_m.size > 0])
    if all_xy.size == 0:
        return candidate
    lon, lat = transformer.transform(all_xy[:, 0], all_xy[:, 1])
    latlon = np.column_stack([lat, lon])
    return replace(candidate, coords_latlon=latlon)


def run_pipeline(
    G,
    edges_m: np.ndarray,
    out_dir: Path,
    text: str = "2027",
    sizes_m: tuple[float, ...] = (700.0, 800.0, 950.0),
    angles_deg: tuple[float, ...] = (-8.0, 0.0, 8.0),
    step_m: float = 120.0,
    top_k_rough: int = 20,
    top_k_final: int = 5,
    transformer=None,
    label: str = "run",
) -> list[RouteCandidate]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    field = build_street_field(edges_m, pixel_size_m=15.0)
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

    ranked = rank_candidates(routed, min_dist_m=6000.0, max_dist_m=16000.0)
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
    args = parser.parse_args()

    slug = "".join(c if c.isalnum() else "_" for c in args.text)
    syn_dir = Path("outputs/synthetic") if args.text == "2027" else Path(f"outputs/synthetic_{slug}")
    jogja_dir = Path("outputs/jogja") if args.text == "2027" else Path(f"outputs/jogja_{slug}")

    # 1. Synthetic grid test
    G_syn = create_synthetic_grid(width_m=5500.0, height_m=2500.0, block_size_m=100.0)
    edges_syn = graph_to_edges_array(G_syn)
    run_pipeline(
        G_syn,
        edges_syn,
        out_dir=syn_dir,
        text=args.text,
        sizes_m=(800.0,),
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
    edges_jogja = graph_to_edges_array(G_jogja)
    run_pipeline(
        G_jogja,
        edges_jogja,
        out_dir=jogja_dir,
        text=args.text,
        sizes_m=(700.0, 800.0, 950.0),
        angles_deg=(-6.0, 0.0, 6.0),
        step_m=150.0,
        top_k_rough=20,
        top_k_final=5,
        transformer=meta["transformer_to_latlon"],
        label="jogja",
    )


if __name__ == "__main__":
    main()
