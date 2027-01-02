"""Expanding concentric-ring coordinate search for Dorado."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time

import numpy as np
import pyproj

from dorado.funnel import build_street_field, search_candidates
from dorado.models import RouteCandidate, TargetText
from dorado.network import graph_to_edges_with_weights, load_osm_walk_network
from dorado.render import export_gpx, render_debug_overlay, render_strava_preview
from dorado.router import route_target_on_graph
from dorado.scoring import rank_candidates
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


def search_expanding_radius(
    lat: float,
    lon: float,
    text: str,
    out_dir: Path,
    start_radius_km: float = 7.0,
    step_radius_km: float = 3.0,
    max_radius_km: float | None = 20.0,
    min_score: float = 0.78,
    target_count: int = 3,
    sizes_m: tuple[float, ...] = (400.0, 500.0, 600.0),
    angles_deg: tuple[float, ...] = (-12.0, -9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0, 12.0),
    step_m: float = 120.0,
    top_k_per_ring: int = 18,
    top_k_final: int = 5,
    cache_dir: str = "cache",
) -> list[RouteCandidate]:
    """Search outward in concentric rings from (lat, lon) until enough good routes are found."""
    if start_radius_km <= 0:
        raise ValueError("start_radius_km must be positive")
    if step_radius_km <= 0:
        raise ValueError("step_radius_km must be positive")
    if max_radius_km is not None and max_radius_km < start_radius_km:
        raise ValueError("max_radius_km must be >= start_radius_km")

    out_dir.mkdir(parents=True, exist_ok=True)
    all_routed: list[RouteCandidate] = []
    targets_by_id: dict[int, TargetText] = {}
    last_edges_m: np.ndarray | None = None
    home_xy: tuple[float, float] | None = None

    radius_km = float(start_radius_km)
    prev_radius_m = 0.0
    cap_km = float(max_radius_km) if max_radius_km is not None else 25.0

    while radius_km <= cap_km + 1e-6:
        t0 = time.perf_counter()
        G, meta = load_osm_walk_network(
            center_latlon=(lat, lon),
            dist_m=radius_km * 1000.0,
            cache_dir=cache_dir,
        )
        to_utm = pyproj.Transformer.from_crs("EPSG:4326", meta["crs"], always_xy=True)
        hx, hy = to_utm.transform(lon, lat)
        home_xy = (float(hx), float(hy))

        edges_m, edge_weights = graph_to_edges_with_weights(G)
        last_edges_m = edges_m
        field = build_street_field(edges_m, pixel_size_m=10.0, edge_weights=edge_weights)

        placements = search_candidates(
            field,
            text=text,
            build_target_fn=build_target_text,
            sizes_m=sizes_m,
            angles_deg=angles_deg,
            step_m=step_m,
            top_k=top_k_per_ring,
            nms_radius_m=250.0,
            center_xy=home_xy,
            min_radius_m=prev_radius_m,
            max_radius_m=radius_km * 1000.0,
        )
        print(
            f"[ring {prev_radius_m/1000:.1f}–{radius_km:.1f} km] "
            f"nodes={meta['n_nodes']} edges={meta['n_edges']} "
            f"placements={len(placements)} ({time.perf_counter() - t0:.1f}s)"
        )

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
            cand = _attach_latlon(cand, meta["transformer_to_latlon"])
            targets_by_id[id(cand)] = target
            all_routed.append(cand)

        good_count = sum(
            1 for c in all_routed if not c.score.rejected and c.score.total_score >= min_score
        )
        print(f"[ring {radius_km:.1f} km] good candidates (>={min_score:.2f}): {good_count}/{target_count}")
        if good_count >= target_count:
            break

        prev_radius_m = radius_km * 1000.0
        radius_km += float(step_radius_km)

    ranked = rank_candidates(
        all_routed,
        min_dist_m=3500.0,
        max_dist_m=15000.0,
        home_xy=home_xy,
    )

    lines = [
        f"Summary for expanding search near ({lat:.6f}, {lon:.6f}) text={text!r}",
        "rank | total  | cov  | exc  | dir  | worst | dist_km | home_km | height_m | angle | rej",
        "-" * 96,
    ]
    for rank, cand in enumerate(ranked[:top_k_final], start=1):
        s = cand.score
        p = cand.placement
        dist_km = s.total_distance_m / 1000.0
        home_km = (
            float(np.hypot(p.center_x - home_xy[0], p.center_y - home_xy[1])) / 1000.0
            if home_xy is not None
            else 0.0
        )
        line = (
            f"{rank:>4} | {s.total_score:.3f} | {s.coverage:.2f} | {s.excess:.2f} | "
            f"{s.direction:.2f} | {s.worst_digit:.2f}  | {dist_km:7.2f} | {home_km:7.2f} | "
            f"{p.digit_height_m:8.1f} | {p.angle_deg:5.1f} | {s.rejected}"
        )
        print(f"[final] #{line}")
        lines.append(line)

        render_strava_preview(cand, str(out_dir / f"top_{rank}_strava.png"))
        if last_edges_m is not None:
            render_debug_overlay(
                last_edges_m,
                targets_by_id[id(cand)],
                cand,
                str(out_dir / f"top_{rank}_debug.png"),
            )
        if cand.coords_latlon is not None:
            export_gpx(cand, str(out_dir / f"top_{rank}.gpx"), name=f"{text}-near-{rank}")

    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ranked
