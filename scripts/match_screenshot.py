"""Match an existing Strava/map screenshot polyline onto nearby OSM streets.

Extracts the colored route track from a screenshot, normalizes its geometry,
runs Dorado's distance-transform funnel + street router around a target
location (default: Alun-Alun Kidul, Yogyakarta), and exports previews + GPX.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy import ndimage

from dorado.funnel import build_street_field, search_candidates
from dorado.models import RouteCandidate, TargetText
from dorado.network import graph_to_edges_with_weights, load_osm_walk_network
from dorado.render import export_gpx, render_debug_overlay, render_strava_preview
from dorado.router import route_target_on_graph
from dorado.scoring import rank_candidates


def _zhang_suen_thin(binary: np.ndarray) -> np.ndarray:
    """Thin a 2D boolean mask to a 1-pixel skeleton using Zhang-Suen."""
    img = binary.astype(np.uint8).copy()
    changing = True
    while changing:
        changing = False
        for step in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]
            center = img[1:-1, 1:-1]

            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond = (
                    (center == 1)
                    & (neighbors >= 2)
                    & (neighbors <= 6)
                    & (transitions == 1)
                    & ((p2 * p4 * p6) == 0)
                    & ((p4 * p6 * p8) == 0)
                )
            else:
                cond = (
                    (center == 1)
                    & (neighbors >= 2)
                    & (neighbors <= 6)
                    & (transitions == 1)
                    & ((p2 * p4 * p8) == 0)
                    & ((p2 * p6 * p8) == 0)
                )
            if np.any(cond):
                img[1:-1, 1:-1][cond] = 0
                changing = True
    return img.astype(bool)


def _rdp(points: np.ndarray, eps: float) -> np.ndarray:
    """Ramer-Douglas-Peucker polyline simplification."""
    if len(points) <= 2:
        return points
    a, b = points[0], points[-1]
    ab = b - a
    ab_len = float(np.linalg.norm(ab))
    if ab_len <= 1e-9:
        dists = np.linalg.norm(points - a, axis=1)
    else:
        cross = np.abs(ab[0] * (points[:, 1] - a[1]) - ab[1] * (points[:, 0] - a[0]))
        dists = cross / ab_len
    idx = int(np.argmax(dists))
    if dists[idx] > eps:
        left = _rdp(points[: idx + 1], eps)
        right = _rdp(points[idx:], eps)
        return np.vstack([left[:-1], right])
    return np.vstack([a, b])


def extract_blue_polyline(image_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Extract normalized (0-centered, unit-height) dense points & corners from blue route."""
    rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.int16)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    # Bright blue Strava/Google track
    blue_mask = (b - r > 55) & (b > 130) & (g < 200)
    # Close small gaps (like the center pin icon)
    struct = ndimage.generate_binary_structure(2, 2)
    closed = ndimage.binary_closing(blue_mask, structure=struct, iterations=8)

    # Keep all significant route components (ignoring small UI specks, bridging pin gaps)
    labeled, n_comp = ndimage.label(closed)
    if n_comp == 0:
        raise ValueError("No blue route track found in image.")
    sizes = np.bincount(labeled.ravel())[1:]
    keep_labels = np.flatnonzero(sizes >= max(100, 0.05 * sizes.max())) + 1
    mask = np.isin(labeled, keep_labels)

    skel = _zhang_suen_thin(mask)
    ys, xs = np.nonzero(skel)
    if len(xs) < 10:
        raise ValueError("Extracted skeleton has too few pixels.")

    # Convert pixel (x, y_down) -> metric-like (x, y_up)
    pts = np.column_stack([xs.astype(np.float64), -ys.astype(np.float64)])

    # Order skeleton pixels into a continuous trace starting from top-leftmost pixel
    start_idx = int(np.argmin(pts[:, 0] - pts[:, 1]))
    remaining = np.ones(len(pts), dtype=bool)
    order: list[int] = [start_idx]
    remaining[start_idx] = False
    cur = start_idx

    while np.any(remaining):
        rem_idx = np.flatnonzero(remaining)
        d = np.linalg.norm(pts[rem_idx] - pts[cur], axis=1)
        nxt = int(rem_idx[int(np.argmin(d))])
        order.append(nxt)
        remaining[nxt] = False
        cur = nxt

    ordered = pts[order]
    # Normalize to 0-centered, unit-height (height = 1.0)
    min_xy = ordered.min(axis=0)
    max_xy = ordered.max(axis=0)
    center = 0.5 * (min_xy + max_xy)
    height = max(float(max_xy[1] - min_xy[1]), 1.0)
    norm_pts = (ordered - center) / height

    # Simplify into key corners (~25-40 corners for a 4-digit staggered track)
    corners = _rdp(norm_pts, eps=0.045)
    return norm_pts, corners


def build_image_target(
    norm_pts: np.ndarray,
    norm_corners: np.ndarray,
    center_x: float,
    center_y: float,
    height_m: float,
    angle_deg: float = 0.0,
    sample_step_m: float = 35.0,
) -> TargetText:
    """Transform normalized image polyline into TargetText in meters."""
    theta = np.radians(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]])

    pts_m = (norm_pts * height_m) @ rot.T + np.array([center_x, center_y])
    corners_m = (norm_corners * height_m) @ rot.T + np.array([center_x, center_y])

    # Subsample dense points at roughly sample_step_m
    sampled = [pts_m[0]]
    for p in pts_m[1:]:
        if np.linalg.norm(p - sampled[-1]) >= sample_step_m:
            sampled.append(p)
    if np.linalg.norm(pts_m[-1] - sampled[-1]) > 1e-6:
        sampled.append(pts_m[-1])
    sampled_arr = np.asarray(sampled, dtype=np.float64)

    tangents = np.zeros_like(sampled_arr)
    if len(sampled_arr) >= 2:
        tangents[:-1] = np.diff(sampled_arr, axis=0)
        tangents[-1] = tangents[-2]
        norms = np.linalg.norm(tangents, axis=1, keepdims=True)
        valid = norms[:, 0] > 1e-9
        tangents[valid] /= norms[valid]

    return TargetText(
        text="IMG",
        digit_strokes=[sampled_arr],
        digit_chars=["IMG"],
        all_points=sampled_arr,
        tangent_vectors=tangents,
        digit_indices=np.zeros(len(sampled_arr), dtype=np.int64),
        digit_corners=[corners_m],
    )


def _attach_latlon(candidate: RouteCandidate, transformer) -> RouteCandidate:
    if transformer is None or not candidate.routed_digits:
        return candidate
    all_xy = np.vstack([rd.coords_m for rd in candidate.routed_digits if rd.coords_m.size > 0])
    lon, lat = transformer.transform(all_xy[:, 0], all_xy[:, 1])
    return replace(candidate, coords_latlon=np.column_stack([lat, lon]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Match a route screenshot onto OSM streets.")
    parser.add_argument("image", help="Path to route screenshot image")
    parser.add_argument("--lat", type=float, default=-7.8120, help="Center latitude (default: Alun-Alun Kidul)")
    parser.add_argument("--lon", type=float, default=110.3632, help="Center longitude (default: Alun-Alun Kidul)")
    parser.add_argument("--dist", type=float, default=3000.0, help="Search radius in meters (default: 3000)")
    parser.add_argument("--out", default="outputs/alun_alun_kidul_match", help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    norm_pts, norm_corners = extract_blue_polyline(args.image)
    print(f"Extracted {len(norm_pts)} skeleton pts, {len(norm_corners)} corners in {time.perf_counter() - t0:.2f}s")

    G, meta = load_osm_walk_network(
        center_latlon=(args.lat, args.lon),
        dist_m=args.dist,
        cache_dir="cache",
    )
    print(f"Loaded local OSM network: {meta['n_nodes']} nodes, {meta['n_edges']} edges (source={meta['source']})")

    edges_m, edge_weights = graph_to_edges_with_weights(G)
    field = build_street_field(edges_m, pixel_size_m=10.0, edge_weights=edge_weights)

    def _builder(text: str, center_x: float = 0.0, center_y: float = 0.0, digit_height_m: float = 800.0, angle_deg: float = 0.0) -> TargetText:
        return build_image_target(norm_pts, norm_corners, center_x, center_y, digit_height_m, angle_deg)

    placements = search_candidates(
        field,
        text="IMG",
        build_target_fn=_builder,
        sizes_m=(600.0, 800.0, 1000.0, 1200.0),
        angles_deg=(-6.0, -3.0, 0.0, 3.0, 6.0),
        step_m=80.0,
        top_k=12,
        nms_radius_m=200.0,
    )
    print(f"Funnel found {len(placements)} placements")

    routed: list[RouteCandidate] = []
    targets: dict[int, TargetText] = {}
    for p in placements:
        tgt = build_image_target(norm_pts, norm_corners, p.center_x, p.center_y, p.digit_height_m, p.angle_deg)
        cand = route_target_on_graph(G, tgt, p, penalty_k=0.02, detour_radius_m=250.0)
        cand = _attach_latlon(cand, meta["transformer_to_latlon"])
        targets[id(cand)] = tgt
        routed.append(cand)

    ranked = rank_candidates(routed, min_dist_m=3000.0, max_dist_m=12000.0)
    for rank, cand in enumerate(ranked[:5], start=1):
        s = cand.score
        p = cand.placement
        print(
            f"#{rank} | score={s.total_score:.3f} (rej={s.rejected}) | cov={s.coverage:.2f} | "
            f"exc={s.excess:.2f} | dist={s.total_distance_m/1000:.2f} km | h={p.digit_height_m:.0f}m | "
            f"ang={p.angle_deg:.1f} | center=({p.center_x:.0f}, {p.center_y:.0f})"
        )
        render_strava_preview(cand, str(out_dir / f"top_{rank}_strava.png"))
        render_debug_overlay(edges_m, targets[id(cand)], cand, str(out_dir / f"top_{rank}_debug.png"))
        if cand.coords_latlon is not None:
            export_gpx(cand, str(out_dir / f"top_{rank}.gpx"), name=f"match-{rank}")


if __name__ == "__main__":
    main()
