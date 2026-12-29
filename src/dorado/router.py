"""Shape-penalized street router for Strava-art target strokes."""

from __future__ import annotations

import math
from typing import Any

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from dorado.models import PlacementCandidate, RouteCandidate, RoutedDigit, TargetText
from dorado.scoring import score_route

_REUSE_PENALTY = 1.5


def _edge_length(G: nx.MultiDiGraph, u: int, v: int, attrs: dict[str, Any]) -> float:
    """Return edge length in meters, falling back to Euclidean node distance."""
    length = attrs.get("length")
    if length is not None:
        return float(length)
    nu = G.nodes[u]
    nv = G.nodes[v]
    return float(math.hypot(float(nv["x"]) - float(nu["x"]), float(nv["y"]) - float(nu["y"])))


def _best_parallel_edge(
    G: nx.MultiDiGraph,
    u: int,
    v: int,
    used_edges: set[tuple[int, int]],
) -> tuple[dict[str, Any], float]:
    """Select the shortest parallel edge between u and v."""
    edge_dict = G.get_edge_data(u, v)
    if not edge_dict:
        return {}, 0.0

    best_attrs: dict[str, Any] = {}
    best_len = float("inf")
    for attrs in edge_dict.values():
        elen = _edge_length(G, u, v, attrs)
        if elen < best_len:
            best_len = elen
            best_attrs = attrs

    if not math.isfinite(best_len):
        return {}, 0.0
    return best_attrs, best_len


def _edge_coords(
    G: nx.MultiDiGraph, u: int, v: int, attrs: dict[str, Any]
) -> np.ndarray:
    """Extract metric (x, y) coordinates along an edge from u to v."""
    geom = attrs.get("geometry")
    if geom is not None and hasattr(geom, "coords"):
        coords = np.asarray(list(geom.coords), dtype=np.float64)[:, :2]
        if coords.shape[0] >= 2:
            return coords

    nu = G.nodes[u]
    nv = G.nodes[v]
    return np.array(
        [
            [float(nu["x"]), float(nu["y"])],
            [float(nv["x"]), float(nv["y"])],
        ],
        dtype=np.float64,
    )


def _route_digit(
    G: nx.MultiDiGraph,
    all_node_ids: np.ndarray,
    all_node_xy: np.ndarray,
    stroke_pts: np.ndarray,
    char: str,
    penalty_k: float,
    detour_radius_m: float,
    used_edges: set[tuple[int, int]],
) -> RoutedDigit:
    """Route a single digit stroke on a local subgraph of ``G``."""
    pts = np.asarray(stroke_pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0 or all_node_ids.size == 0:
        return RoutedDigit(
            char=char,
            node_ids=[],
            coords_m=np.empty((0, 2), dtype=np.float64),
            length_m=0.0,
        )

    min_x, min_y = np.min(pts, axis=0) - detour_radius_m
    max_x, max_y = np.max(pts, axis=0) + detour_radius_m
    in_box = (
        (all_node_xy[:, 0] >= min_x)
        & (all_node_xy[:, 0] <= max_x)
        & (all_node_xy[:, 1] >= min_y)
        & (all_node_xy[:, 1] <= max_y)
    )
    sub_ids = all_node_ids[in_box]
    sub_xy = all_node_xy[in_box]

    if sub_ids.size == 0:
        return RoutedDigit(
            char=char,
            node_ids=[],
            coords_m=np.empty((0, 2), dtype=np.float64),
            length_m=0.0,
        )

    H = G.subgraph(sub_ids.tolist())
    sub_tree = cKDTree(sub_xy)
    stroke_tree = cKDTree(pts)

    # Precompute node-to-stroke distances for fast Dijkstra edge weights.
    sub_dists, _ = stroke_tree.query(sub_xy)
    node_dist: dict[int, float] = {
        int(nid): float(dist) for nid, dist in zip(sub_ids.tolist(), sub_dists.tolist())
    }

    # Snap sequential waypoints along the stroke, deduplicating consecutive repeats.
    _, snap_idx = sub_tree.query(pts)
    waypoints: list[int] = []
    for idx in np.asarray(snap_idx).tolist():
        nid = int(sub_ids[idx])
        if not waypoints or waypoints[-1] != nid:
            waypoints.append(nid)

    if len(waypoints) == 1:
        only_id = waypoints[0]
        only_node = G.nodes[only_id]
        return RoutedDigit(
            char=char,
            node_ids=[only_id],
            coords_m=np.array(
                [[float(only_node["x"]), float(only_node["y"])]], dtype=np.float64
            ),
            length_m=0.0,
        )

    def _weight_fn(graph: nx.Graph, u: int, v: int, edge_dict: dict[str, Any]) -> float:
        best = float("inf")
        du = node_dist.get(u)
        dv = node_dist.get(v)
        if du is None or dv is None:
            # Fallback if routing expands to the full graph outside the local bbox.
            nu, nv = graph.nodes[u], graph.nodes[v]
            mid = np.array(
                [
                    0.5 * (float(nu["x"]) + float(nv["x"])),
                    0.5 * (float(nu["y"]) + float(nv["y"])),
                ],
                dtype=np.float64,
            )
            d_stroke = float(stroke_tree.query(mid)[0])
        else:
            d_stroke = 0.5 * (du + dv)

        canonical = (u, v) if u <= v else (v, u)
        reuse_factor = _REUSE_PENALTY if canonical in used_edges else 1.0
        for attrs in edge_dict.values():
            elen = _edge_length(graph, u, v, attrs)  # type: ignore[arg-type]
            w = elen * (1.0 + penalty_k * d_stroke) * reuse_factor
            if w < best:
                best = w
        return best

    digit_node_ids: list[int] = []
    coord_chunks: list[np.ndarray] = []
    total_len = 0.0

    for src, dst in zip(waypoints[:-1], waypoints[1:]):
        try:
            leg = nx.shortest_path(
                H, src, dst, weight=lambda u, v, d: _weight_fn(H, u, v, d)
            )
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            try:
                leg = nx.shortest_path(
                    G, src, dst, weight=lambda u, v, d: _weight_fn(G, u, v, d)
                )
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue

        if not leg:
            continue

        for u, v in zip(leg[:-1], leg[1:]):
            attrs, elen = _best_parallel_edge(G, u, v, used_edges)
            total_len += elen
            seg_xy = _edge_coords(G, u, v, attrs)
            if coord_chunks:
                coord_chunks.append(seg_xy[1:])
            else:
                coord_chunks.append(seg_xy)
            canonical = (u, v) if u <= v else (v, u)
            used_edges.add(canonical)

        if digit_node_ids and digit_node_ids[-1] == leg[0]:
            digit_node_ids.extend(leg[1:])
        else:
            digit_node_ids.extend(leg)

    if coord_chunks:
        coords_m = np.vstack(coord_chunks)
    else:
        coords_m = np.empty((0, 2), dtype=np.float64)

    return RoutedDigit(
        char=char,
        node_ids=digit_node_ids,
        coords_m=coords_m,
        length_m=float(total_len),
    )


def route_target_on_graph(
    G: nx.MultiDiGraph,
    target: TargetText,
    placement: PlacementCandidate,
    penalty_k: float = 0.02,
    detour_radius_m: float = 250.0,
) -> RouteCandidate:
    """Route each digit stroke in ``target`` onto ``G`` with shape penalties.

    Digits are kept separate in ``RouteCandidate.routed_digits`` so GPX export
    can emit one ``<trkseg>`` per digit.
    """
    node_ids_list: list[int] = []
    node_xy_list: list[tuple[float, float]] = []
    for nid, data in G.nodes(data=True):
        if "x" in data and "y" in data:
            node_ids_list.append(nid)
            node_xy_list.append((float(data["x"]), float(data["y"])))

    all_node_ids = np.asarray(node_ids_list, dtype=object)
    if node_xy_list:
        all_node_xy = np.asarray(node_xy_list, dtype=np.float64)
    else:
        all_node_xy = np.empty((0, 2), dtype=np.float64)

    used_edges: set[tuple[int, int]] = set()
    routed_digits: list[RoutedDigit] = []

    for stroke_pts, ch in zip(target.digit_strokes, target.digit_chars):
        rd = _route_digit(
            G=G,
            all_node_ids=all_node_ids,
            all_node_xy=all_node_xy,
            stroke_pts=stroke_pts,
            char=ch,
            penalty_k=penalty_k,
            detour_radius_m=detour_radius_m,
            used_edges=used_edges,
        )
        routed_digits.append(rd)

    non_empty = [rd.coords_m for rd in routed_digits if rd.coords_m.shape[0] > 0]
    full_coords_m = (
        np.vstack(non_empty) if non_empty else np.empty((0, 2), dtype=np.float64)
    )

    score = score_route(target, routed_digits)

    return RouteCandidate(
        placement=placement,
        routed_digits=routed_digits,
        score=score,
        full_coords_m=full_coords_m,
        coords_latlon=None,
    )
