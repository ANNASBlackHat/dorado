"""Corner-only DP/Viterbi street router with spur removal and connectors."""

from __future__ import annotations

import heapq
import math
from typing import Any

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from dorado.models import PlacementCandidate, RouteCandidate, RoutedDigit, TargetText
from dorado.scoring import score_route

_REUSE_PENALTY = 1.5
_DEFAULT_MAX_CANDIDATES = 6
_TURN_FREE_DEG = 35.0
_TURN_PENALTY_PER_DEG = 1.5
_ANGLE_PENALTY_B = 0.8
_SNAP_PENALTY_WEIGHT = 1.0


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


def _point_to_segment_dist(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    """Euclidean distance from point (px, py) to segment (ax, ay)-(bx, by)."""
    dx = bx - ax
    dy = by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / seg_len_sq
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def _unique_neighbor_degree(G: nx.MultiDiGraph, nid: int) -> int:
    """Count distinct neighbor nodes connected to ``nid`` (ignoring direction/multiplicity)."""
    neighbors: set[int] = set()
    if nid in G:
        neighbors.update(G.successors(nid))
        neighbors.update(G.predecessors(nid))
        neighbors.discard(nid)
    return len(neighbors)


def _remove_spurs(node_ids: list[int], protected_nodes: set[int]) -> list[int]:
    """Strip immediate out-and-back spurs ``[..., a, b, a, ...]`` unless ``b`` is a corner."""
    if len(node_ids) < 3:
        return list(node_ids)

    cleaned = list(node_ids)
    changed = True
    while changed and len(cleaned) >= 3:
        changed = False
        out: list[int] = []
        for nid in cleaned:
            if len(out) >= 2 and nid == out[-2] and out[-1] not in protected_nodes:
                out.pop()
                changed = True
            else:
                out.append(nid)
        cleaned = out
    return cleaned


def _coords_from_node_ids(
    G: nx.MultiDiGraph,
    node_ids: list[int],
    used_edges: set[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, float]:
    """Build polyline coords and total length in meters from a sequence of node IDs."""
    if not node_ids:
        return np.empty((0, 2), dtype=np.float64), 0.0
    if len(node_ids) == 1:
        n = G.nodes[node_ids[0]]
        return np.array([[float(n["x"]), float(n["y"])]], dtype=np.float64), 0.0

    coord_chunks: list[np.ndarray] = []
    total_len = 0.0
    for u, v in zip(node_ids[:-1], node_ids[1:]):
        attrs, elen = _best_parallel_edge(G, u, v, used_edges or set())
        total_len += elen
        seg_xy = _edge_coords(G, u, v, attrs)
        if coord_chunks:
            coord_chunks.append(seg_xy[1:])
        else:
            coord_chunks.append(seg_xy)
        if used_edges is not None:
            canonical = (u, v) if u <= v else (v, u)
            used_edges.add(canonical)

    coords_m = np.vstack(coord_chunks) if coord_chunks else np.empty((0, 2), dtype=np.float64)
    return coords_m, float(total_len)


def _node_candidates_for_corners(
    sub_ids: np.ndarray,
    sub_xy: np.ndarray,
    inter_ids: np.ndarray,
    inter_xy: np.ndarray,
    corners: np.ndarray,
    max_radius: float,
    max_candidates: int = _DEFAULT_MAX_CANDIDATES,
) -> list[list[tuple[int, float]]]:
    """For each corner, return up to ``M`` nearest ``(node_id, snap_dist_m)`` candidates.

    Prefers intersection nodes (unique neighbor degree >= 3) within ``max_radius``,
    falling back to any local node if no intersections are nearby.
    """
    sub_tree = cKDTree(sub_xy)
    inter_tree = cKDTree(inter_xy) if inter_ids.size > 0 else None

    result: list[list[tuple[int, float]]] = []
    for corner in corners:
        cands: list[tuple[int, float]] = []
        if inter_tree is not None:
            k = min(max_candidates, inter_ids.size)
            dists, idxs = inter_tree.query(corner, k=k)
            dists_arr = np.atleast_1d(dists)
            idxs_arr = np.atleast_1d(idxs)
            for d, idx in zip(dists_arr.tolist(), idxs_arr.tolist()):
                if d <= max_radius:
                    cands.append((int(inter_ids[idx]), float(d)))

        if not cands:
            k = min(max_candidates, sub_ids.size)
            dists, idxs = sub_tree.query(corner, k=k)
            dists_arr = np.atleast_1d(dists)
            idxs_arr = np.atleast_1d(idxs)
            for d, idx in zip(dists_arr.tolist(), idxs_arr.tolist()):
                if d <= max_radius:
                    cands.append((int(sub_ids[idx]), float(d)))
            if not cands:
                d0, i0 = sub_tree.query(corner, k=1)
                cands.append((int(sub_ids[int(i0)]), float(d0)))

        result.append(cands)
    return result


def _state_expanded_dijkstra(
    G: nx.MultiDiGraph,
    src: int,
    targets: set[int],
    seg_a: np.ndarray,
    seg_b: np.ndarray,
    penalty_k: float,
    angle_penalty_b: float,
    used_edges: set[tuple[int, int]],
    allow_uturn: bool = False,
) -> dict[int, tuple[float, list[int]]]:
    """Run state-expanded Dijkstra from ``src`` to all nodes in ``targets``.

    State is ``(prev_node, curr_node)`` so turns sharper than 35 deg are penalized
    and immediate U-turns (``u -> v -> u``) are forbidden when ``allow_uturn=False``.
    """
    results: dict[int, tuple[float, list[int]]] = {}
    if src in targets:
        results[src] = (0.0, [src])
        if len(results) == len(targets):
            return results

    ax, ay = float(seg_a[0]), float(seg_a[1])
    bx, by = float(seg_b[0]), float(seg_b[1])
    seg_dx = bx - ax
    seg_dy = by - ay
    seg_len = math.hypot(seg_dx, seg_dy)
    if seg_len > 1e-9:
        seg_ux = seg_dx / seg_len
        seg_uy = seg_dy / seg_len
    else:
        seg_ux, seg_uy = 0.0, 0.0

    start_state: tuple[int | None, int] = (None, src)
    dist_map: dict[tuple[int | None, int], float] = {start_state: 0.0}
    parent_map: dict[tuple[int | None, int], tuple[int | None, int] | None] = {
        start_state: None
    }
    heap: list[tuple[float, int | None, int]] = [(0.0, None, src)]

    while heap:
        cost, prev, curr = heapq.heappop(heap)
        state = (prev, curr)
        if cost > dist_map.get(state, float("inf")) + 1e-12:
            continue

        if curr in targets and curr not in results:
            path: list[int] = []
            cur_s: tuple[int | None, int] | None = state
            while cur_s is not None:
                path.append(cur_s[1])
                cur_s = parent_map[cur_s]
            path.reverse()
            results[curr] = (cost, path)
            if len(results) == len(targets):
                break

        curr_node = G.nodes[curr]
        cx, cy = float(curr_node["x"]), float(curr_node["y"])

        if prev is not None:
            prev_node = G.nodes[prev]
            in_dx = cx - float(prev_node["x"])
            in_dy = cy - float(prev_node["y"])
            in_len = math.hypot(in_dx, in_dy)
        else:
            in_dx = in_dy = in_len = 0.0

        for nxt in G.successors(curr):
            if nxt == curr:
                continue
            if not allow_uturn and prev is not None and nxt == prev:
                continue

            edge_dict = G.get_edge_data(curr, nxt)
            if not edge_dict:
                continue

            nxt_node = G.nodes[nxt]
            nx_x, nx_y = float(nxt_node["x"]), float(nxt_node["y"])
            out_dx = nx_x - cx
            out_dy = nx_y - cy
            out_len = math.hypot(out_dx, out_dy)

            mid_x = 0.5 * (cx + nx_x)
            mid_y = 0.5 * (cy + nx_y)
            d_seg = _point_to_segment_dist(mid_x, mid_y, ax, ay, bx, by)

            if seg_len > 1e-9 and out_len > 1e-9:
                cos_seg = (out_dx * seg_ux + out_dy * seg_uy) / out_len
                angle_diff = 1.0 - abs(max(-1.0, min(1.0, cos_seg)))
            else:
                angle_diff = 0.0

            turn_penalty = 0.0
            if prev is not None and in_len > 1e-9 and out_len > 1e-9:
                if nxt == prev:
                    turn_penalty = 500.0
                else:
                    cos_turn = (in_dx * out_dx + in_dy * out_dy) / (in_len * out_len)
                    cos_turn = max(-1.0, min(1.0, cos_turn))
                    turn_deg = math.degrees(math.acos(cos_turn))
                    if turn_deg > _TURN_FREE_DEG:
                        turn_penalty = _TURN_PENALTY_PER_DEG * (turn_deg - _TURN_FREE_DEG)

            canonical = (curr, nxt) if curr <= nxt else (nxt, curr)
            reuse_factor = _REUSE_PENALTY if canonical in used_edges else 1.0

            best_step = float("inf")
            for attrs in edge_dict.values():
                elen = _edge_length(G, curr, nxt, attrs)
                run_mult = float(attrs.get("run_multiplier", 1.0))
                step = (
                    elen
                    * run_mult
                    * reuse_factor
                    * (1.0 + penalty_k * d_seg + angle_penalty_b * angle_diff)
                    + turn_penalty
                )
                if step < best_step:
                    best_step = step

            if not math.isfinite(best_step):
                continue

            next_state = (curr, nxt)
            next_cost = cost + best_step
            if next_cost + 1e-12 < dist_map.get(next_state, float("inf")):
                dist_map[next_state] = next_cost
                parent_map[next_state] = state
                heapq.heappush(heap, (next_cost, curr, nxt))

    return results


def _route_digit(
    G: nx.MultiDiGraph,
    all_node_ids: np.ndarray,
    all_node_xy: np.ndarray,
    corners: np.ndarray,
    char: str,
    digit_height_m: float,
    penalty_k: float,
    detour_radius_m: float,
    used_edges: set[tuple[int, int]],
    max_candidates: int = _DEFAULT_MAX_CANDIDATES,
) -> RoutedDigit:
    """Route a single digit corner-to-corner using DP over candidate intersections."""
    pts = np.asarray(corners, dtype=np.float64)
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

    inter_mask = np.array(
        [_unique_neighbor_degree(G, int(nid)) >= 3 for nid in sub_ids.tolist()],
        dtype=bool,
    )
    inter_ids = sub_ids[inter_mask]
    inter_xy = sub_xy[inter_mask]

    snap_radius = max(120.0, 0.35 * float(digit_height_m))
    corner_cands = _node_candidates_for_corners(
        sub_ids=sub_ids,
        sub_xy=sub_xy,
        inter_ids=inter_ids,
        inter_xy=inter_xy,
        corners=pts,
        max_radius=snap_radius,
        max_candidates=max_candidates,
    )

    n_corners = len(corner_cands)
    if n_corners == 1:
        only_id = corner_cands[0][0][0]
        coords_m, total_len = _coords_from_node_ids(G, [only_id])
        return RoutedDigit(
            char=char,
            node_ids=[only_id],
            coords_m=coords_m,
            length_m=total_len,
        )

    # DP over candidate intersections at each corner.
    dp_cost: list[list[float]] = [
        [_SNAP_PENALTY_WEIGHT * d for _, d in corner_cands[0]]
    ]
    dp_back: list[list[tuple[int, list[int]] | None]] = [
        [None for _ in corner_cands[0]]
    ]

    for k in range(n_corners - 1):
        curr_cands = corner_cands[k]
        next_cands = corner_cands[k + 1]
        seg_a = pts[k]
        seg_b = pts[k + 1]

        next_nodes_set = {nid for nid, _ in next_cands}
        pair_paths: dict[tuple[int, int], tuple[float, list[int]]] = {}

        for src_nid, _ in curr_cands:
            found = _state_expanded_dijkstra(
                H,
                src_nid,
                next_nodes_set,
                seg_a,
                seg_b,
                penalty_k=penalty_k,
                angle_penalty_b=_ANGLE_PENALTY_B,
                used_edges=used_edges,
                allow_uturn=False,
            )
            missing = next_nodes_set - set(found.keys())
            if missing:
                found_uturn = _state_expanded_dijkstra(
                    H,
                    src_nid,
                    missing,
                    seg_a,
                    seg_b,
                    penalty_k=penalty_k,
                    angle_penalty_b=_ANGLE_PENALTY_B,
                    used_edges=used_edges,
                    allow_uturn=True,
                )
                found.update(found_uturn)
            missing = next_nodes_set - set(found.keys())
            if missing:
                found_global = _state_expanded_dijkstra(
                    G,
                    src_nid,
                    missing,
                    seg_a,
                    seg_b,
                    penalty_k=penalty_k,
                    angle_penalty_b=_ANGLE_PENALTY_B,
                    used_edges=used_edges,
                    allow_uturn=True,
                )
                found.update(found_global)
            for dst_nid, val in found.items():
                pair_paths[(src_nid, dst_nid)] = val

        layer_cost: list[float] = []
        layer_back: list[tuple[int, list[int]] | None] = []
        for dst_nid, dst_snap in next_cands:
            best_val = float("inf")
            best_choice: tuple[int, list[int]] | None = None
            snap_pen = _SNAP_PENALTY_WEIGHT * dst_snap
            for i_src, (src_nid, _) in enumerate(curr_cands):
                prev_cost = dp_cost[k][i_src]
                if not math.isfinite(prev_cost):
                    continue
                seg_res = pair_paths.get((src_nid, dst_nid))
                if seg_res is None:
                    continue
                seg_cost, seg_path = seg_res
                total = prev_cost + seg_cost + snap_pen
                if total < best_val:
                    best_val = total
                    best_choice = (i_src, seg_path)
            layer_cost.append(best_val)
            layer_back.append(best_choice)

        dp_cost.append(layer_cost)
        dp_back.append(layer_back)

    # Backtrack best sequence of corner nodes and leg paths.
    last_costs = dp_cost[-1]
    best_last_idx = int(np.argmin(last_costs))
    if not math.isfinite(last_costs[best_last_idx]):
        return RoutedDigit(
            char=char,
            node_ids=[],
            coords_m=np.empty((0, 2), dtype=np.float64),
            length_m=0.0,
        )

    chosen_corners: set[int] = set()
    legs: list[list[int]] = []
    cur_idx = best_last_idx
    for k in range(n_corners - 1, -1, -1):
        chosen_corners.add(corner_cands[k][cur_idx][0])
        back = dp_back[k][cur_idx]
        if back is None:
            break
        prev_idx, seg_path = back
        legs.append(seg_path)
        cur_idx = prev_idx
    legs.reverse()

    raw_node_ids: list[int] = []
    for leg in legs:
        if not leg:
            continue
        if raw_node_ids and raw_node_ids[-1] == leg[0]:
            raw_node_ids.extend(leg[1:])
        else:
            raw_node_ids.extend(leg)

    clean_node_ids = _remove_spurs(raw_node_ids, protected_nodes=chosen_corners)
    coords_m, total_len = _coords_from_node_ids(G, clean_node_ids, used_edges=used_edges)

    return RoutedDigit(
        char=char,
        node_ids=clean_node_ids,
        coords_m=coords_m,
        length_m=total_len,
    )


def _route_connector(
    G: nx.MultiDiGraph,
    all_node_ids: np.ndarray,
    all_node_xy: np.ndarray,
    src: int,
    dst: int,
    detour_radius_m: float,
    used_edges: set[tuple[int, int]],
) -> np.ndarray:
    """Route a single continuous street connector between two digit endpoints."""
    if src == dst:
        n = G.nodes[src]
        return np.array([[float(n["x"]), float(n["y"])]], dtype=np.float64)

    n_src = G.nodes[src]
    n_dst = G.nodes[dst]
    seg_a = np.array([float(n_src["x"]), float(n_src["y"])], dtype=np.float64)
    seg_b = np.array([float(n_dst["x"]), float(n_dst["y"])], dtype=np.float64)

    min_x = min(seg_a[0], seg_b[0]) - detour_radius_m
    max_x = max(seg_a[0], seg_b[0]) + detour_radius_m
    min_y = min(seg_a[1], seg_b[1]) - detour_radius_m
    max_y = max(seg_a[1], seg_b[1]) + detour_radius_m

    in_box = (
        (all_node_xy[:, 0] >= min_x)
        & (all_node_xy[:, 0] <= max_x)
        & (all_node_xy[:, 1] >= min_y)
        & (all_node_xy[:, 1] <= max_y)
    )
    sub_ids = all_node_ids[in_box].tolist()
    H = G.subgraph(sub_ids) if sub_ids else G

    found = _state_expanded_dijkstra(
        H,
        src,
        {dst},
        seg_a,
        seg_b,
        penalty_k=0.01,
        angle_penalty_b=0.4,
        used_edges=used_edges,
        allow_uturn=False,
    )
    if dst not in found:
        found = _state_expanded_dijkstra(
            G,
            src,
            {dst},
            seg_a,
            seg_b,
            penalty_k=0.01,
            angle_penalty_b=0.4,
            used_edges=used_edges,
            allow_uturn=True,
        )

    if dst not in found:
        return np.empty((0, 2), dtype=np.float64)

    _, path = found[dst]
    path = _remove_spurs(path, protected_nodes={src, dst})
    coords_m, _ = _coords_from_node_ids(G, path, used_edges=used_edges)
    return coords_m


def route_target_on_graph(
    G: nx.MultiDiGraph,
    target: TargetText,
    placement: PlacementCandidate,
    penalty_k: float = 0.02,
    detour_radius_m: float = 250.0,
) -> RouteCandidate:
    """Route each digit in ``target`` onto ``G`` using corner-only DP routing.

    Digits are kept separate in ``RouteCandidate.routed_digits`` and street
    connectors between adjacent digits are stored in ``connector_coords_m``.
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

    use_corners = (
        len(target.digit_corners) == len(target.digit_strokes)
        and len(target.digit_corners) > 0
    )

    for i, (stroke_pts, ch) in enumerate(zip(target.digit_strokes, target.digit_chars)):
        if use_corners and np.asarray(target.digit_corners[i]).size > 0:
            corners_i = target.digit_corners[i]
        else:
            corners_i = stroke_pts

        rd = _route_digit(
            G=G,
            all_node_ids=all_node_ids,
            all_node_xy=all_node_xy,
            corners=corners_i,
            char=ch,
            digit_height_m=placement.digit_height_m,
            penalty_k=penalty_k,
            detour_radius_m=detour_radius_m,
            used_edges=used_edges,
        )
        routed_digits.append(rd)

    # Route single continuous street connectors between adjacent non-empty digits.
    connector_coords_m: list[np.ndarray] = []
    prev_end_node: int | None = None
    for rd in routed_digits:
        if not rd.node_ids:
            continue
        if prev_end_node is not None and all_node_ids.size > 0:
            conn_xy = _route_connector(
                G=G,
                all_node_ids=all_node_ids,
                all_node_xy=all_node_xy,
                src=prev_end_node,
                dst=rd.node_ids[0],
                detour_radius_m=detour_radius_m,
                used_edges=used_edges,
            )
            connector_coords_m.append(conn_xy)
        prev_end_node = rd.node_ids[-1]

    # Concatenate digits interleaved with connectors into full_coords_m.
    full_chunks: list[np.ndarray] = []
    conn_idx = 0
    for rd in routed_digits:
        if rd.coords_m.shape[0] == 0:
            continue
        if full_chunks and conn_idx < len(connector_coords_m):
            c_xy = connector_coords_m[conn_idx]
            conn_idx += 1
            if c_xy.shape[0] > 0:
                full_chunks.append(c_xy)
        full_chunks.append(rd.coords_m)

    full_coords_m = (
        np.vstack(full_chunks) if full_chunks else np.empty((0, 2), dtype=np.float64)
    )

    score = score_route(
        target,
        routed_digits,
        connector_coords_m=connector_coords_m,
        digit_height_m=placement.digit_height_m,
    )

    return RouteCandidate(
        placement=placement,
        routed_digits=routed_digits,
        score=score,
        full_coords_m=full_coords_m,
        coords_latlon=None,
        connector_coords_m=connector_coords_m,
    )
