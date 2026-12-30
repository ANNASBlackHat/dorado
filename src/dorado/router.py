"""Corner-only DP/Viterbi street router with spur removal and connectors."""

from __future__ import annotations

from dataclasses import dataclass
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
_LOOP_CLOSED_TOL = 1e-3
_MAX_MODES_PER_DIGIT = 4
_RETRACE_COST_WEIGHT = 0.25
_CONN_DETOUR_FACTOR = 1.8
_CONN_DETOUR_ALLOWANCE_M = 80.0
_CONN_DETOUR_PENALTY_PER_M = 5.0
_CONN_INTERIOR_BASE_PENALTY = 1200.0
_CONN_INTERIOR_SAMPLE_PENALTY = 40.0
_CONN_MIXED_CORRIDOR_PENALTY_FACTOR = 1.5
_CONN_TOPLINE_PREF_PENALTY_FACTOR = 0.35
_CONN_CORRIDOR_SWITCH_PENALTY_FACTOR = 0.6


@dataclass(frozen=True)
class _TraversalMode:
    """One candidate entry/exit traversal for a single digit."""

    name: str
    core_corners: np.ndarray
    prefix_corners: np.ndarray | None = None
    suffix_corners: np.ndarray | None = None


@dataclass(frozen=True)
class _RoutedMode:
    """Routed result for a single traversal mode of a digit."""

    mode_name: str
    routed_digit: RoutedDigit
    cost: float
    edges: frozenset[tuple[int, int]]


def _word_axes(angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Return unit ``(ux, uy)`` axes for a placement rotation angle."""
    rad = math.radians(float(angle_deg))
    c = math.cos(rad)
    s = math.sin(rad)
    return np.array([c, s], dtype=np.float64), np.array([-s, c], dtype=np.float64)


def _shortest_loop_arc(loop: np.ndarray, start_idx: int, end_idx: int) -> np.ndarray | None:
    """Return the shortest corner sequence along closed ``loop`` from ``start_idx`` to ``end_idx``."""
    m = loop.shape[0]
    if m < 2 or start_idx == end_idx:
        return None
    fwd_steps = (end_idx - start_idx) % m
    bwd_steps = (start_idx - end_idx) % m
    if fwd_steps <= bwd_steps:
        idxs = [(start_idx + k) % m for k in range(fwd_steps + 1)]
    else:
        idxs = [(start_idx - k) % m for k in range(bwd_steps + 1)]
    return loop[idxs].copy()


def _corner_key(pt: np.ndarray) -> tuple[float, float]:
    """Quantized hashable key for deduplicating identical corner coordinates."""
    return (round(float(pt[0]), 2), round(float(pt[1]), 2))


def _extreme_corner_indices(
    pts: np.ndarray, ux: np.ndarray, uy: np.ndarray
) -> tuple[int, int, int, int, float, float]:
    """Return ``(bl_idx, br_idx, tl_idx, tr_idx, y_min, y_max)`` in word-local coords."""
    origin = pts[0]
    rel = pts - origin
    lx = rel @ ux
    ly = rel @ uy
    y_min = float(np.min(ly))
    y_max = float(np.max(ly))
    h = y_max - y_min
    tol_y = 0.25 * h if h > 1e-6 else 1e-3

    bottom_idxs = np.where(ly <= y_min + tol_y)[0]
    top_idxs = np.where(ly >= y_max - tol_y)[0]

    bl_idx = int(bottom_idxs[int(np.argmin(lx[bottom_idxs]))])
    br_idx = int(bottom_idxs[int(np.argmax(lx[bottom_idxs]))])
    tl_idx = int(top_idxs[int(np.argmin(lx[top_idxs]))])
    tr_idx = int(top_idxs[int(np.argmax(lx[top_idxs]))])
    return bl_idx, br_idx, tl_idx, tr_idx, y_min, y_max


def _build_traversal_modes(
    corners: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    max_modes: int = _MAX_MODES_PER_DIGIT,
) -> list[_TraversalMode]:
    """Build candidate traversal modes (including retracing) for one digit."""
    pts = np.asarray(corners, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return [_TraversalMode(name="forward", core_corners=pts)]

    is_closed = (
        pts.shape[0] >= 4
        and float(np.linalg.norm(pts[0] - pts[-1])) < _LOOP_CLOSED_TOL
    )

    candidates: list[_TraversalMode] = []

    if is_closed:
        loop = pts[:-1]
        bl_idx, br_idx, tl_idx, tr_idx, _, _ = _extreme_corner_indices(loop, ux, uy)
        m = loop.shape[0]

        def _rotated(start: int) -> np.ndarray:
            seq = np.roll(loop, -start, axis=0)
            return np.vstack([seq, seq[0:1]])

        # Prefer baseline and topline entry/exit pairs for clean inter-digit connectors.
        if bl_idx != br_idx:
            candidates.append(
                _TraversalMode(
                    name="loop_bl_to_br",
                    core_corners=_rotated(bl_idx),
                    suffix_corners=_shortest_loop_arc(loop, bl_idx, br_idx),
                )
            )
            candidates.append(
                _TraversalMode(
                    name="loop_br_to_bl",
                    core_corners=_rotated(br_idx),
                    suffix_corners=_shortest_loop_arc(loop, br_idx, bl_idx),
                )
            )
        if tl_idx != tr_idx:
            candidates.append(
                _TraversalMode(
                    name="loop_tl_to_tr",
                    core_corners=_rotated(tl_idx),
                    suffix_corners=_shortest_loop_arc(loop, tl_idx, tr_idx),
                )
            )
            candidates.append(
                _TraversalMode(
                    name="loop_tr_to_tl",
                    core_corners=_rotated(tr_idx),
                    suffix_corners=_shortest_loop_arc(loop, tr_idx, tl_idx),
                )
            )

        candidates.append(_TraversalMode(name="forward", core_corners=pts))
        candidates.append(_TraversalMode(name="reversed", core_corners=pts[::-1].copy()))
    else:
        candidates.append(_TraversalMode(name="forward", core_corners=pts))
        rev_pts = pts[::-1].copy()
        candidates.append(_TraversalMode(name="reversed", core_corners=rev_pts))

        bl_idx, br_idx, tl_idx, tr_idx, y_min, y_max = _extreme_corner_indices(pts, ux, uy)
        rel = pts - pts[0]
        ly = rel @ uy
        h = y_max - y_min
        tol_y = 0.20 * h if h > 1e-6 else 1e-3
        bottom_set = set(np.where(ly <= y_min + tol_y)[0].tolist())
        top_set = set(np.where(ly >= y_max - tol_y)[0].tolist())

        # Helper to build a prefix or suffix retracing along `seq` to/from a target index.
        n = pts.shape[0]
        bottom_sorted = sorted(bottom_set, key=lambda idx: abs(idx - 0))
        top_sorted = sorted(top_set, key=lambda idx: abs(idx - 0))

        # retrace_from_baseline: enter at nearest bottom corner, retrace along C to C[0], draw forward.
        if 0 not in bottom_set and bottom_sorted:
            b_idx = bl_idx if bl_idx != 0 else bottom_sorted[0]
            prefix = pts[b_idx::-1].copy()
            if prefix.shape[0] >= 2:
                candidates.append(
                    _TraversalMode(
                        name="retrace_from_baseline",
                        core_corners=pts,
                        prefix_corners=prefix,
                    )
                )

        # retrace_to_baseline: draw forward to C[-1], retrace along C back to nearest bottom corner.
        if (n - 1) not in bottom_set and bottom_set:
            b_idx = min(bottom_set, key=lambda idx: abs((n - 1) - idx))
            suffix = pts[n - 1 : b_idx - 1 : -1].copy() if b_idx > 0 else pts[::-1].copy()
            if suffix.shape[0] >= 2:
                candidates.append(
                    _TraversalMode(
                        name="retrace_to_baseline",
                        core_corners=pts,
                        suffix_corners=suffix,
                    )
                )

        # Also offer baseline entry for the reversed traversal when its start isn't on the baseline.
        if (n - 1) not in bottom_set and bottom_set:
            b_idx = min(bottom_set, key=lambda idx: abs((n - 1) - idx))
            prefix = pts[b_idx:].copy()
            if prefix.shape[0] >= 2:
                candidates.append(
                    _TraversalMode(
                        name="rev_retrace_from_baseline",
                        core_corners=rev_pts,
                        prefix_corners=prefix,
                    )
                )

        # And baseline exit for the reversed traversal when its end (index 0) isn't on the baseline.
        if 0 not in bottom_set and bottom_set:
            b_idx = bl_idx if bl_idx != 0 else bottom_sorted[0]
            suffix = pts[: b_idx + 1].copy()
            if suffix.shape[0] >= 2:
                candidates.append(
                    _TraversalMode(
                        name="rev_retrace_to_baseline",
                        core_corners=rev_pts,
                        suffix_corners=suffix,
                    )
                )

        # Topline retrace fallbacks if endpoints aren't already on the topline.
        if 0 not in top_set and top_sorted:
            t_idx = tl_idx if tl_idx != 0 else top_sorted[0]
            prefix = pts[t_idx::-1].copy()
            if prefix.shape[0] >= 2:
                candidates.append(
                    _TraversalMode(
                        name="retrace_from_topline",
                        core_corners=pts,
                        prefix_corners=prefix,
                    )
                )
        if (n - 1) not in top_set and top_set:
            t_idx = min(top_set, key=lambda idx: abs((n - 1) - idx))
            suffix = pts[n - 1 : t_idx - 1 : -1].copy() if t_idx > 0 else pts[::-1].copy()
            if suffix.shape[0] >= 2:
                candidates.append(
                    _TraversalMode(
                        name="retrace_to_topline",
                        core_corners=pts,
                        suffix_corners=suffix,
                    )
                )

    # Deduplicate by (start_corner, end_corner), keeping the earliest (highest-priority) mode.
    deduped: list[_TraversalMode] = []
    seen_pairs: set[tuple[tuple[float, float], tuple[float, float]]] = set()
    for mode in candidates:
        start_pt = mode.prefix_corners[0] if mode.prefix_corners is not None else mode.core_corners[0]
        end_pt = mode.suffix_corners[-1] if mode.suffix_corners is not None else mode.core_corners[-1]
        pair_key = (_corner_key(start_pt), _corner_key(end_pt))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)
        deduped.append(mode)
        if len(deduped) >= max_modes:
            break

    return deduped if deduped else [_TraversalMode(name="forward", core_corners=pts)]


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
    reuse_penalty: float = _REUSE_PENALTY,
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
            reuse_factor = reuse_penalty if canonical in used_edges else 1.0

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


def _route_corner_sequence(
    G: nx.MultiDiGraph,
    H: nx.MultiDiGraph,
    sub_ids: np.ndarray,
    sub_xy: np.ndarray,
    inter_ids: np.ndarray,
    inter_xy: np.ndarray,
    corners: np.ndarray,
    snap_radius: float,
    penalty_k: float,
    used_edges: set[tuple[int, int]],
    max_candidates: int = _DEFAULT_MAX_CANDIDATES,
    reuse_penalty: float = _REUSE_PENALTY,
    pin_start_node: int | None = None,
    pin_end_node: int | None = None,
) -> tuple[list[int], set[int], float]:
    """Route a sequence of corners on ``H`` (falling back to ``G``) using DP."""
    pts = np.asarray(corners, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0 or sub_ids.size == 0:
        return [], set(), float("inf")

    corner_cands = _node_candidates_for_corners(
        sub_ids=sub_ids,
        sub_xy=sub_xy,
        inter_ids=inter_ids,
        inter_xy=inter_xy,
        corners=pts,
        max_radius=snap_radius,
        max_candidates=max_candidates,
    )
    if pin_start_node is not None:
        corner_cands[0] = [(pin_start_node, 0.0)]
    if pin_end_node is not None:
        corner_cands[-1] = [(pin_end_node, 0.0)]

    n_corners = len(corner_cands)
    if n_corners == 1:
        only_id = corner_cands[0][0][0]
        return [only_id], {only_id}, 0.0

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
                reuse_penalty=reuse_penalty,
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
                    reuse_penalty=reuse_penalty,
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
                    reuse_penalty=reuse_penalty,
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

    last_costs = dp_cost[-1]
    best_last_idx = int(np.argmin(last_costs))
    best_total_cost = float(last_costs[best_last_idx])
    if not math.isfinite(best_total_cost):
        return [], set(), float("inf")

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
    return clean_node_ids, chosen_corners, best_total_cost


def _edges_from_node_ids(node_ids: list[int]) -> set[tuple[int, int]]:
    """Return canonical undirected edge pairs traversed by ``node_ids``."""
    edges: set[tuple[int, int]] = set()
    for u, v in zip(node_ids[:-1], node_ids[1:]):
        edges.add((u, v) if u <= v else (v, u))
    return edges


def _route_digit_mode(
    G: nx.MultiDiGraph,
    all_node_ids: np.ndarray,
    all_node_xy: np.ndarray,
    mode: _TraversalMode,
    char: str,
    digit_height_m: float,
    penalty_k: float,
    detour_radius_m: float,
    used_edges: set[tuple[int, int]],
    max_candidates: int = _DEFAULT_MAX_CANDIDATES,
) -> _RoutedMode | None:
    """Route one traversal mode for a digit, applying zero reuse penalty on deliberate retraces."""
    core_pts = np.asarray(mode.core_corners, dtype=np.float64)
    if core_pts.ndim != 2 or core_pts.shape[0] == 0 or all_node_ids.size == 0:
        return None

    bbox_parts = [core_pts]
    if mode.prefix_corners is not None and mode.prefix_corners.size > 0:
        bbox_parts.append(np.asarray(mode.prefix_corners, dtype=np.float64))
    if mode.suffix_corners is not None and mode.suffix_corners.size > 0:
        bbox_parts.append(np.asarray(mode.suffix_corners, dtype=np.float64))
    all_pts = np.vstack(bbox_parts)

    min_x, min_y = np.min(all_pts, axis=0) - detour_radius_m
    max_x, max_y = np.max(all_pts, axis=0) + detour_radius_m
    in_box = (
        (all_node_xy[:, 0] >= min_x)
        & (all_node_xy[:, 0] <= max_x)
        & (all_node_xy[:, 1] >= min_y)
        & (all_node_xy[:, 1] <= max_y)
    )
    sub_ids = all_node_ids[in_box]
    sub_xy = all_node_xy[in_box]
    if sub_ids.size == 0:
        return None

    H = G.subgraph(sub_ids.tolist())
    inter_mask = np.array(
        [_unique_neighbor_degree(G, int(nid)) >= 3 for nid in sub_ids.tolist()],
        dtype=bool,
    )
    inter_ids = sub_ids[inter_mask]
    inter_xy = sub_xy[inter_mask]
    snap_radius = max(120.0, 0.35 * float(digit_height_m))

    core_nodes, _, core_cost = _route_corner_sequence(
        G=G,
        H=H,
        sub_ids=sub_ids,
        sub_xy=sub_xy,
        inter_ids=inter_ids,
        inter_xy=inter_xy,
        corners=core_pts,
        snap_radius=snap_radius,
        penalty_k=penalty_k,
        used_edges=used_edges,
        max_candidates=max_candidates,
        reuse_penalty=_REUSE_PENALTY,
    )
    if not core_nodes or not math.isfinite(core_cost):
        return None

    # Deliberate retracing along edges already in this digit's path incurs zero reuse penalty.
    digit_edges = _edges_from_node_ids(core_nodes)
    full_nodes: list[int] = []
    retrace_len_m = 0.0

    if mode.prefix_corners is not None and mode.prefix_corners.shape[0] >= 2:
        pref_nodes, _, pref_cost = _route_corner_sequence(
            G=G,
            H=H,
            sub_ids=sub_ids,
            sub_xy=sub_xy,
            inter_ids=inter_ids,
            inter_xy=inter_xy,
            corners=mode.prefix_corners,
            snap_radius=snap_radius,
            penalty_k=penalty_k,
            used_edges=digit_edges,
            max_candidates=max_candidates,
            reuse_penalty=1.0,
            pin_end_node=core_nodes[0],
        )
        if not pref_nodes or not math.isfinite(pref_cost):
            return None
        _, pref_len = _coords_from_node_ids(G, pref_nodes)
        retrace_len_m += pref_len
        full_nodes.extend(pref_nodes)
        digit_edges.update(_edges_from_node_ids(pref_nodes))

    if full_nodes and full_nodes[-1] == core_nodes[0]:
        full_nodes.extend(core_nodes[1:])
    else:
        full_nodes.extend(core_nodes)

    if mode.suffix_corners is not None and mode.suffix_corners.shape[0] >= 2:
        suff_nodes, _, suff_cost = _route_corner_sequence(
            G=G,
            H=H,
            sub_ids=sub_ids,
            sub_xy=sub_xy,
            inter_ids=inter_ids,
            inter_xy=inter_xy,
            corners=mode.suffix_corners,
            snap_radius=snap_radius,
            penalty_k=penalty_k,
            used_edges=digit_edges,
            max_candidates=max_candidates,
            reuse_penalty=1.0,
            pin_start_node=core_nodes[-1],
        )
        if not suff_nodes or not math.isfinite(suff_cost):
            return None
        _, suff_len = _coords_from_node_ids(G, suff_nodes)
        retrace_len_m += suff_len
        if full_nodes and full_nodes[-1] == suff_nodes[0]:
            full_nodes.extend(suff_nodes[1:])
        else:
            full_nodes.extend(suff_nodes)
        digit_edges.update(_edges_from_node_ids(suff_nodes))

    coords_m, total_len = _coords_from_node_ids(G, full_nodes)
    rd = RoutedDigit(
        char=char,
        node_ids=full_nodes,
        coords_m=coords_m,
        length_m=total_len,
    )
    mode_cost = core_cost + _RETRACE_COST_WEIGHT * retrace_len_m
    return _RoutedMode(
        mode_name=mode.name,
        routed_digit=rd,
        cost=float(mode_cost),
        edges=frozenset(digit_edges),
    )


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

    res = _route_digit_mode(
        G=G,
        all_node_ids=all_node_ids,
        all_node_xy=all_node_xy,
        mode=_TraversalMode(name="forward", core_corners=pts),
        char=char,
        digit_height_m=digit_height_m,
        penalty_k=penalty_k,
        detour_radius_m=detour_radius_m,
        used_edges=used_edges,
        max_candidates=max_candidates,
    )
    if res is None:
        return RoutedDigit(
            char=char,
            node_ids=[],
            coords_m=np.empty((0, 2), dtype=np.float64),
            length_m=0.0,
        )
    used_edges.update(res.edges)
    return res.routed_digit


def _resample_polyline_m(coords: np.ndarray, step_m: float = 20.0) -> np.ndarray:
    """Resample a polyline at approximately uniform arc-length intervals."""
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return pts
    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total_len = float(np.sum(seg_lens))
    if total_len <= 1e-9:
        return pts[:1]
    cum_len = np.concatenate(([0.0], np.cumsum(seg_lens)))
    n = max(2, int(np.ceil(total_len / step_m)) + 1)
    s = np.linspace(0.0, total_len, n)
    return np.column_stack((np.interp(s, cum_len, pts[:, 0]), np.interp(s, cum_len, pts[:, 1])))


def _connector_cost_and_corridor(
    conn_xy: np.ndarray,
    conn_len: float,
    src_xy: np.ndarray,
    dst_xy: np.ndarray,
    digit_boxes_local: list[tuple[float, float, float, float]],
    origin: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    word_y_min: float,
    word_y_max: float,
    digit_height_m: float,
) -> tuple[float, str]:
    """Score a routed connector polyline and classify its corridor.

    Returns ``(cost, corridor)`` where ``corridor`` is one of ``"baseline"``,
    ``"topline"``, or ``"mixed"``.
    """
    if conn_xy.shape[0] == 0:
        return float("inf"), "mixed"

    direct_dist = float(np.linalg.norm(dst_xy - src_xy))
    cost = float(conn_len)

    # Strong penalty for connectors exceeding 1.8 * direct_dist + 80 m.
    max_ok_len = _CONN_DETOUR_FACTOR * direct_dist + _CONN_DETOUR_ALLOWANCE_M
    if conn_len > max_ok_len:
        cost += _CONN_DETOUR_PENALTY_PER_M * (conn_len - max_ok_len)

    # Check corridor membership for endpoints.
    word_h = max(1e-6, word_y_max - word_y_min)
    corr_band = 0.20 * word_h
    src_ly = float((src_xy - origin) @ uy)
    dst_ly = float((dst_xy - origin) @ uy)
    src_bot = src_ly <= word_y_min + corr_band
    dst_bot = dst_ly <= word_y_min + corr_band
    src_top = src_ly >= word_y_max - corr_band
    dst_top = dst_ly >= word_y_max - corr_band

    if src_bot and dst_bot:
        corridor = "baseline"
    elif src_top and dst_top:
        corridor = "topline"
        cost += _CONN_TOPLINE_PREF_PENALTY_FACTOR * max(digit_height_m, word_h)
    else:
        corridor = "mixed"
        cost += _CONN_MIXED_CORRIDOR_PENALTY_FACTOR * max(digit_height_m, word_h)

    # Strong penalty if any sampled point of the connector passes through a digit's interior
    # (away from the top/bottom baseline corridor).
    sampled = _resample_polyline_m(conn_xy, step_m=20.0)
    if sampled.shape[0] > 0:
        rel = sampled - origin
        slx = rel @ ux
        sly = rel @ uy

        interior_hits = 0
        for min_lx, max_lx, min_ly, max_ly in digit_boxes_local:
            bw = max_lx - min_lx
            bh = max_ly - min_ly
            if bw <= 1e-6 or bh <= 1e-6:
                continue
            pad_x = 0.05 * bw
            pad_y = 0.15 * bh
            in_interior = (
                (slx > min_lx + pad_x)
                & (slx < max_lx - pad_x)
                & (sly > min_ly + pad_y)
                & (sly < max_ly - pad_y)
            )
            interior_hits += int(np.sum(in_interior))

        if interior_hits > 0:
            cost += (
                _CONN_INTERIOR_BASE_PENALTY
                + _CONN_INTERIOR_SAMPLE_PENALTY * interior_hits
            )
        elif corridor in ("baseline", "topline"):
            # Mildly penalize vertical wandering into the mid-band even outside digit boxes.
            mid_band = (sly > word_y_min + corr_band) & (sly < word_y_max - corr_band)
            mid_hits = int(np.sum(mid_band))
            if mid_hits > 0:
                cost += 0.5 * _CONN_INTERIOR_SAMPLE_PENALTY * mid_hits

    return float(cost), corridor


def _route_connector(
    G: nx.MultiDiGraph,
    all_node_ids: np.ndarray,
    all_node_xy: np.ndarray,
    src: int,
    dst: int,
    detour_radius_m: float,
    used_edges: set[tuple[int, int]],
    mark_used: bool = True,
) -> tuple[np.ndarray, float]:
    """Route a single continuous street connector between two digit endpoints."""
    if src == dst:
        n = G.nodes[src]
        return np.array([[float(n["x"]), float(n["y"])]], dtype=np.float64), 0.0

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
        return np.empty((0, 2), dtype=np.float64), float("inf")

    _, path = found[dst]
    path = _remove_spurs(path, protected_nodes={src, dst})
    coords_m, conn_len = _coords_from_node_ids(
        G, path, used_edges=used_edges if mark_used else None
    )
    return coords_m, conn_len


def route_target_on_graph(
    G: nx.MultiDiGraph,
    target: TargetText,
    placement: PlacementCandidate,
    penalty_k: float = 0.02,
    detour_radius_m: float = 250.0,
) -> RouteCandidate:
    """Route each digit in ``target`` onto ``G`` with joint entry/exit DP selection.

    Each digit builds candidate traversal modes (forward, reversed, and deliberate
    retracing modes for closed loops or open digits so entry/exit can sit on the
    baseline or topline).  A word-level DP then selects one mode per digit to
    minimize digit routing cost plus inter-digit connector cost, preferring clean,
    consistent baseline or topline connectors without interior cuts.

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

    ux, uy = _word_axes(placement.angle_deg)
    use_corners = (
        len(target.digit_corners) == len(target.digit_strokes)
        and len(target.digit_corners) > 0
    )

    per_digit_corners: list[np.ndarray] = []
    for i, stroke_pts in enumerate(target.digit_strokes):
        if use_corners and np.asarray(target.digit_corners[i]).size > 0:
            per_digit_corners.append(np.asarray(target.digit_corners[i], dtype=np.float64))
        else:
            per_digit_corners.append(np.asarray(stroke_pts, dtype=np.float64))

    # Build word-local digit bounding boxes for connector interior-crossing checks.
    non_empty_pts = [p for p in per_digit_corners if p.ndim == 2 and p.shape[0] > 0]
    if non_empty_pts:
        origin = np.mean(np.vstack(non_empty_pts), axis=0)
        digit_boxes_local: list[tuple[float, float, float, float]] = []
        word_y_min = float("inf")
        word_y_max = float("-inf")
        for pts in per_digit_corners:
            if pts.ndim != 2 or pts.shape[0] == 0:
                continue
            rel = pts - origin
            lx = rel @ ux
            ly = rel @ uy
            bx_min, bx_max = float(np.min(lx)), float(np.max(lx))
            by_min, by_max = float(np.min(ly)), float(np.max(ly))
            digit_boxes_local.append((bx_min, bx_max, by_min, by_max))
            word_y_min = min(word_y_min, by_min)
            word_y_max = max(word_y_max, by_max)
        if not math.isfinite(word_y_min):
            word_y_min = 0.0
            word_y_max = float(placement.digit_height_m)
    else:
        origin = np.zeros(2, dtype=np.float64)
        digit_boxes_local = []
        word_y_min = 0.0
        word_y_max = float(placement.digit_height_m)

    # Route candidate traversal modes per digit.
    digit_mode_options: list[list[_RoutedMode]] = []
    for i, (corners_i, ch) in enumerate(zip(per_digit_corners, target.digit_chars)):
        modes = _build_traversal_modes(corners_i, ux, uy, max_modes=_MAX_MODES_PER_DIGIT)
        routed_modes: list[_RoutedMode] = []
        for mode in modes:
            rm = _route_digit_mode(
                G=G,
                all_node_ids=all_node_ids,
                all_node_xy=all_node_xy,
                mode=mode,
                char=ch,
                digit_height_m=placement.digit_height_m,
                penalty_k=penalty_k,
                detour_radius_m=detour_radius_m,
                used_edges=set(),
            )
            if rm is not None and rm.routed_digit.node_ids:
                routed_modes.append(rm)
        digit_mode_options.append(routed_modes)

    # Joint word-level DP selecting one mode per digit to minimize
    # digit_cost(mode_i) + connector_cost(end(mode_i), start(mode_{i+1})).
    n_digits = len(digit_mode_options)
    conn_cache: dict[tuple[int, int], tuple[np.ndarray, float, float, str]] = {}

    def _eval_conn(src_nid: int, dst_nid: int) -> tuple[np.ndarray, float, float, str]:
        key = (src_nid, dst_nid)
        if key in conn_cache:
            return conn_cache[key]
        conn_xy, conn_len = _route_connector(
            G=G,
            all_node_ids=all_node_ids,
            all_node_xy=all_node_xy,
            src=src_nid,
            dst=dst_nid,
            detour_radius_m=detour_radius_m,
            used_edges=set(),
            mark_used=False,
        )
        n_src = G.nodes[src_nid]
        n_dst = G.nodes[dst_nid]
        src_xy = np.array([float(n_src["x"]), float(n_src["y"])], dtype=np.float64)
        dst_xy = np.array([float(n_dst["x"]), float(n_dst["y"])], dtype=np.float64)
        c_cost, corridor = _connector_cost_and_corridor(
            conn_xy=conn_xy,
            conn_len=conn_len,
            src_xy=src_xy,
            dst_xy=dst_xy,
            digit_boxes_local=digit_boxes_local,
            origin=origin,
            ux=ux,
            uy=uy,
            word_y_min=word_y_min,
            word_y_max=word_y_max,
            digit_height_m=placement.digit_height_m,
        )
        val = (conn_xy, conn_len, c_cost, corridor)
        conn_cache[key] = val
        return val

    # DP state: list per digit of dicts mapping (mode_idx, prev_corridor) -> cost.
    routed_digits: list[RoutedDigit] = []
    chosen_modes: list[_RoutedMode | None] = [None] * n_digits
    non_empty_indices = [i for i, opts in enumerate(digit_mode_options) if opts]

    if non_empty_indices:
        first_i = non_empty_indices[0]
        dp_states: list[dict[tuple[int, str], float]] = [
            {(m_idx, "none"): opt.cost for m_idx, opt in enumerate(digit_mode_options[first_i])}
        ]
        dp_back: list[dict[tuple[int, str], tuple[int, str] | None]] = [
            {(m_idx, "none"): None for m_idx in range(len(digit_mode_options[first_i]))}
        ]

        switch_penalty = _CONN_CORRIDOR_SWITCH_PENALTY_FACTOR * max(
            placement.digit_height_m, word_y_max - word_y_min
        )

        for pos in range(1, len(non_empty_indices)):
            prev_i = non_empty_indices[pos - 1]
            curr_i = non_empty_indices[pos]
            prev_opts = digit_mode_options[prev_i]
            curr_opts = digit_mode_options[curr_i]
            prev_layer = dp_states[-1]

            curr_layer: dict[tuple[int, str], float] = {}
            curr_back: dict[tuple[int, str], tuple[int, str] | None] = {}

            for (pm_idx, prev_corr), prev_cost in prev_layer.items():
                end_nid = prev_opts[pm_idx].routed_digit.node_ids[-1]
                for cm_idx, c_opt in enumerate(curr_opts):
                    start_nid = c_opt.routed_digit.node_ids[0]
                    _, _, c_cost, corr = _eval_conn(end_nid, start_nid)
                    if not math.isfinite(c_cost):
                        continue
                    corr_switch = (
                        switch_penalty
                        if prev_corr in ("baseline", "topline")
                        and corr in ("baseline", "topline")
                        and prev_corr != corr
                        else 0.0
                    )
                    total = prev_cost + c_opt.cost + c_cost + corr_switch
                    state_key = (cm_idx, corr)
                    if total < curr_layer.get(state_key, float("inf")):
                        curr_layer[state_key] = total
                        curr_back[state_key] = (pm_idx, prev_corr)

            if not curr_layer:
                # Fallback if no finite connector exists: pick lowest-cost mode per digit independently.
                best_cm = min(range(len(curr_opts)), key=lambda idx: curr_opts[idx].cost)
                best_prev = min(prev_layer.items(), key=lambda kv: kv[1])[0]
                curr_layer[(best_cm, "mixed")] = prev_layer[best_prev] + curr_opts[best_cm].cost
                curr_back[(best_cm, "mixed")] = best_prev

            dp_states.append(curr_layer)
            dp_back.append(curr_back)

        # Backtrack optimal mode sequence.
        last_layer = dp_states[-1]
        best_state = min(last_layer.items(), key=lambda kv: kv[1])[0]
        state_cursor: tuple[int, str] | None = best_state
        for pos in range(len(non_empty_indices) - 1, -1, -1):
            d_idx = non_empty_indices[pos]
            assert state_cursor is not None
            m_idx = state_cursor[0]
            chosen_modes[d_idx] = digit_mode_options[d_idx][m_idx]
            state_cursor = dp_back[pos][state_cursor]

    for i, ch in enumerate(target.digit_chars):
        cm = chosen_modes[i]
        if cm is not None:
            routed_digits.append(cm.routed_digit)
        else:
            routed_digits.append(
                RoutedDigit(
                    char=ch,
                    node_ids=[],
                    coords_m=np.empty((0, 2), dtype=np.float64),
                    length_m=0.0,
                )
            )

    # Route/retrieve single continuous street connectors between adjacent non-empty digits.
    connector_coords_m: list[np.ndarray] = []
    prev_end_node: int | None = None
    for rd in routed_digits:
        if not rd.node_ids:
            continue
        if prev_end_node is not None and all_node_ids.size > 0:
            conn_xy, _, _, _ = _eval_conn(prev_end_node, rd.node_ids[0])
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
