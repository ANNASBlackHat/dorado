"""4-component shape scoring and ranking for routed Strava-art candidates."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from dorado.models import RouteCandidate, RoutedDigit, ScoreBreakdown, TargetText

_W_COVERAGE = 0.30
_W_EXCESS = 0.30
_W_DIRECTION = 0.20
_W_WORST_DIGIT = 0.20
_REJECTION_GATE_COV = 0.55
_REJECTION_GATE_LEN_RATIO = 2.5
_REJECTION_GATE_WORST_DIGIT = 0.45
_MIN_MATCH_THRESHOLD_M = 16.0
_MAX_MATCH_THRESHOLD_M = 48.0
_MATCH_THRESHOLD_HEIGHT_RATIO = 0.08


def _polyline_length(coords: np.ndarray) -> float:
    """Return total Euclidean arc length of a 2D polyline."""
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _resample_polyline(coords: np.ndarray, step_m: float = 20.0) -> np.ndarray:
    """Resample a 2D polyline at roughly uniform arc-length intervals."""
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)
    if pts.shape[0] == 1:
        return pts.copy()

    seg_vecs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    total_len = float(np.sum(seg_lens))
    if total_len <= 1e-9:
        return pts[:1].copy()

    cum_len = np.concatenate(([0.0], np.cumsum(seg_lens)))
    n_samples = max(2, int(np.ceil(total_len / step_m)) + 1)
    s_grid = np.linspace(0.0, total_len, n_samples)

    rx = np.interp(s_grid, cum_len, pts[:, 0])
    ry = np.interp(s_grid, cum_len, pts[:, 1])
    return np.column_stack((rx, ry))


def _compute_tangents(coords: np.ndarray) -> np.ndarray:
    """Compute unit tangent vectors (N, 2) along a 2D polyline."""
    pts = np.asarray(coords, dtype=np.float64)
    n = pts.shape[0]
    if n == 0:
        return np.empty((0, 2), dtype=np.float64)
    if n == 1:
        return np.zeros((1, 2), dtype=np.float64)

    tangents = np.zeros((n, 2), dtype=np.float64)
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    if n > 2:
        tangents[1:-1] = pts[2:] - pts[:-2]

    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-9
    tangents[valid] /= norms[valid]
    tangents[~valid] = 0.0
    return tangents


def _direction_alignment(
    route_pts: np.ndarray,
    route_tangents: np.ndarray,
    target_tree: cKDTree,
    target_tangents: np.ndarray,
) -> float:
    """Mean |dot(route_tangent, nearest_target_tangent)| over valid pairs."""
    if route_pts.shape[0] == 0 or target_tangents.shape[0] == 0:
        return 0.0

    _, nn_idx = target_tree.query(route_pts)
    matched_t = target_tangents[nn_idx]

    r_norms = np.linalg.norm(route_tangents, axis=1)
    t_norms = np.linalg.norm(matched_t, axis=1)
    valid = (r_norms > 1e-9) & (t_norms > 1e-9)
    if not np.any(valid):
        return 0.0

    dots = np.abs(np.sum(route_tangents[valid] * matched_t[valid], axis=1))
    return float(np.clip(np.mean(dots), 0.0, 1.0))


def _straightness_score(coords: np.ndarray) -> float:
    """Measure low-turn simplicity in [0, 1] (1.0 = straight, lower = jagged)."""
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 3:
        return 1.0

    vecs = np.diff(pts, axis=0)
    lens = np.linalg.norm(vecs, axis=1)
    valid = lens > 1e-9
    vecs = vecs[valid]
    lens = lens[valid]
    if vecs.shape[0] < 2:
        return 1.0

    unit = vecs / lens[:, None]
    dots = np.sum(unit[:-1] * unit[1:], axis=1)
    dots = np.clip(dots, -1.0, 1.0)
    turn_angles = np.arccos(dots)
    return float(np.clip(1.0 - np.mean(turn_angles) / np.pi, 0.0, 1.0))


def _infer_digit_height_m(target: TargetText, digit_height_m: float | None) -> float:
    """Return explicit digit height or infer it from the target bounding box."""
    if digit_height_m is not None:
        return float(digit_height_m)
    if target.all_points.ndim == 2 and target.all_points.shape[0] > 0:
        pts = np.asarray(target.all_points, dtype=np.float64)
        return float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
    return 0.0


def _baseline_bridge_points(
    digit_strokes: list[np.ndarray], step_m: float = 20.0
) -> list[np.ndarray]:
    """Return resampled straight baseline bridges between adjacent digit boxes."""
    bridges: list[np.ndarray] = []
    for i in range(len(digit_strokes) - 1):
        pts_a = np.asarray(digit_strokes[i], dtype=np.float64)
        pts_b = np.asarray(digit_strokes[i + 1], dtype=np.float64)
        if pts_a.ndim != 2 or pts_a.shape[0] == 0 or pts_b.ndim != 2 or pts_b.shape[0] == 0:
            continue
        br_a = np.array([float(np.max(pts_a[:, 0])), float(np.min(pts_a[:, 1]))], dtype=np.float64)
        bl_b = np.array([float(np.min(pts_b[:, 0])), float(np.min(pts_b[:, 1]))], dtype=np.float64)
        bridges.append(_resample_polyline(np.vstack((br_a, bl_b)), step_m=step_m))
    return bridges


def score_route(
    target: TargetText,
    routed_digits: list[RoutedDigit],
    match_threshold_m: float | None = None,
    connector_coords_m: list[np.ndarray] | None = None,
    digit_height_m: float | None = None,
) -> ScoreBreakdown:
    """Compute the 4-component shape score for a routed candidate.

    Components:
        - coverage (weight 0.30): fraction of target sample points within
          ``match_threshold_m`` of the routed path.
        - excess (weight 0.30): fraction of resampled routed path points
          (including connectors, when provided) within ``match_threshold_m``
          of the target strokes or clean baseline bridges between digits.
        - direction (weight 0.20): combination of tangent direction alignment
          and straightness/low-turn simplicity.
        - worst_digit (weight 0.20): minimum per-digit normalized score across
          all digits in ``target.digit_strokes``.

    Tolerance:
        When ``match_threshold_m`` is ``None``, it scales as 8% of digit height,
        clamped to ``[16.0, 48.0]`` meters.

    Hard rejection gate:
        If any digit has ``coverage < 0.55``, ``length_m > 2.5 * target_len``,
        or ``worst_digit < 0.45``, ``rejected`` is set to ``True`` and
        ``total_score`` is set to ``0.0``.
    """
    if match_threshold_m is None:
        h = _infer_digit_height_m(target, digit_height_m)
        match_threshold_m = max(
            _MIN_MATCH_THRESHOLD_M,
            min(_MAX_MATCH_THRESHOLD_M, _MATCH_THRESHOLD_HEIGHT_RATIO * h),
        )

    n_digits = len(target.digit_strokes)
    total_distance_m = float(sum(rd.length_m for rd in routed_digits))

    if n_digits == 0 or len(routed_digits) == 0:
        return ScoreBreakdown(
            coverage=0.0,
            excess=0.0,
            direction=0.0,
            worst_digit=0.0,
            total_score=0.0,
            per_digit_scores=[0.0] * n_digits,
            total_distance_m=total_distance_m,
            rejected=True,
        )

    per_digit_scores: list[float] = []
    all_resampled_pts: list[np.ndarray] = []
    all_resampled_tan: list[np.ndarray] = []
    straightness_scores: list[float] = []
    rejected = False

    norm_denom = _W_COVERAGE + _W_EXCESS + _W_DIRECTION

    for i, t_pts in enumerate(target.digit_strokes):
        t_pts = np.asarray(t_pts, dtype=np.float64)
        mask = target.digit_indices == i
        if np.sum(mask) == t_pts.shape[0] and t_pts.shape[0] > 0:
            t_tan = np.asarray(target.tangent_vectors[mask], dtype=np.float64)
        else:
            t_tan = _compute_tangents(t_pts)

        if i >= len(routed_digits) or routed_digits[i].coords_m.shape[0] == 0:
            per_digit_scores.append(0.0)
            rejected = True
            continue

        r_pts = _resample_polyline(routed_digits[i].coords_m, step_m=20.0)
        if r_pts.shape[0] == 0 or t_pts.shape[0] == 0:
            per_digit_scores.append(0.0)
            rejected = True
            continue

        r_tan = _compute_tangents(r_pts)
        all_resampled_pts.append(r_pts)
        all_resampled_tan.append(r_tan)

        r_tree = cKDTree(r_pts)
        t_tree = cKDTree(t_pts)

        d_t_to_r, _ = r_tree.query(t_pts)
        d_r_to_t, _ = t_tree.query(r_pts)

        cov_i = float(np.mean(d_t_to_r <= match_threshold_m))
        exc_i = float(np.mean(d_r_to_t <= match_threshold_m))
        dir_align_i = _direction_alignment(r_pts, r_tan, t_tree, t_tan)
        straight_i = _straightness_score(routed_digits[i].coords_m)
        straightness_scores.append(straight_i)
        dir_i = 0.75 * dir_align_i + 0.25 * straight_i

        target_len_i = _polyline_length(t_pts)
        if cov_i < _REJECTION_GATE_COV:
            rejected = True
        if target_len_i > 1e-6 and routed_digits[i].length_m > _REJECTION_GATE_LEN_RATIO * target_len_i:
            rejected = True

        digit_score = (_W_COVERAGE * cov_i + _W_EXCESS * exc_i + _W_DIRECTION * dir_i) / norm_denom
        per_digit_scores.append(float(np.clip(digit_score, 0.0, 1.0)))

    if not all_resampled_pts or target.all_points.shape[0] == 0:
        return ScoreBreakdown(
            coverage=0.0,
            excess=0.0,
            direction=0.0,
            worst_digit=0.0,
            total_score=0.0,
            per_digit_scores=per_digit_scores,
            total_distance_m=total_distance_m,
            rejected=True,
        )

    concat_r_pts = np.vstack(all_resampled_pts)
    concat_r_tan = np.vstack(all_resampled_tan)
    target_all = np.asarray(target.all_points, dtype=np.float64)
    target_tan = np.asarray(target.tangent_vectors, dtype=np.float64)

    r_tree_all = cKDTree(concat_r_pts)
    t_tree_all = cKDTree(target_all)

    d_t_to_r_all, _ = r_tree_all.query(target_all)
    coverage = float(np.mean(d_t_to_r_all <= match_threshold_m))

    # Score excess across digits + connectors against target strokes + baseline bridges.
    conn_resampled: list[np.ndarray] = []
    if connector_coords_m:
        for conn in connector_coords_m:
            c_pts = _resample_polyline(conn, step_m=20.0)
            if c_pts.shape[0] > 0:
                conn_resampled.append(c_pts)

    if conn_resampled:
        excess_route_pts = np.vstack([concat_r_pts] + conn_resampled)
        bridge_pts = _baseline_bridge_points(target.digit_strokes, step_m=20.0)
        if bridge_pts:
            excess_target_pts = np.vstack([target_all] + bridge_pts)
            excess_target_tree = cKDTree(excess_target_pts)
        else:
            excess_target_tree = t_tree_all
        d_r_to_t_all, _ = excess_target_tree.query(excess_route_pts)
    else:
        d_r_to_t_all, _ = t_tree_all.query(concat_r_pts)

    excess = float(np.mean(d_r_to_t_all <= match_threshold_m))
    dir_align = _direction_alignment(concat_r_pts, concat_r_tan, t_tree_all, target_tan)
    mean_straight = float(np.mean(straightness_scores)) if straightness_scores else 1.0
    direction = float(np.clip(0.75 * dir_align + 0.25 * mean_straight, 0.0, 1.0))
    worst_digit = float(min(per_digit_scores)) if per_digit_scores else 0.0

    if worst_digit < _REJECTION_GATE_WORST_DIGIT:
        rejected = True

    if rejected:
        total_score = 0.0
    else:
        total_score = float(
            np.clip(
                _W_COVERAGE * coverage
                + _W_EXCESS * excess
                + _W_DIRECTION * direction
                + _W_WORST_DIGIT * worst_digit,
                0.0,
                1.0,
            )
        )

    return ScoreBreakdown(
        coverage=coverage,
        excess=excess,
        direction=direction,
        worst_digit=worst_digit,
        total_score=total_score,
        per_digit_scores=per_digit_scores,
        total_distance_m=total_distance_m,
        rejected=rejected,
    )


def _distance_tie_key(
    candidate: RouteCandidate,
    min_dist_m: float,
    max_dist_m: float,
    home_xy: tuple[float, float] | None = None,
) -> tuple[int, float, float, float]:
    """Lower tuple is better: prefer distances inside [min_dist_m, max_dist_m].

    When ``home_xy`` is provided, Euclidean proximity of the placement center
    to ``home_xy`` breaks ties ahead of the route-distance midpoint penalty.
    """
    d = candidate.score.total_distance_m
    if min_dist_m <= d <= max_dist_m:
        midpoint = 0.5 * (min_dist_m + max_dist_m)
        dist_rank = 0
        dist_penalty = abs(d - midpoint)
    else:
        dist_rank = 1
        dist_penalty = min(abs(d - min_dist_m), abs(d - max_dist_m))

    if home_xy is not None:
        hx, hy = home_xy
        home_dist = float(
            np.hypot(candidate.placement.center_x - hx, candidate.placement.center_y - hy)
        )
        return (dist_rank, home_dist, dist_penalty, -candidate.score.total_score)

    return (dist_rank, 0.0, dist_penalty, -candidate.score.total_score)


def _rank_group(
    candidates: list[RouteCandidate],
    min_dist_m: float,
    max_dist_m: float,
    home_xy: tuple[float, float] | None = None,
) -> list[RouteCandidate]:
    """Sort a homogeneous group by shape score with distance and home tie-breaking."""
    if len(candidates) <= 1:
        return list(candidates)

    by_score = sorted(candidates, key=lambda c: c.score.total_score, reverse=True)
    ranked: list[RouteCandidate] = []
    group: list[RouteCandidate] = [by_score[0]]
    group_leader_score = by_score[0].score.total_score

    for cand in by_score[1:]:
        if group_leader_score - cand.score.total_score <= 0.02:
            group.append(cand)
        else:
            group.sort(key=lambda c: _distance_tie_key(c, min_dist_m, max_dist_m, home_xy))
            ranked.extend(group)
            group = [cand]
            group_leader_score = cand.score.total_score

    if group:
        group.sort(key=lambda c: _distance_tie_key(c, min_dist_m, max_dist_m, home_xy))
        ranked.extend(group)

    return ranked


def rank_candidates(
    candidates: list[RouteCandidate],
    min_dist_m: float = 3500.0,
    max_dist_m: float = 15000.0,
    home_xy: tuple[float, float] | None = None,
) -> list[RouteCandidate]:
    """Rank non-rejected candidates ahead of rejected ones, then by score.

    Within each group, candidates whose ``total_score`` falls within ``0.02``
    of a sub-group's leader are ordered by whether their total distance lies
    in ``[min_dist_m, max_dist_m]``. When ``home_xy`` is provided, candidates
    whose placement center ``(center_x, center_y)`` is closer to ``home_xy``
    are preferred before the route-distance midpoint tie-breaker.
    """
    if len(candidates) <= 1:
        return list(candidates)

    valid = [c for c in candidates if not c.score.rejected]
    rejected = [c for c in candidates if c.score.rejected]
    return _rank_group(valid, min_dist_m, max_dist_m, home_xy) + _rank_group(
        rejected, min_dist_m, max_dist_m, home_xy
    )
