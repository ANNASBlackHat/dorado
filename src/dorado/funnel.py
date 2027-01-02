"""Funnel stages 1-3: street distance field, orientation field, and candidate placement search.

Coordinates are metric coordinates ``(x, y)`` in meters. Pixels are indexed
``(row, col)`` with ``row`` increasing with ``y`` and ``col`` increasing with
``x``. Pixel ``(row, col)`` has its center at
``(origin_x + col * pixel_size_m, origin_y + row * pixel_size_m)``.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import math
from typing import Callable, Sequence

import numpy as np
from scipy import ndimage

from dorado.models import PlacementCandidate, TargetText


@dataclass
class StreetField:
    """Rasterized street network with distance and nearest-street orientation fields."""

    dist_transform: np.ndarray  # (H, W) float, distance in meters to nearest street
    dir_cos: np.ndarray  # (H, W) float, cos of nearest street tangent direction
    dir_sin: np.ndarray  # (H, W) float, sin of nearest street tangent direction
    origin_x: float
    origin_y: float
    pixel_size_m: float

    @property
    def height(self) -> int:
        return int(self.dist_transform.shape[0])

    @property
    def width(self) -> int:
        return int(self.dist_transform.shape[1])

    @property
    def x_min(self) -> float:
        return float(self.origin_x)

    @property
    def y_min(self) -> float:
        return float(self.origin_y)

    @property
    def x_max(self) -> float:
        return float(self.origin_x + (self.width - 1) * self.pixel_size_m)

    @property
    def y_max(self) -> float:
        return float(self.origin_y + (self.height - 1) * self.pixel_size_m)

    def xy_to_rc(
        self, x: np.ndarray | float, y: np.ndarray | float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map metric coordinates to nearest pixel ``(row, col)`` indices (clipped)."""
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        col = np.rint((x_arr - self.origin_x) / self.pixel_size_m).astype(np.intp)
        row = np.rint((y_arr - self.origin_y) / self.pixel_size_m).astype(np.intp)
        col = np.clip(col, 0, self.width - 1)
        row = np.clip(row, 0, self.height - 1)
        return row, col

    def sample_distance(self, x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
        """Nearest-pixel distance transform values at metric coordinates."""
        row, col = self.xy_to_rc(x, y)
        return self.dist_transform[row, col]

    def sample_direction(
        self, x: np.ndarray | float, y: np.ndarray | float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Nearest-pixel street tangent direction ``(cos, sin)`` at metric coordinates."""
        row, col = self.xy_to_rc(x, y)
        return self.dir_cos[row, col], self.dir_sin[row, col]


def _normalize_rows(vecs: np.ndarray) -> np.ndarray:
    """Normalize an ``(M, 2)`` array of vectors, leaving zero rows at zero."""
    norms = np.hypot(vecs[:, 0], vecs[:, 1])
    out = np.zeros_like(vecs, dtype=np.float64)
    nonzero = norms > 1e-12
    out[nonzero] = vecs[nonzero] / norms[nonzero, None]
    return out


def build_street_field(
    edges_m: np.ndarray,
    pixel_size_m: float = 10.0,
    padding_m: float = 200.0,
    edge_weights: np.ndarray | None = None,
) -> StreetField:
    """Rasterize street segments and build distance + orientation fields.

    Parameters
    ----------
    edges_m:
        Array of shape ``(E, 2, 2)`` with ``[start_xy, end_xy]`` segments in
        metric coordinates.
    pixel_size_m:
        Raster resolution in meters.
    padding_m:
        Empty margin added around the street bounds on every side.
    edge_weights:
        Optional array of shape ``(E,)`` giving street-class weights. ``1.0``
        marks main/residential streets and values ``> 1.0`` mark alleys or
        footways. Weights act as effective distance penalties: distances to a
        street of weight ``w`` are multiplied by ``w`` and streets with
        ``w > 1`` carry an additional ``(w - 1) * pixel_size_m`` offset so
        main streets are always preferred over alleys, including on-street.
        When omitted, every segment has weight ``1.0`` and the distance field
        is the plain Euclidean distance transform.
    """
    edges = np.asarray(edges_m, dtype=np.float64)
    if edges.ndim != 3 or edges.shape[1:] != (2, 2):
        raise ValueError("edges_m must have shape (E, 2, 2)")
    if edges.shape[0] == 0:
        raise ValueError("edges_m must contain at least one segment")
    if pixel_size_m <= 0:
        raise ValueError("pixel_size_m must be positive")
    if padding_m < 0:
        raise ValueError("padding_m must be non-negative")
    if not np.all(np.isfinite(edges)):
        raise ValueError("edges_m must contain finite coordinates")

    weight_arr: np.ndarray | None = None
    if edge_weights is not None:
        weight_arr = np.asarray(edge_weights, dtype=np.float64)
        if weight_arr.shape != (edges.shape[0],):
            raise ValueError("edge_weights must have shape (E,)")
        if not np.all(np.isfinite(weight_arr)):
            raise ValueError("edge_weights must contain finite values")
        if np.any(weight_arr <= 0):
            raise ValueError("edge_weights must be positive")

    p0 = edges[:, 0, :]
    p1 = edges[:, 1, :]

    min_x = float(min(p0[:, 0].min(), p1[:, 0].min()))
    max_x = float(max(p0[:, 0].max(), p1[:, 0].max()))
    min_y = float(min(p0[:, 1].min(), p1[:, 1].min()))
    max_y = float(max(p0[:, 1].max(), p1[:, 1].max()))

    origin_x = min_x - padding_m
    origin_y = min_y - padding_m
    extent_x = (max_x + padding_m) - origin_x
    extent_y = (max_y + padding_m) - origin_y

    width = int(math.ceil(extent_x / pixel_size_m)) + 1
    height = int(math.ceil(extent_y / pixel_size_m)) + 1
    width = max(width, 2)
    height = max(height, 2)

    # Dense sampling along every segment, at half-pixel spacing so no pixel
    # traversed by a segment is missed.
    sample_step = max(0.5 * pixel_size_m, 1e-6)

    flat_indices: list[np.ndarray] = []
    dxs: list[np.ndarray] = []
    dys: list[np.ndarray] = []
    weis: list[np.ndarray] = []

    for i in range(edges.shape[0]):
        x0, y0 = p0[i]
        x1, y1 = p1[i]
        dx = x1 - x0
        dy = y1 - y0
        length = math.hypot(dx, dy)
        n = max(2, int(math.ceil(length / sample_step)) + 1)
        t = np.linspace(0.0, 1.0, n)
        xs = x0 + t * dx
        ys = y0 + t * dy
        cols = np.rint((xs - origin_x) / pixel_size_m).astype(np.intp)
        rows = np.rint((ys - origin_y) / pixel_size_m).astype(np.intp)
        np.clip(cols, 0, width - 1, out=cols)
        np.clip(rows, 0, height - 1, out=rows)
        flat_indices.append(rows * width + cols)
        if length > 1e-12:
            ux = dx / length
            uy = dy / length
        else:
            ux = 1.0
            uy = 0.0
        dxs.append(np.full(n, ux, dtype=np.float64))
        dys.append(np.full(n, uy, dtype=np.float64))
        if weight_arr is not None:
            weis.append(np.full(n, weight_arr[i], dtype=np.float64))

    all_flat = np.concatenate(flat_indices)
    all_cos = np.concatenate(dxs)
    all_sin = np.concatenate(dys)

    n_pix = height * width
    cos_grid = np.zeros(n_pix, dtype=np.float64)
    sin_grid = np.zeros(n_pix, dtype=np.float64)

    if weight_arr is None:
        # First segment touching a pixel defines that pixel's orientation.
        unique_flat, first_idx = np.unique(all_flat, return_index=True)
        street_mask = np.zeros(n_pix, dtype=bool)
        street_mask[unique_flat] = True
        cos_grid[unique_flat] = all_cos[first_idx]
        sin_grid[unique_flat] = all_sin[first_idx]

        street_mask = street_mask.reshape(height, width)
        cos_grid = cos_grid.reshape(height, width)
        sin_grid = sin_grid.reshape(height, width)

        # Distance in pixels to nearest street pixel, plus its indices.
        dist_px, indices = ndimage.distance_transform_edt(
            ~street_mask, return_indices=True
        )
        nearest_rows = indices[0]
        nearest_cols = indices[1]
        dist_transform = (dist_px * pixel_size_m).astype(np.float32)
    else:
        all_weights = np.concatenate(weis)
        # Group samples by pixel, keeping the lowest weight (then earliest
        # segment) as the pixel's representative street class and orientation.
        sorter = np.lexsort(
            (np.arange(all_flat.size, dtype=np.intp), all_weights, all_flat)
        )
        sorted_flat = all_flat[sorter]
        sorted_weights = all_weights[sorter]
        unique_flat, first_pos = np.unique(sorted_flat, return_index=True)
        chosen_idx = sorter[first_pos]
        pixel_weights = sorted_weights[first_pos]

        cos_grid[unique_flat] = all_cos[chosen_idx]
        sin_grid[unique_flat] = all_sin[chosen_idx]
        cos_grid = cos_grid.reshape(height, width)
        sin_grid = sin_grid.reshape(height, width)
        weight_grid = np.full(n_pix, np.inf, dtype=np.float64)
        weight_grid[unique_flat] = pixel_weights
        weight_grid = weight_grid.reshape(height, width)

        # Weighted (effective) distance transform: evaluate a Euclidean
        # distance transform per distinct street weight, then take the
        # best-penalised street class for every pixel.
        best_eff = np.full((height, width), np.inf, dtype=np.float64)
        nearest_rows = np.zeros((height, width), dtype=np.intp)
        nearest_cols = np.zeros((height, width), dtype=np.intp)
        for w in np.unique(pixel_weights):
            wf = float(w)
            group_mask = weight_grid == w
            dist_px, indices = ndimage.distance_transform_edt(
                ~group_mask, return_indices=True
            )
            eff = (wf * dist_px + (wf - 1.0)) * pixel_size_m
            better = eff < best_eff
            if not np.any(better):
                continue
            best_eff[better] = eff[better]
            nearest_rows[better] = indices[0][better]
            nearest_cols[better] = indices[1][better]
        dist_transform = best_eff.astype(np.float32)

    dir_cos = cos_grid[nearest_rows, nearest_cols].astype(np.float32)
    dir_sin = sin_grid[nearest_rows, nearest_cols].astype(np.float32)

    return StreetField(
        dist_transform=dist_transform,
        dir_cos=dir_cos,
        dir_sin=dir_sin,
        origin_x=float(origin_x),
        origin_y=float(origin_y),
        pixel_size_m=float(pixel_size_m),
    )


def _distance_scale(field: StreetField) -> float:
    """Length scale (meters) for the exponential distance decay score."""
    return max(25.0, 2.0 * float(field.pixel_size_m))


def score_placement_rough(
    field: StreetField,
    target: TargetText,
    dir_weight: float = 0.25,
) -> tuple[float, float, float]:
    """Score a target already placed in metric coordinates against ``field``.

    Returns ``(rough_score, distance_score, direction_score)`` where both
    component scores and the combined score are in ``[0, 1]`` and higher is
    better.
    """
    points = np.asarray(target.all_points, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] == 0:
        return 0.0, 0.0, 0.0
    tangents = np.asarray(target.tangent_vectors, dtype=np.float64)
    if tangents.shape != points.shape:
        raise ValueError("target.tangent_vectors must match target.all_points shape")
    tangents = _normalize_rows(tangents)

    rows, cols = field.xy_to_rc(points[:, 0], points[:, 1])
    distances = field.dist_transform[rows, cols].astype(np.float64)
    mean_distance = float(distances.mean())
    distance_score = float(math.exp(-mean_distance / _distance_scale(field)))

    street_cos = field.dir_cos[rows, cols].astype(np.float64)
    street_sin = field.dir_sin[rows, cols].astype(np.float64)
    dots = tangents[:, 0] * street_cos + tangents[:, 1] * street_sin
    direction_score = float(np.clip(np.abs(dots).mean(), 0.0, 1.0))

    w = float(dir_weight)
    rough_score = (1.0 - w) * distance_score + w * direction_score
    return float(rough_score), distance_score, direction_score


def _build_target_for_size(
    build_target_fn: Callable[..., TargetText], text: str, size_m: float
) -> TargetText:
    """Call ``build_target_fn`` with the supported ``(text, size)`` signatures."""
    try:
        sig = inspect.signature(build_target_fn)
        params = list(sig.parameters.values())
    except (TypeError, ValueError):
        params = []

    param_names = {p.name for p in params}
    if {"center_x", "center_y", "digit_height_m"}.issubset(param_names):
        return build_target_fn(text, center_x=0.0, center_y=0.0, digit_height_m=size_m)

    if len(params) >= 2:
        second = params[1]
        if second.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            return build_target_fn(text, size_m)
        if second.kind == inspect.Parameter.KEYWORD_ONLY:
            return build_target_fn(text, **{second.name: size_m})

    # Fallback for functions with *args or uninspectable signatures.
    for attempt in (
        lambda: build_target_fn(text, size_m),
        lambda: build_target_fn(text, digit_height_m=size_m),
        lambda: build_target_fn(text, size_m=size_m),
        lambda: build_target_fn(text, size=size_m),
        lambda: build_target_fn(text, height_m=size_m),
        lambda: build_target_fn(text),
    ):
        try:
            return attempt()
        except TypeError:
            continue
    raise TypeError("Could not invoke build_target_fn with (text, size)")


def _score_grid_batch(
    field: StreetField,
    rel_points: np.ndarray,
    rel_tangents: np.ndarray,
    center_x: np.ndarray,
    center_y: np.ndarray,
    dir_weight: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized scoring of many placements sharing shape and rotation."""
    n = center_x.size
    m = rel_points.shape[0]
    rough = np.empty(n, dtype=np.float64)
    dist_scores = np.empty(n, dtype=np.float64)
    dir_scores = np.empty(n, dtype=np.float64)
    if n == 0:
        return rough, dist_scores, dir_scores
    if m == 0:
        rough.fill(0.0)
        dist_scores.fill(0.0)
        dir_scores.fill(0.0)
        return rough, dist_scores, dir_scores

    origin_x = float(field.origin_x)
    origin_y = float(field.origin_y)
    ps = float(field.pixel_size_m)
    width = field.width
    height = field.height
    dist_transform = field.dist_transform
    dir_cos_field = field.dir_cos
    dir_sin_field = field.dir_sin
    scale = _distance_scale(field)
    w = float(dir_weight)

    # Bound temporary memory to roughly 2M coordinate pairs per chunk.
    chunk_size = max(1, 2_000_000 // max(m, 1))

    px = rel_points[None, :, 0]
    py = rel_points[None, :, 1]
    tx = rel_tangents[None, :, 0]
    ty = rel_tangents[None, :, 1]

    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        cx = center_x[start:stop, None]
        cy = center_y[start:stop, None]

        cols = np.rint((cx + px - origin_x) / ps).astype(np.intp)
        rows = np.rint((cy + py - origin_y) / ps).astype(np.intp)
        np.clip(cols, 0, width - 1, out=cols)
        np.clip(rows, 0, height - 1, out=rows)

        d = dist_transform[rows, cols].astype(np.float64)
        mean_d = d.mean(axis=1)
        ds = np.exp(-mean_d / scale)
        dist_scores[start:stop] = ds

        street_cos = dir_cos_field[rows, cols].astype(np.float64)
        street_sin = dir_sin_field[rows, cols].astype(np.float64)
        dots = tx * street_cos + ty * street_sin
        dirs = np.clip(np.abs(dots).mean(axis=1), 0.0, 1.0)
        dir_scores[start:stop] = dirs

        rough[start:stop] = (1.0 - w) * ds + w * dirs

    return rough, dist_scores, dir_scores


def _grid_coords(
    low: float, high: float, anchor: float, step: float
) -> np.ndarray:
    """Regular coordinates ``anchor + k * step`` inside ``[low, high]``."""
    if low > high + 1e-9:
        return np.empty(0, dtype=np.float64)
    k_start = int(math.ceil((low - anchor) / step - 1e-9))
    k_end = int(math.floor((high - anchor) / step + 1e-9))
    if k_end < k_start:
        return np.empty(0, dtype=np.float64)
    coords = anchor + np.arange(k_start, k_end + 1, dtype=np.float64) * step
    return coords


def search_candidates(
    field: StreetField,
    text: str,
    build_target_fn: Callable[..., TargetText],
    sizes_m: Sequence[float] = (400.0, 500.0, 600.0),
    angles_deg: Sequence[float] = (
        -12.0,
        -9.0,
        -6.0,
        -3.0,
        0.0,
        3.0,
        6.0,
        9.0,
        12.0,
    ),
    step_m: float = 100.0,
    top_k: int = 50,
    nms_radius_m: float = 250.0,
    center_xy: tuple[float, float] | None = None,
    min_radius_m: float = 0.0,
    max_radius_m: float | None = None,
) -> list[PlacementCandidate]:
    """Sweep placements over ``field`` and return top NMS-filtered candidates.

    ``build_target_fn`` is called as ``build_target_fn(text, size_m)`` (or a
    keyword variant) to obtain a target centered in local metric coordinates.
    Each candidate is scored by the fast nearest-pixel rough score, then
    greedy non-maximum suppression is applied on candidate center coordinates
    using ``nms_radius_m`` independently within each requested size. Up to
    ``ceil(top_k / len(sizes_m))`` candidates are kept per size and merged
    round-robin so smaller sizes cannot crowd out larger ones. Results are
    sorted by descending ``rough_score``.
    """
    if step_m <= 0:
        raise ValueError("step_m must be positive")
    if top_k <= 0:
        return []
    if nms_radius_m < 0:
        raise ValueError("nms_radius_m must be non-negative")

    sizes = [float(s) for s in sizes_m]
    angles = [float(a) for a in angles_deg]
    if not sizes or not angles:
        return []

    x_min, x_max = field.x_min, field.x_max
    y_min, y_max = field.y_min, field.y_max
    dir_weight = 0.25

    all_cx: list[np.ndarray] = []
    all_cy: list[np.ndarray] = []
    all_sizes: list[np.ndarray] = []
    all_angles: list[np.ndarray] = []
    all_rough: list[np.ndarray] = []
    all_dist: list[np.ndarray] = []
    all_dir: list[np.ndarray] = []

    for size in sizes:
        target = _build_target_for_size(build_target_fn, text, size)
        points = np.asarray(target.all_points, dtype=np.float64)
        if points.ndim != 2 or points.shape[0] == 0:
            continue
        tangents = np.asarray(target.tangent_vectors, dtype=np.float64)
        if tangents.shape != points.shape:
            raise ValueError(
                "target.tangent_vectors must match target.all_points shape"
            )
        tangents = _normalize_rows(tangents)

        # Local origin of the target is its bounding-box center.
        center0 = 0.5 * (points.min(axis=0) + points.max(axis=0))
        rel = points - center0

        for angle in angles:
            theta = math.radians(angle)
            ca = math.cos(theta)
            sa = math.sin(theta)
            rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)

            rel_rot = rel @ rot.T
            tan_rot = tangents @ rot.T

            px_min = float(rel_rot[:, 0].min())
            px_max = float(rel_rot[:, 0].max())
            py_min = float(rel_rot[:, 1].min())
            py_max = float(rel_rot[:, 1].max())

            cx_lo = x_min - px_min
            cx_hi = x_max - px_max
            cy_lo = y_min - py_min
            cy_hi = y_max - py_max
            if cx_lo > cx_hi + 1e-9 or cy_lo > cy_hi + 1e-9:
                continue

            xs = _grid_coords(cx_lo, cx_hi, field.origin_x, step_m)
            ys = _grid_coords(cy_lo, cy_hi, field.origin_y, step_m)
            if xs.size == 0 or ys.size == 0:
                continue

            # Flatten the center grid (x changes fastest).
            grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")
            cx_flat = grid_x.ravel()
            cy_flat = grid_y.ravel()

            if center_xy is not None:
                ring_mask = (
                    np.hypot(cx_flat - center_xy[0], cy_flat - center_xy[1])
                    >= min_radius_m - 1e-9
                )
                if max_radius_m is not None:
                    ring_mask &= np.hypot(
                        cx_flat - center_xy[0], cy_flat - center_xy[1]
                    ) <= max_radius_m + 1e-9
                if not np.any(ring_mask):
                    continue
                cx_flat = cx_flat[ring_mask]
                cy_flat = cy_flat[ring_mask]

            rough, dist_s, dir_s = _score_grid_batch(
                field, rel_rot, tan_rot, cx_flat, cy_flat, dir_weight
            )

            all_cx.append(cx_flat)
            all_cy.append(cy_flat)
            all_sizes.append(np.full(cx_flat.size, size, dtype=np.float64))
            all_angles.append(np.full(cx_flat.size, angle, dtype=np.float64))
            all_rough.append(rough)
            all_dist.append(dist_s)
            all_dir.append(dir_s)

    if not all_rough:
        return []

    cx_all = np.concatenate(all_cx)
    cy_all = np.concatenate(all_cy)
    size_all = np.concatenate(all_sizes)
    angle_all = np.concatenate(all_angles)
    rough_all = np.concatenate(all_rough)
    dist_all = np.concatenate(all_dist)
    dir_all = np.concatenate(all_dir)

    # Stable descending sort by rough score.
    order = np.argsort(-rough_all, kind="stable")

    per_size_k = max(1, int(math.ceil(top_k / len(sizes))))
    radius_sq = float(nms_radius_m) ** 2

    def _nms_for_size(indices: np.ndarray) -> list[int]:
        chosen: list[int] = []
        acc_x: list[float] = []
        acc_y: list[float] = []
        for idx in indices:
            if len(chosen) >= per_size_k:
                break
            x = float(cx_all[idx])
            y = float(cy_all[idx])
            if acc_x:
                dx = np.asarray(acc_x) - x
                dy = np.asarray(acc_y) - y
                if np.any(dx * dx + dy * dy < radius_sq - 1e-9):
                    continue
            chosen.append(int(idx))
            acc_x.append(x)
            acc_y.append(y)
        return chosen

    per_size_lists: list[list[int]] = []
    seen_sizes: list[float] = []
    for size in sizes:
        if size in seen_sizes:
            continue
        seen_sizes.append(size)
        size_indices = order[size_all[order] == size]
        per_size_lists.append(_nms_for_size(size_indices))

    # Merge round-robin across sizes so each requested size is fairly
    # represented before trimming to top_k.
    selected: list[int] = []
    for rank in range(per_size_k):
        for size_list in per_size_lists:
            if rank < len(size_list):
                selected.append(size_list[rank])
                if len(selected) >= top_k:
                    break
        if len(selected) >= top_k:
            break

    selected.sort(key=lambda i: -float(rough_all[i]))

    return [
        PlacementCandidate(
            center_x=float(cx_all[i]),
            center_y=float(cy_all[i]),
            digit_height_m=float(size_all[i]),
            angle_deg=float(angle_all[i]),
            rough_score=float(rough_all[i]),
            distance_score=float(dist_all[i]),
            direction_score=float(dir_all[i]),
        )
        for i in selected
    ]
