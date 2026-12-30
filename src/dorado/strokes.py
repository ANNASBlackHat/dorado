"""Single-line vector digit strokes and target-text layout/resampling.

Every digit is defined as a *single continuous polyline* ("single-line
stroke") in normalized space ``[0, ASPECT] x [0, 1]`` (x right, y up,
1.0 = one digit height).  Two variants exist:

- ``"blocky"`` (default): seven-segment / digital-display style.  Every
  segment is strictly horizontal or vertical, so the strokes align cleanly
  with orthogonal street grids.
- ``"rounded"``: handwritten style built from quadratic Bezier chains,
  available for ``'0'``, ``'2'`` and ``'7'``.  Other digits fall back to
  ``"blocky"`` when ``"rounded"`` is requested.
"""

from __future__ import annotations

import math

import numpy as np

from dorado.models import DigitStroke, TargetText

ASPECT = 0.65
"""Normalized digit-box aspect ratio (width / height)."""

SUPPORTED_CHARS = tuple("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")

_A = ASPECT


def _quad_points(p0, ctrl, p1, n: int = 24) -> np.ndarray:
    """Sample a quadratic Bezier (inclusive of both ends)."""
    p0 = np.asarray(p0, dtype=float)
    ctrl = np.asarray(ctrl, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    t = np.linspace(0.0, 1.0, n)
    w0 = (1.0 - t) ** 2
    w1 = 2.0 * (1.0 - t) * t
    w2 = t**2
    return w0[:, None] * p0 + w1[:, None] * ctrl + w2[:, None] * p1


def _quad_chain(start, segments, n_per: int = 24) -> np.ndarray:
    """Chain of quadratic Beziers: ``segments`` is a list of (control, end)."""
    parts = [np.asarray(start, dtype=float)]
    p0 = np.asarray(start, dtype=float)
    for ctrl, end in segments:
        sub = _quad_points(p0, ctrl, end, n_per)[1:]  # drop duplicated join
        parts.append(sub)
        p0 = np.asarray(end, dtype=float)
    return np.vstack(parts)


def _ellipse(cx: float, cy: float, rx: float, ry: float, n: int = 64) -> np.ndarray:
    """Full closed ellipse loop, sampled clockwise from the top."""
    t = np.linspace(math.pi / 2, math.pi / 2 + 2.0 * math.pi, n + 1)
    return np.column_stack([cx + rx * np.cos(t), cy + ry * np.sin(t)])


def _build_registry() -> dict[str, dict[str, np.ndarray]]:
    blocky: dict[str, list[tuple[float, float]]] = {
        "0": [(0.0, 0.0), (_A, 0.0), (_A, 1.0), (0.0, 1.0), (0.0, 0.0)],
        "1": [(0.4, 1.0), (_A, 1.0), (_A, 0.0)],
        "2": [(0.0, 1.0), (_A, 1.0), (_A, 0.5), (0.0, 0.5), (0.0, 0.0), (_A, 0.0)],
        "3": [(0.0, 1.0), (_A, 1.0), (_A, 0.5), (0.0, 0.5), (_A, 0.5), (_A, 0.0), (0.0, 0.0)],
        "4": [(0.0, 1.0), (0.0, 0.5), (_A, 0.5), (_A, 1.0), (_A, 0.0)],
        "5": [(_A, 1.0), (0.0, 1.0), (0.0, 0.5), (_A, 0.5), (_A, 0.0), (0.0, 0.0)],
        "6": [(_A, 1.0), (0.0, 1.0), (0.0, 0.5), (_A, 0.5), (_A, 0.0), (0.0, 0.0), (0.0, 0.5)],
        "7": [(0.0, 1.0), (_A, 1.0), (_A, 0.0)],
        "8": [(0.0, 0.0), (0.0, 0.5), (_A, 0.5), (_A, 1.0), (0.0, 1.0), (0.0, 0.5), (_A, 0.5), (_A, 0.0), (0.0, 0.0)],
        "9": [(0.0, 0.0), (_A, 0.0), (_A, 0.5), (0.0, 0.5), (0.0, 1.0), (_A, 1.0), (_A, 0.5)],
        "A": [(0.0, 0.0), (0.0, 1.0), (_A, 1.0), (_A, 0.5), (0.0, 0.5), (_A, 0.5), (_A, 0.0)],
        "B": [(0.0, 0.0), (0.0, 1.0), (_A * 0.85, 1.0), (_A * 0.85, 0.55), (0.0, 0.55), (_A, 0.5), (_A, 0.0), (0.0, 0.0)],
        "C": [(_A, 1.0), (0.0, 1.0), (0.0, 0.0), (_A, 0.0)],
        "D": [(0.0, 0.0), (0.0, 1.0), (_A * 0.8, 1.0), (_A, 0.75), (_A, 0.25), (_A * 0.8, 0.0), (0.0, 0.0)],
        "E": [(_A, 1.0), (0.0, 1.0), (0.0, 0.5), (_A * 0.8, 0.5), (0.0, 0.5), (0.0, 0.0), (_A, 0.0)],
        "F": [(_A, 1.0), (0.0, 1.0), (0.0, 0.5), (_A * 0.8, 0.5), (0.0, 0.5), (0.0, 0.0)],
        "G": [(_A, 1.0), (0.0, 1.0), (0.0, 0.0), (_A, 0.0), (_A, 0.5), (_A * 0.5, 0.5)],
        "H": [(0.0, 1.0), (0.0, 0.0), (0.0, 0.5), (_A, 0.5), (_A, 1.0), (_A, 0.0)],
        "I": [(0.0, 1.0), (_A, 1.0), (_A * 0.5, 1.0), (_A * 0.5, 0.0), (0.0, 0.0), (_A, 0.0)],
        "J": [(0.0, 1.0), (_A, 1.0), (_A, 0.0), (0.0, 0.0), (0.0, 0.35)],
        "K": [(0.0, 1.0), (0.0, 0.0), (0.0, 0.5), (_A, 1.0), (0.0, 0.5), (_A, 0.0)],
        "L": [(0.0, 1.0), (0.0, 0.0), (_A, 0.0)],
        "M": [(0.0, 0.0), (0.0, 1.0), (_A * 0.5, 0.45), (_A, 1.0), (_A, 0.0)],
        "N": [(0.0, 0.0), (0.0, 1.0), (_A, 0.0), (_A, 1.0)],
        "O": [(0.0, 0.0), (_A, 0.0), (_A, 1.0), (0.0, 1.0), (0.0, 0.0)],
        "P": [(0.0, 0.0), (0.0, 1.0), (_A, 1.0), (_A, 0.5), (0.0, 0.5)],
        "Q": [(0.0, 0.0), (_A, 0.0), (_A, 1.0), (0.0, 1.0), (0.0, 0.0), (_A, 0.0), (_A * 0.65, 0.35)],
        "R": [(0.0, 0.0), (0.0, 1.0), (_A, 1.0), (_A, 0.5), (0.0, 0.5), (_A, 0.0)],
        "S": [(_A, 1.0), (0.0, 1.0), (0.0, 0.5), (_A, 0.5), (_A, 0.0), (0.0, 0.0)],
        "T": [(0.0, 1.0), (_A, 1.0), (_A * 0.5, 1.0), (_A * 0.5, 0.0)],
        "U": [(0.0, 1.0), (0.0, 0.0), (_A, 0.0), (_A, 1.0)],
        "V": [(0.0, 1.0), (_A * 0.5, 0.0), (_A, 1.0)],
        "W": [(0.0, 1.0), (_A * 0.25, 0.0), (_A * 0.5, 0.55), (_A * 0.75, 0.0), (_A, 1.0)],
        "X": [(0.0, 1.0), (_A, 0.0), (_A * 0.5, 0.5), (0.0, 0.0), (_A, 1.0)],
        "Y": [(0.0, 1.0), (_A * 0.5, 0.5), (_A, 1.0), (_A * 0.5, 0.5), (_A * 0.5, 0.0)],
        "Z": [(0.0, 1.0), (_A, 1.0), (0.0, 0.0), (_A, 0.0)],
    }
    rounded: dict[str, np.ndarray] = {
        "0": _ellipse(_A / 2, 0.5, _A / 2, 0.5),
        "2": _quad_chain(
            (0.12, 0.78),
            [
                ((0.325, 1.04), (0.53, 0.78)),  # top arc
                ((0.66, 0.52), (0.36, 0.34)),  # sweep down-left
                ((0.12, 0.22), (0.10, 0.06)),  # curve to lower-left
                ((0.30, 0.00), (0.58, 0.00)),  # bottom bar
            ],
        ),
        "7": _quad_chain(
            (0.10, 0.78),
            [
                ((0.16, 0.98), (0.45, 0.98)),  # top bar, rounded start
                ((0.62, 0.94), (0.50, 0.55)),  # rounded top-right corner
                ((0.36, 0.25), (0.26, 0.00)),  # gently curved diagonal leg
            ],
        ),
    }
    reg: dict[str, dict[str, np.ndarray]] = {}
    for char, pts in blocky.items():
        reg[char] = {"blocky": np.asarray(pts, dtype=np.float64)}
    for char, pts in rounded.items():
        reg[char]["rounded"] = pts
    return reg


_STROKE_REGISTRY = _build_registry()


def available_digits() -> list[str]:
    """All digits with a stroke definition."""
    return sorted(_STROKE_REGISTRY)


def available_variants(char: str) -> list[str]:
    """Variants available for one character (always includes ``"blocky"``)."""
    char = str(char).upper()
    if char not in _STROKE_REGISTRY:
        raise ValueError(f"no stroke defined for {char!r}")
    return sorted(_STROKE_REGISTRY[char])


def get_stroke(char: str, variant: str = "blocky") -> DigitStroke:
    """Return the :class:`DigitStroke` for ``char`` in ``variant``.

    If the character has no stroke for the requested variant, falls back to
    the ``"blocky"`` stroke (the returned ``DigitStroke.variant`` always
    reports the variant actually used).
    """
    char = str(char).upper()
    if char not in _STROKE_REGISTRY:
        raise ValueError(
            f"no stroke defined for {char!r}; supported chars: {', '.join(available_digits())}"
        )
    variants = _STROKE_REGISTRY[char]
    if variant not in variants:
        variant = "blocky"
    return DigitStroke(char=char, points=variants[variant], variant=variant)


def _dedup_consecutive(points: np.ndarray) -> np.ndarray:
    """Drop consecutive duplicate points of a polyline (keeps first and last)."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= 1:
        return pts
    gaps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return pts[np.concatenate([np.array([True]), gaps > 1e-9])]


def _rdp_simplify(points: np.ndarray, tol: float) -> np.ndarray:
    """Ramer-Douglas-Peucker simplification (endpoints always kept)."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 3 or tol <= 0:
        return pts.copy()
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        a, b = pts[i], pts[j]
        seg = b - a
        seg_len = float(np.hypot(seg[0], seg[1]))
        sub = pts[i + 1 : j]
        if seg_len < 1e-12:
            dist = np.linalg.norm(sub - a, axis=1)
        else:
            rel = sub - a
            dist = np.abs(rel[:, 0] * seg[1] - rel[:, 1] * seg[0]) / seg_len
        k = int(np.argmax(dist)) + i + 1
        if float(dist.max()) > tol:
            keep[k] = True
            stack.append((i, k))
            stack.append((k, j))
    return pts[keep]


def _uniform_key_points(points: np.ndarray, n: int) -> np.ndarray:
    """Exactly ``n`` points (incl. endpoints) at uniform arc-length spacing."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2 or n < 2:
        return pts[:n].copy()
    total = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    if total <= 1e-9:
        return pts[:n].copy()
    resampled, _ = _resample_polyline(pts, total / (n - 1))
    return resampled[:n]


def _key_corners_rounded(points: np.ndarray) -> np.ndarray:
    """Reduce a dense rounded-variant stroke to ~4-9 key corner/endpoint vertices.

    Ramer-Douglas-Peucker simplification with a tolerance sweep until at most
    9 points survive; the result is padded to at least 4 (or cut to 9) with
    uniform arc-length key vertices when needed.  Endpoints are preserved.
    """
    pts = np.asarray(points, dtype=np.float64)
    chosen: np.ndarray | None = None
    diag = float(np.hypot(*(pts.max(axis=0) - pts.min(axis=0)))) if len(pts) else 0.0
    if len(pts) > 9 and diag > 1e-9:
        for frac in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5):
            cand = _rdp_simplify(pts, frac * diag)
            if len(cand) <= 9:
                chosen = cand
                break
    if chosen is None:
        chosen = pts
    if len(chosen) > 9:
        chosen = _uniform_key_points(chosen, 9)
    elif len(chosen) < 4:
        chosen = _uniform_key_points(chosen, 4)
    return chosen


def _resample_polyline(points: np.ndarray, step_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Resample a polyline (meters) at ``step_m`` arc-length intervals.

    Returns ``(pts, tangents)`` where ``pts`` has shape ``(M, 2)`` with
    uniform spacing ``step_m`` (the final sample is the polyline endpoint,
    possibly closer than ``step_m``) and ``tangents`` holds the unit
    direction of the segment each sample falls on (outgoing direction at
    vertices; straight-through direction at the endpoint).
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"expected (N, 2) points, got {pts.shape}")
    if len(pts) < 2:
        raise ValueError("polyline needs at least 2 points")
    if step_m <= 0:
        raise ValueError("step_m must be positive")

    # drop consecutive duplicate points
    seg = np.diff(pts, axis=0)
    keep = np.concatenate([np.array([True]), np.linalg.norm(seg, axis=1) > 0])
    pts = pts[keep]
    seg = np.diff(pts, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    total = float(cum[-1])
    if total <= 1e-9:
        return pts[:1].copy(), np.array([[1.0, 0.0]])

    if total <= step_m:
        s_vals = np.array([0.0, total])
    else:
        n_mult = int(total // step_m)  # largest k with k*step_m <= total
        s_vals = np.arange(n_mult + 1, dtype=float) * step_m
        if total - n_mult * step_m > 1e-9:
            s_vals = np.append(s_vals, total)

    idx = np.clip(np.searchsorted(cum, s_vals, side="right") - 1, 0, len(seg) - 1)
    t = np.clip((s_vals - cum[idx]) / seg_len[idx], 0.0, 1.0)
    out = pts[idx] + t[:, None] * seg[idx]
    tangents = seg[idx] / seg_len[idx][:, None]
    return out, tangents


def build_target_text(
    text: str,
    center_x: float,
    center_y: float,
    digit_height_m: float,
    angle_deg: float = 0.0,
    sample_step_m: float = 50.0,
    variant: str = "blocky",
    char_spacing: float = 0.35,
) -> TargetText:
    """Lay out ``text`` (digits only) centered on ``(center_x, center_y)``.

    Characters are placed left-to-right in boxes of
    ``ASPECT * digit_height_m`` width with ``char_spacing * digit_height_m``
    gaps, rotated by ``angle_deg`` around ``(center_x, center_y)``, and
    resampled at ``sample_step_m`` arc-length intervals.

    Returns a :class:`~dorado.models.TargetText` with per-digit sampled
    points, unit ``tangent_vectors``, the ``digit_indices`` mapping each
    sample to its character, and ``digit_corners``: for each character a
    ``(Ci, 2)`` array of key corner/end vertices in meters (the transformed
    stroke vertices for the blocky variant, or RDP-simplified key vertices
    with 4-9 points for the rounded variant), in the same rotated/placed
    frame as ``digit_strokes``.
    """
    text = str(text)
    if not text:
        raise ValueError("text must be non-empty")
    for ch in text:
        if ch.upper() not in _STROKE_REGISTRY:
            raise ValueError(
                f"unsupported character {ch!r}; supported chars: {', '.join(available_digits())}"
            )
    if digit_height_m <= 0:
        raise ValueError("digit_height_m must be positive")
    if sample_step_m <= 0:
        raise ValueError("sample_step_m must be positive")

    strokes = [get_stroke(ch, variant) for ch in text]
    char_w_m = ASPECT * float(digit_height_m)
    gap_m = float(char_spacing) * float(digit_height_m)
    n = len(text)
    total_w_m = n * char_w_m + (n - 1) * gap_m
    x0 = float(center_x) - total_w_m / 2.0
    y0 = float(center_y) - float(digit_height_m) / 2.0

    theta = math.radians(float(angle_deg))
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    center = np.array([float(center_x), float(center_y)])

    digit_arrays: list[np.ndarray] = []
    tangent_arrays: list[np.ndarray] = []
    index_arrays: list[np.ndarray] = []
    corner_arrays: list[np.ndarray] = []
    for i, stroke in enumerate(strokes):
        # points live in [0, ASPECT] x [0, 1], so the height scales both axes
        placed = stroke.points * float(digit_height_m)
        placed = placed + np.array([x0 + i * (char_w_m + gap_m), y0])
        pts, tans = _resample_polyline(placed, float(sample_step_m))
        # rotate around the layout center (an isometry: total length is preserved)
        pts = center + (rot @ (pts - center).T).T
        tans = (rot @ tans.T).T

        digit_arrays.append(pts)
        tangent_arrays.append(tans)
        index_arrays.append(np.full(len(pts), i, dtype=np.int64))

        # Key corners in the same transformed frame: blocky strokes keep
        # their (deduped) vertices, rounded strokes get 4-9 RDP key points.
        if stroke.variant == "rounded":
            corners_norm = _key_corners_rounded(stroke.points)
        else:
            corners_norm = _dedup_consecutive(stroke.points)
        c_placed = corners_norm * float(digit_height_m) + np.array([x0 + i * (char_w_m + gap_m), y0])
        corner_arrays.append(center + (rot @ (c_placed - center).T).T)

    all_points = np.concatenate(digit_arrays, axis=0)
    all_tangents = np.concatenate(tangent_arrays, axis=0)
    all_indices = np.concatenate(index_arrays)

    return TargetText(
        text=text,
        digit_strokes=digit_arrays,
        digit_chars=list(text),
        all_points=all_points,
        tangent_vectors=all_tangents,
        digit_indices=all_indices,
        digit_corners=corner_arrays,
    )
