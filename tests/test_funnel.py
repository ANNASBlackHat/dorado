"""Tests for funnel stages 1-3: street field, orientation field, candidate search."""

from __future__ import annotations

import math

import numpy as np
import pytest

from dorado.funnel import (
    StreetField,
    build_street_field,
    score_placement_rough,
    search_candidates,
)
from dorado.models import PlacementCandidate, TargetText


def _make_grid_edges(spacing_m: float = 100.0, n_lines: int = 11) -> np.ndarray:
    """Synthetic axis-aligned street grid from 0 to (n_lines - 1) * spacing."""
    edges = []
    extent = (n_lines - 1) * spacing_m
    for k in range(n_lines):
        coord = k * spacing_m
        # Horizontal line.
        edges.append([[0.0, coord], [extent, coord]])
        # Vertical line.
        edges.append([[coord, 0.0], [coord, extent]])
    return np.asarray(edges, dtype=np.float64)


def _make_target_text(text: str, points: np.ndarray, tangents: np.ndarray) -> TargetText:
    points = np.asarray(points, dtype=np.float64)
    tangents = np.asarray(tangents, dtype=np.float64)
    return TargetText(
        text=text,
        digit_strokes=[points],
        digit_chars=["H"],
        all_points=points,
        tangent_vectors=tangents,
        digit_indices=np.zeros(points.shape[0], dtype=int),
    )


def _build_h_target(text: str, digit_height_m: float) -> TargetText:
    """Build a simple 'H'-like target of three axis-aligned strokes.

    Vertical bars are at x = +/- height/4 and span y = +/- height/2; the crossbar
    lies at y = 0. For height 400 m on a 100 m grid, centering this target on a
    grid intersection puts every stroke exactly on a street line.
    """
    h = float(digit_height_m)
    half_x = h / 4.0
    half_y = h / 2.0
    step = 10.0

    n_vert = int(round((2 * half_y) / step)) + 1
    ys = np.linspace(-half_y, half_y, n_vert)
    left = np.column_stack([np.full(n_vert, -half_x), ys])
    right = np.column_stack([np.full(n_vert, half_x), ys])
    left_t = np.tile(np.array([0.0, 1.0]), (n_vert, 1))
    right_t = np.tile(np.array([0.0, 0.5]), (n_vert, 1))  # non-unit on purpose

    n_horiz = int(round((2 * half_x) / step)) + 1
    xs = np.linspace(-half_x, half_x, n_horiz)
    cross = np.column_stack([xs, np.zeros(n_horiz)])
    cross_t = np.tile(np.array([1.0, 0.0]), (n_horiz, 1))

    points = np.vstack([left, right, cross])
    tangents = np.vstack([left_t, right_t, cross_t])
    return _make_target_text(text, points, tangents)


def test_build_street_field_distance_and_orientation():
    edges = _make_grid_edges(spacing_m=100.0, n_lines=11)
    field = build_street_field(edges, pixel_size_m=15.0, padding_m=200.0)

    assert isinstance(field, StreetField)
    assert field.dist_transform.ndim == 2
    assert field.dir_cos.shape == field.dist_transform.shape
    assert field.dir_sin.shape == field.dist_transform.shape
    assert np.isfinite(field.dist_transform).all()
    assert field.dist_transform.min() == pytest.approx(0.0)
    assert field.pixel_size_m == pytest.approx(15.0)

    # Street pixels have zero distance and tangent aligned with their street.
    for k in range(11):
        coord = k * 100.0
        for j in range(10):
            mid = j * 100.0 + 50.0

            # Point on horizontal street.
            rc = field.xy_to_rc(mid, coord)
            assert field.dist_transform[rc] == pytest.approx(0.0)
            assert abs(float(field.dir_sin[rc])) < 0.05
            assert abs(float(field.dir_cos[rc])) > 0.95

            # Point on vertical street.
            rc = field.xy_to_rc(coord, mid)
            assert field.dist_transform[rc] == pytest.approx(0.0)
            assert abs(float(field.dir_cos[rc])) < 0.05
            assert abs(float(field.dir_sin[rc])) > 0.95

    # Block centers are about half a block (50 m) from the nearest street.
    for i in range(10):
        for j in range(10):
            cx = i * 100.0 + 50.0
            cy = j * 100.0 + 50.0
            d = float(field.sample_distance(cx, cy))
            assert 35.0 <= d <= 65.0, f"block center {(cx, cy)} distance {d}"

    # Unit direction field everywhere (every non-street pixel borrows the
    # nearest street pixel's orientation).
    norms = np.hypot(field.dir_cos, field.dir_sin)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_build_street_field_rejects_bad_input():
    with pytest.raises(ValueError):
        build_street_field(np.zeros((0, 2, 2)), pixel_size_m=15.0)
    with pytest.raises(ValueError):
        build_street_field(np.zeros((3, 2, 3)), pixel_size_m=15.0)


def test_score_placement_rough_aligned_target():
    edges = _make_grid_edges(spacing_m=100.0, n_lines=11)
    field = build_street_field(edges, pixel_size_m=15.0, padding_m=200.0)
    target = _build_h_target("H", 400.0)
    shifted = _make_target_text(
        "H",
        target.all_points + np.array([500.0, 500.0]),
        target.tangent_vectors,
    )

    rough, dist_score, dir_score = score_placement_rough(field, shifted)
    assert 0.0 <= dist_score <= 1.0
    assert 0.0 <= dir_score <= 1.0
    assert rough == pytest.approx(0.75 * dist_score + 0.25 * dir_score)
    assert rough > 0.8


def test_search_candidates_finds_scoring_placements_and_applies_nms():
    edges = _make_grid_edges(spacing_m=100.0, n_lines=11)
    field = build_street_field(edges, pixel_size_m=15.0, padding_m=200.0)

    candidates = search_candidates(
        field,
        "H",
        _build_h_target,
        sizes_m=(400.0,),
        angles_deg=(0.0,),
        step_m=100.0,
        top_k=10,
        nms_radius_m=300.0,
    )

    assert len(candidates) > 0
    assert len(candidates) <= 10
    assert all(isinstance(c, PlacementCandidate) for c in candidates)
    assert all(c.rough_score > 0.8 for c in candidates[:1])
    assert candidates[0].rough_score > 0.8
    assert candidates[0].digit_height_m == pytest.approx(400.0)
    assert candidates[0].angle_deg == pytest.approx(0.0)

    # Sorted descending by rough score.
    scores = [c.rough_score for c in candidates]
    assert scores == sorted(scores, reverse=True)

    # All accepted candidates respect the NMS radius.
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            dx = candidates[i].center_x - candidates[j].center_x
            dy = candidates[i].center_y - candidates[j].center_y
            assert np.hypot(dx, dy) >= 300.0 - 1e-6

    # Center stays inside the field bounds.
    for c in candidates:
        assert field.x_min <= c.center_x <= field.x_max
        assert field.y_min <= c.center_y <= field.y_max


def test_search_candidates_respects_top_k_and_multi_size_angles():
    edges = _make_grid_edges(spacing_m=100.0, n_lines=11)
    field = build_street_field(edges, pixel_size_m=15.0, padding_m=200.0)

    candidates = search_candidates(
        field,
        "H",
        _build_h_target,
        sizes_m=(400.0,),
        angles_deg=(-8.0, 0.0, 8.0),
        step_m=100.0,
        top_k=3,
        nms_radius_m=0.0,
    )
    assert len(candidates) == 3
    assert len({c.angle_deg for c in candidates}) <= 3
    scores = [c.rough_score for c in candidates]
    assert scores == sorted(scores, reverse=True)

    # A huge NMS radius collapses the search to one candidate.
    one = search_candidates(
        field,
        "H",
        _build_h_target,
        sizes_m=(400.0,),
        angles_deg=(0.0,),
        step_m=100.0,
        top_k=10,
        nms_radius_m=10000.0,
    )
    assert len(one) == 1


def test_build_street_field_edge_weights_prefers_main_streets_over_alleys():
    main_edges = _make_grid_edges(spacing_m=100.0, n_lines=11)
    alley_edges = main_edges + np.array([2000.0, 0.0])
    edges = np.vstack([main_edges, alley_edges])
    weights = np.concatenate(
        [
            np.ones(main_edges.shape[0], dtype=np.float64),
            np.full(alley_edges.shape[0], 2.5, dtype=np.float64),
        ]
    )

    field = build_street_field(
        edges, pixel_size_m=10.0, padding_m=200.0, edge_weights=weights
    )

    # On-street main grid pixels cost zero; alleys carry the weight penalty.
    assert float(field.sample_distance(500.0, 500.0)) == pytest.approx(0.0)
    assert float(field.sample_distance(2500.0, 500.0)) > 0.0

    target = _build_h_target("H", 400.0)
    main_placed = _make_target_text(
        "H",
        target.all_points + np.array([500.0, 500.0]),
        target.tangent_vectors,
    )
    alley_placed = _make_target_text(
        "H",
        target.all_points + np.array([2500.0, 500.0]),
        target.tangent_vectors,
    )
    main_rough, main_dist, _ = score_placement_rough(field, main_placed)
    alley_rough, alley_dist, _ = score_placement_rough(field, alley_placed)

    assert main_dist > alley_dist
    assert main_rough > alley_rough
    assert field.dist_transform.min() == pytest.approx(0.0)


def test_search_candidates_uses_v3_defaults():
    edges = _make_grid_edges(spacing_m=100.0, n_lines=11)
    field = build_street_field(edges)
    assert field.pixel_size_m == pytest.approx(10.0)

    candidates = search_candidates(field, "H", _build_h_target, top_k=12)
    assert 0 < len(candidates) <= 12

    default_sizes = {400.0, 500.0, 600.0}
    default_angles = {-12.0, -9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0, 12.0}
    assert {c.digit_height_m for c in candidates} <= default_sizes
    assert {c.digit_height_m for c in candidates} == default_sizes
    assert {c.angle_deg for c in candidates} <= default_angles

    scores = [c.rough_score for c in candidates]
    assert scores == sorted(scores, reverse=True)
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            if candidates[i].digit_height_m != candidates[j].digit_height_m:
                continue
            dx = candidates[i].center_x - candidates[j].center_x
            dy = candidates[i].center_y - candidates[j].center_y
            assert np.hypot(dx, dy) >= 250.0 - 1e-6


def test_search_candidates_concentric_ring_filter():
    edges = _make_grid_edges(spacing_m=100.0, n_lines=21)
    field = build_street_field(edges, pixel_size_m=15.0, padding_m=200.0)

    candidates = search_candidates(
        field,
        "H",
        _build_h_target,
        sizes_m=(400.0,),
        angles_deg=(0.0,),
        step_m=100.0,
        top_k=50,
        nms_radius_m=0.0,
        center_xy=(2000.0, 1500.0),
        min_radius_m=400.0,
        max_radius_m=900.0,
    )

    assert len(candidates) > 0
    assert all(isinstance(c, PlacementCandidate) for c in candidates)
    for c in candidates:
        dist = math.hypot(
            c.center_x - 2000.0, c.center_y - 1500.0
        )
        assert 400.0 - 1e-6 <= dist <= 900.0 + 1e-6

    # Without a ring filter, some valid center outside [400, 900] is reachable.
    unfiltered = search_candidates(
        field,
        "H",
        _build_h_target,
        sizes_m=(400.0,),
        angles_deg=(0.0,),
        step_m=100.0,
        top_k=50,
        nms_radius_m=0.0,
    )
    unfiltered_dists = [
        math.hypot(c.center_x - 2000.0, c.center_y - 1500.0) for c in unfiltered
    ]
    assert any(
        d < 400.0 - 1e-6 or d > 900.0 + 1e-6 for d in unfiltered_dists
    )


def test_search_candidates_keeps_best_candidates_per_size():
    edges = _make_grid_edges(spacing_m=100.0, n_lines=11)
    field = build_street_field(edges, pixel_size_m=15.0, padding_m=200.0)

    candidates = search_candidates(
        field,
        "H",
        _build_h_target,
        sizes_m=(400.0, 500.0, 600.0),
        angles_deg=(0.0,),
        step_m=100.0,
        top_k=9,
        nms_radius_m=300.0,
    )

    assert len(candidates) == 9
    size_counts = {
        size: sum(c.digit_height_m == pytest.approx(size) for c in candidates)
        for size in (400.0, 500.0, 600.0)
    }
    assert size_counts == {400.0: 3, 500.0: 3, 600.0: 3}

    scores = [c.rough_score for c in candidates]
    assert scores == sorted(scores, reverse=True)

    # NMS is applied within each size; candidates of different sizes may be
    # closer than nms_radius_m to each other.
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            if candidates[i].digit_height_m != candidates[j].digit_height_m:
                continue
            dx = candidates[i].center_x - candidates[j].center_x
            dy = candidates[i].center_y - candidates[j].center_y
            assert np.hypot(dx, dy) >= 300.0 - 1e-6
