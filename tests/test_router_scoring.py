"""Unit tests for Stage 4-7: router, scoring, rendering, and GPX export."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import gpxpy
import networkx as nx
import numpy as np
import pytest

from dorado.models import PlacementCandidate, RoutedDigit, TargetText
from dorado.render import (
    _compute_debug_bounds,
    export_gpx,
    render_debug_overlay,
    render_strava_preview,
)
from dorado.router import _remove_spurs, route_target_on_graph
from dorado.scoring import _compute_tangents, rank_candidates, score_route


def _build_grid_graph(nx_nodes: int = 12, ny_nodes: int = 12, step_m: float = 100.0) -> tuple[nx.MultiDiGraph, np.ndarray]:
    """Create a synthetic bidirectional 100 m street grid graph and edge segments."""
    G = nx.MultiDiGraph()
    for ix in range(nx_nodes):
        for iy in range(ny_nodes):
            nid = ix * ny_nodes + iy
            G.add_node(nid, x=ix * step_m, y=iy * step_m)

    segments: list[list[list[float]]] = []
    for ix in range(nx_nodes):
        for iy in range(ny_nodes):
            u = ix * ny_nodes + iy
            for dx, dy in ((1, 0), (0, 1)):
                jx, jy = ix + dx, iy + dy
                if jx < nx_nodes and jy < ny_nodes:
                    v = jx * ny_nodes + jy
                    G.add_edge(u, v, length=step_m)
                    G.add_edge(v, u, length=step_m)
                    segments.append(
                        [
                            [ix * step_m, iy * step_m],
                            [jx * step_m, jy * step_m],
                        ]
                    )

    edges_m = np.asarray(segments, dtype=np.float64)
    return G, edges_m


def _sample_polyline(vertices: np.ndarray, step_m: float = 25.0) -> np.ndarray:
    """Sample a polyline densely at uniform arc-length intervals."""
    pts: list[np.ndarray] = []
    for a, b in zip(vertices[:-1], vertices[1:]):
        dist = float(np.linalg.norm(b - a))
        n = max(2, int(np.ceil(dist / step_m)) + 1)
        t = np.linspace(0.0, 1.0, n)
        seg = a[None, :] * (1.0 - t[:, None]) + b[None, :] * t[:, None]
        pts.append(seg if not pts else seg[1:])
    return np.vstack(pts)


def _make_target(chars_and_vertices: list[tuple[str, np.ndarray]]) -> TargetText:
    digit_strokes: list[np.ndarray] = []
    digit_corners: list[np.ndarray] = []
    digit_chars: list[str] = []
    all_pts: list[np.ndarray] = []
    all_tan: list[np.ndarray] = []
    digit_indices: list[np.ndarray] = []

    for idx, (ch, verts) in enumerate(chars_and_vertices):
        verts_arr = np.asarray(verts, dtype=np.float64)
        sampled = _sample_polyline(verts_arr, step_m=25.0)
        tangents = _compute_tangents(sampled)
        digit_strokes.append(sampled)
        digit_corners.append(verts_arr)
        digit_chars.append(ch)
        all_pts.append(sampled)
        all_tan.append(tangents)
        digit_indices.append(np.full(sampled.shape[0], idx, dtype=int))

    return TargetText(
        text="".join(digit_chars),
        digit_strokes=digit_strokes,
        digit_chars=digit_chars,
        all_points=np.vstack(all_pts),
        tangent_vectors=np.vstack(all_tan),
        digit_indices=np.concatenate(digit_indices),
        digit_corners=digit_corners,
    )


def _digit_7_vertices(offset_x: float = 200.0, offset_y: float = 200.0) -> np.ndarray:
    return np.array(
        [
            [offset_x, offset_y + 600.0],
            [offset_x + 400.0, offset_y + 600.0],
            [offset_x + 400.0, offset_y],
        ],
        dtype=np.float64,
    )


def _digit_2_vertices(offset_x: float = 200.0, offset_y: float = 200.0) -> np.ndarray:
    return np.array(
        [
            [offset_x, offset_y + 600.0],
            [offset_x + 400.0, offset_y + 600.0],
            [offset_x + 400.0, offset_y + 300.0],
            [offset_x, offset_y + 300.0],
            [offset_x, offset_y],
            [offset_x + 400.0, offset_y],
        ],
        dtype=np.float64,
    )


def test_route_digit_7_high_score() -> None:
    G, _ = _build_grid_graph()
    target = _make_target([("7", _digit_7_vertices())])
    placement = PlacementCandidate(
        center_x=400.0, center_y=500.0, digit_height_m=600.0, angle_deg=0.0, rough_score=1.0
    )

    cand = route_target_on_graph(G, target, placement)

    assert len(cand.routed_digits) == 1
    assert cand.routed_digits[0].char == "7"
    assert cand.routed_digits[0].length_m > 0.0
    assert cand.score.total_score > 0.7
    assert cand.score.coverage > 0.7
    assert cand.score.excess > 0.7
    assert cand.score.worst_digit > 0.7
    assert cand.full_coords_m.shape[0] > 0


def test_route_digit_2_high_score() -> None:
    G, _ = _build_grid_graph()
    target = _make_target([("2", _digit_2_vertices())])
    placement = PlacementCandidate(
        center_x=400.0, center_y=500.0, digit_height_m=600.0, angle_deg=0.0, rough_score=1.0
    )

    cand = route_target_on_graph(G, target, placement)

    assert len(cand.routed_digits) == 1
    assert cand.routed_digits[0].char == "2"
    assert cand.score.total_score > 0.7
    assert cand.score.coverage > 0.7
    assert cand.score.excess > 0.7


def test_rank_candidates_shape_then_distance_tiebreak() -> None:
    G, _ = _build_grid_graph()
    target = _make_target([("7", _digit_7_vertices())])
    placement = PlacementCandidate(400.0, 500.0, 600.0, 0.0, 1.0)
    base = route_target_on_graph(G, target, placement)

    # Candidate A: score 0.85, distance way out of range (2000 m)
    cand_a = replace(base, score=replace(base.score, total_score=0.85, total_distance_m=2000.0))
    # Candidate B: score 0.84 (within 0.02 of A), distance inside [6000, 16000]
    cand_b = replace(base, score=replace(base.score, total_score=0.84, total_distance_m=10000.0))
    # Candidate C: score 0.70 (clearly worse), distance inside [6000, 16000]
    cand_c = replace(base, score=replace(base.score, total_score=0.70, total_distance_m=11000.0))

    ranked = rank_candidates([cand_c, cand_a, cand_b], min_dist_m=6000.0, max_dist_m=16000.0)
    assert [c.score.total_score for c in ranked] == [0.84, 0.85, 0.70]


def test_score_route_empty_digits() -> None:
    target = _make_target([("7", _digit_7_vertices())])
    breakdown = score_route(target, [])
    assert breakdown.total_score == 0.0
    assert breakdown.coverage == 0.0
    assert breakdown.excess == 0.0
    assert breakdown.worst_digit == 0.0
    assert breakdown.per_digit_scores == [0.0]


def test_render_and_gpx_export(tmp_path: Path) -> None:
    G, edges_m = _build_grid_graph(nx_nodes=16, ny_nodes=12, step_m=100.0)
    target = _make_target(
        [
            ("2", _digit_2_vertices(offset_x=100.0, offset_y=200.0)),
            ("7", _digit_7_vertices(offset_x=700.0, offset_y=200.0)),
        ]
    )
    placement = PlacementCandidate(600.0, 500.0, 600.0, 0.0, 1.0)
    cand = route_target_on_graph(G, target, placement)

    strava_png = tmp_path / "strava_preview.png"
    debug_png = tmp_path / "debug_overlay.png"
    gpx_path = tmp_path / "route.gpx"

    render_strava_preview(cand, str(strava_png))
    render_debug_overlay(edges_m, target, cand, str(debug_png))

    assert strava_png.exists() and strava_png.stat().st_size > 0
    assert strava_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    assert debug_png.exists() and debug_png.stat().st_size > 0
    assert debug_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # Without coords_latlon, export_gpx must raise ValueError.
    with pytest.raises(ValueError):
        export_gpx(cand, str(gpx_path))

    # Synthesize lat/lon from local metric coords for GPX export verification.
    latlon = np.column_stack(
        (
            37.77 + cand.full_coords_m[:, 1] / 111_000.0,
            -122.42 + cand.full_coords_m[:, 0] / 88_000.0,
        )
    )
    cand_with_ll = replace(cand, coords_latlon=latlon)
    export_gpx(cand_with_ll, str(gpx_path), name="27")

    assert gpx_path.exists() and gpx_path.stat().st_size > 0
    gpx_xml = gpx_path.read_text(encoding="utf-8")
    assert 'version="1.1"' in gpx_xml

    parsed = gpxpy.parse(gpx_xml)
    assert len(parsed.tracks) == 1
    assert parsed.tracks[0].name == "27"
    assert len(cand.connector_coords_m) == 1
    assert cand.connector_coords_m[0].shape[0] >= 2
    assert len(parsed.tracks[0].segments) == 1
    assert len(parsed.tracks[0].segments[0].points) >= sum(
        rd.coords_m.shape[0] for rd in cand.routed_digits
    )


def test_spur_removal() -> None:
    assert _remove_spurs([1, 2, 3, 2, 4], protected_nodes=set()) == [1, 2, 4]
    assert _remove_spurs([1, 2, 3, 4, 3, 2, 5], protected_nodes=set()) == [1, 2, 5]
    # Protected corner node must not be stripped.
    assert _remove_spurs([1, 2, 3, 2, 4], protected_nodes={3}) == [1, 2, 3, 2, 4]


def test_multi_digit_connector_populated() -> None:
    G, _ = _build_grid_graph(nx_nodes=16, ny_nodes=12, step_m=100.0)
    target = _make_target(
        [
            ("2", _digit_2_vertices(offset_x=100.0, offset_y=200.0)),
            ("7", _digit_7_vertices(offset_x=700.0, offset_y=200.0)),
        ]
    )
    placement = PlacementCandidate(600.0, 500.0, 600.0, 0.0, 1.0)
    cand = route_target_on_graph(G, target, placement)

    assert len(cand.routed_digits) == 2
    assert len(cand.connector_coords_m) == 1
    conn = cand.connector_coords_m[0]
    assert conn.shape[0] >= 2
    # Connector connects end of digit 0 to start of digit 1.
    np.testing.assert_allclose(conn[0], cand.routed_digits[0].coords_m[-1])
    np.testing.assert_allclose(conn[-1], cand.routed_digits[1].coords_m[0])
    assert cand.full_coords_m.shape[0] == (
        cand.routed_digits[0].coords_m.shape[0]
        + conn.shape[0]
        + cand.routed_digits[1].coords_m.shape[0]
    )


def test_debug_overlay_zoomed_bounds(tmp_path: Path) -> None:
    G, _ = _build_grid_graph(nx_nodes=16, ny_nodes=12, step_m=100.0)
    target = _make_target(
        [
            ("2", _digit_2_vertices(offset_x=100.0, offset_y=200.0)),
            ("7", _digit_7_vertices(offset_x=700.0, offset_y=200.0)),
        ]
    )
    placement = PlacementCandidate(600.0, 500.0, 600.0, 0.0, 1.0)
    cand = route_target_on_graph(G, target, placement)

    # Include an 80 km province-wide edge array.
    far_edges = np.array(
        [
            [[-40_000.0, -40_000.0], [40_000.0, 40_000.0]],
            [[0.0, 0.0], [100.0, 0.0]],
            [[200.0, 300.0], [300.0, 300.0]],
        ],
        dtype=np.float64,
    )
    xlim, ylim = _compute_debug_bounds(target, cand)
    assert xlim[1] - xlim[0] < 3000.0
    assert ylim[1] - ylim[0] < 3000.0

    debug_png = tmp_path / "zoomed_debug.png"
    render_debug_overlay(far_edges, target, cand, str(debug_png))
    assert debug_png.exists() and debug_png.stat().st_size > 0


def test_score_route_rejection_gate() -> None:
    target = _make_target([("7", _digit_7_vertices(offset_x=0.0, offset_y=0.0))])
    # Target length for digit 7 is 400 + 600 = 1000 m.
    good_coords = _digit_7_vertices(offset_x=0.0, offset_y=0.0)
    good = score_route(
        target,
        [RoutedDigit(char="7", node_ids=[0, 1, 2], coords_m=good_coords, length_m=1000.0)],
    )
    assert good.rejected is False
    assert good.total_score > 0.7

    # Same coords, but wildly inflated length (> 2.5 * target_len).
    bloated = score_route(
        target,
        [RoutedDigit(char="7", node_ids=[0, 1, 2], coords_m=good_coords, length_m=3000.0)],
    )
    assert bloated.rejected is True
    assert bloated.total_score == 0.0

    # Low coverage (< 0.55) triggers the hard rejection gate too.
    short_coords = np.array([[0.0, 600.0], [150.0, 600.0]], dtype=np.float64)
    low_cov = score_route(
        target,
        [RoutedDigit(char="7", node_ids=[0, 1], coords_m=short_coords, length_m=150.0)],
    )
    assert low_cov.coverage < 0.55
    assert low_cov.rejected is True
    assert low_cov.total_score == 0.0


def test_score_route_relative_threshold_scales_with_height() -> None:
    # Single vertical segment of height 400 m shifted orthogonally in x.
    # At digit_height_m=400.0, match_threshold_m = 0.08 * 400 = 32.0 m.
    verts = np.array([[0.0, 0.0], [0.0, 400.0]], dtype=np.float64)
    target = _make_target([("1", verts)])

    # Offset by 30 m (inside 32 m tolerance) -> full coverage, not rejected.
    shifted_inside = verts + np.array([30.0, 0.0])
    inside = score_route(
        target,
        [RoutedDigit(char="1", node_ids=[0, 1], coords_m=shifted_inside, length_m=400.0)],
        digit_height_m=400.0,
    )
    assert inside.coverage == pytest.approx(1.0)
    assert inside.rejected is False

    # Offset by 35 m (outside 32 m tolerance) -> misses all points, rejected.
    shifted_outside = verts + np.array([35.0, 0.0])
    outside = score_route(
        target,
        [RoutedDigit(char="1", node_ids=[0, 1], coords_m=shifted_outside, length_m=400.0)],
        digit_height_m=400.0,
    )
    assert outside.coverage == 0.0
    assert outside.rejected is True
    assert outside.total_score == 0.0

    # Without explicit digit_height_m, target bounding box height (400 m) is inferred.
    inferred_inside = score_route(
        target,
        [RoutedDigit(char="1", node_ids=[0, 1], coords_m=shifted_inside, length_m=400.0)],
    )
    inferred_outside = score_route(
        target,
        [RoutedDigit(char="1", node_ids=[0, 1], coords_m=shifted_outside, length_m=400.0)],
    )
    assert inferred_inside.coverage == pytest.approx(1.0)
    assert inferred_outside.coverage == 0.0


def test_score_route_penalizes_bad_connector_not_baseline() -> None:
    d0 = np.array(
        [
            [0.0, 0.0],
            [0.0, 600.0],
            [400.0, 600.0],
            [400.0, 0.0],
            [0.0, 0.0],
        ],
        dtype=np.float64,
    )
    d1 = _digit_7_vertices(offset_x=600.0, offset_y=0.0)
    target = _make_target([("0", d0), ("7", d1)])
    routed = [
        RoutedDigit(char="0", node_ids=[0, 1, 2, 3, 4], coords_m=d0, length_m=2000.0),
        RoutedDigit(char="7", node_ids=[5, 6, 7], coords_m=d1, length_m=1000.0),
    ]

    # Clean horizontal baseline bridge from bottom-right of "0" to bottom-left of "7".
    baseline_conn = np.array([[400.0, 0.0], [600.0, 0.0]], dtype=np.float64)
    clean_score = score_route(
        target,
        routed,
        connector_coords_m=[baseline_conn],
        digit_height_m=600.0,
    )

    # Bad connector cutting vertically up through the middle of "0" and across.
    vertical_conn = np.array(
        [[200.0, 0.0], [200.0, 600.0], [600.0, 0.0]],
        dtype=np.float64,
    )
    bad_score = score_route(
        target,
        routed,
        connector_coords_m=[vertical_conn],
        digit_height_m=600.0,
    )

    assert clean_score.excess == pytest.approx(1.0)
    assert bad_score.excess < clean_score.excess
    assert bad_score.total_score < clean_score.total_score


def test_rank_candidates_non_rejected_ahead_of_rejected() -> None:
    G, _ = _build_grid_graph()
    target = _make_target([("7", _digit_7_vertices())])
    placement = PlacementCandidate(400.0, 500.0, 600.0, 0.0, 1.0)
    base = route_target_on_graph(G, target, placement)

    rejected_high = replace(
        base, score=replace(base.score, total_score=0.95, total_distance_m=9000.0, rejected=True)
    )
    valid_low = replace(
        base, score=replace(base.score, total_score=0.55, total_distance_m=2000.0, rejected=False)
    )
    ranked = rank_candidates([rejected_high, valid_low])
    assert ranked[0].score.rejected is False
    assert ranked[1].score.rejected is True


def test_rank_candidates_default_range() -> None:
    G, _ = _build_grid_graph()
    target = _make_target([("7", _digit_7_vertices())])
    placement = PlacementCandidate(400.0, 500.0, 600.0, 0.0, 1.0)
    base = route_target_on_graph(G, target, placement)

    # 4.9 km is inside default [3500, 15000], whereas 18 km is outside.
    cand_out = replace(base, score=replace(base.score, total_score=0.85, total_distance_m=18000.0))
    cand_in = replace(base, score=replace(base.score, total_score=0.84, total_distance_m=4900.0))

    ranked = rank_candidates([cand_out, cand_in])
    assert [c.score.total_score for c in ranked] == [0.84, 0.85]


def test_rank_candidates_home_proximity_tiebreak() -> None:
    G, _ = _build_grid_graph()
    target = _make_target([("7", _digit_7_vertices())])
    base = route_target_on_graph(G, target, PlacementCandidate(400.0, 500.0, 600.0, 0.0, 1.0))

    far_cand = replace(
        base,
        placement=PlacementCandidate(2000.0, 1500.0, 600.0, 0.0, 1.0),
        score=replace(base.score, total_score=0.85, total_distance_m=9000.0, rejected=False),
    )
    near_cand = replace(
        base,
        placement=PlacementCandidate(500.0, 600.0, 600.0, 0.0, 1.0),
        score=replace(base.score, total_score=0.84, total_distance_m=6000.0, rejected=False),
    )

    # Without home_xy, far_cand wins on route-distance midpoint (9000 vs 9250 midpoint).
    ranked_no_home = rank_candidates([far_cand, near_cand], min_dist_m=3500.0, max_dist_m=15000.0)
    assert [c.placement.center_x for c in ranked_no_home] == [2000.0, 500.0]

    # With home_xy near (450, 550), near_cand wins despite slightly lower score (0.01 delta)
    # and slightly further route-distance midpoint offset.
    ranked_with_home = rank_candidates(
        [far_cand, near_cand],
        min_dist_m=3500.0,
        max_dist_m=15000.0,
        home_xy=(450.0, 550.0),
    )
    assert [c.placement.center_x for c in ranked_with_home] == [500.0, 2000.0]


def _digit_0_vertices(offset_x: float = 200.0, offset_y: float = 200.0) -> np.ndarray:
    return np.array(
        [
            [offset_x, offset_y],
            [offset_x + 400.0, offset_y],
            [offset_x + 400.0, offset_y + 600.0],
            [offset_x, offset_y + 600.0],
            [offset_x, offset_y],
        ],
        dtype=np.float64,
    )


def _digit_6_vertices(offset_x: float = 200.0, offset_y: float = 200.0) -> np.ndarray:
    return np.array(
        [
            [offset_x + 400.0, offset_y + 600.0],
            [offset_x, offset_y + 600.0],
            [offset_x, offset_y + 300.0],
            [offset_x + 400.0, offset_y + 300.0],
            [offset_x + 400.0, offset_y],
            [offset_x, offset_y],
            [offset_x, offset_y + 300.0],
        ],
        dtype=np.float64,
    )


def test_gpx_export_backward_compatible_no_connectors(tmp_path: Path) -> None:
    G, _ = _build_grid_graph(nx_nodes=16, ny_nodes=12, step_m=100.0)
    target = _make_target(
        [
            ("2", _digit_2_vertices(offset_x=100.0, offset_y=200.0)),
            ("7", _digit_7_vertices(offset_x=700.0, offset_y=200.0)),
        ]
    )
    placement = PlacementCandidate(600.0, 500.0, 600.0, 0.0, 1.0)
    cand = route_target_on_graph(G, target, placement)

    digit_xy = np.vstack([rd.coords_m for rd in cand.routed_digits])
    latlon = np.column_stack(
        (
            37.77 + digit_xy[:, 1] / 111_000.0,
            -122.42 + digit_xy[:, 0] / 88_000.0,
        )
    )
    legacy = replace(cand, connector_coords_m=[], coords_latlon=latlon)
    gpx_path = tmp_path / "legacy.gpx"
    export_gpx(legacy, str(gpx_path), name="27")

    parsed = gpxpy.parse(gpx_path.read_text(encoding="utf-8"))
    assert len(parsed.tracks) == 1
    assert len(parsed.tracks[0].segments) == 2
    assert sum(len(s.points) for s in parsed.tracks[0].segments) == latlon.shape[0]


def test_joint_dp_02_clean_baseline_connector() -> None:
    G, _ = _build_grid_graph(nx_nodes=16, ny_nodes=12, step_m=100.0)
    target = _make_target(
        [
            ("0", _digit_0_vertices(offset_x=200.0, offset_y=200.0)),
            ("2", _digit_2_vertices(offset_x=800.0, offset_y=200.0)),
        ]
    )
    placement = PlacementCandidate(
        center_x=700.0, center_y=500.0, digit_height_m=600.0, angle_deg=0.0, rough_score=1.0
    )

    cand = route_target_on_graph(G, target, placement)

    assert len(cand.routed_digits) == 2
    assert len(cand.connector_coords_m) == 1
    conn = cand.connector_coords_m[0]
    assert conn.shape[0] >= 2
    # Connector stays on a single horizontal corridor (baseline y=200 or topline y=800).
    y_vals = conn[:, 1]
    assert float(np.ptp(y_vals)) < 1e-6
    assert float(y_vals[0]) in (200.0, 800.0)
    assert not cand.score.rejected
    assert cand.score.total_score > 0.75


def test_joint_dp_2026_clean_connectors_and_high_score() -> None:
    G, _ = _build_grid_graph(nx_nodes=28, ny_nodes=12, step_m=100.0)
    target = _make_target(
        [
            ("2", _digit_2_vertices(offset_x=200.0, offset_y=200.0)),
            ("0", _digit_0_vertices(offset_x=800.0, offset_y=200.0)),
            ("2", _digit_2_vertices(offset_x=1400.0, offset_y=200.0)),
            ("6", _digit_6_vertices(offset_x=2000.0, offset_y=200.0)),
        ]
    )
    placement = PlacementCandidate(
        center_x=1300.0, center_y=500.0, digit_height_m=600.0, angle_deg=0.0, rough_score=1.0
    )

    cand = route_target_on_graph(G, target, placement)

    assert len(cand.routed_digits) == 4
    assert len(cand.connector_coords_m) == 3
    for conn in cand.connector_coords_m:
        assert conn.shape[0] >= 2
        # No vertical cut through '0' or any digit interior: every connector stays flat.
        assert float(np.ptp(conn[:, 1])) < 1e-6
        assert float(conn[0, 1]) in (200.0, 800.0)
    # All connectors share the same corridor (one clean baseline or topline).
    corridors = {float(conn[0, 1]) for conn in cand.connector_coords_m}
    assert len(corridors) == 1
    assert not cand.score.rejected
    assert cand.score.total_score > 0.75
