"""Unit tests for Stage 4-7: router, scoring, rendering, and GPX export."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import gpxpy
import networkx as nx
import numpy as np
import pytest

from dorado.models import PlacementCandidate, TargetText
from dorado.render import export_gpx, render_debug_overlay, render_strava_preview
from dorado.router import route_target_on_graph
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
    digit_chars: list[str] = []
    all_pts: list[np.ndarray] = []
    all_tan: list[np.ndarray] = []
    digit_indices: list[np.ndarray] = []

    for idx, (ch, verts) in enumerate(chars_and_vertices):
        sampled = _sample_polyline(np.asarray(verts, dtype=np.float64), step_m=25.0)
        tangents = _compute_tangents(sampled)
        digit_strokes.append(sampled)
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
    assert len(parsed.tracks[0].segments) == 2
    assert sum(len(s.points) for s in parsed.tracks[0].segments) == latlon.shape[0]
