"""Unit tests for stroke generation (dorado.strokes) and network helpers (dorado.network)."""

import math
from pathlib import Path

import numpy as np
import pytest
import shapely

from dorado.models import TargetText
from dorado.network import (
    apply_highway_weights,
    create_synthetic_grid,
    graph_to_edges_array,
    graph_to_edges_with_weights,
    load_osm_walk_network,
    prune_dead_ends,
)
from dorado.strokes import (
    ASPECT,
    available_digits,
    available_variants,
    build_target_text,
    get_stroke,
)


def _digit_lengths(digit_strokes: list[np.ndarray]) -> list[float]:
    return [float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))) for pts in digit_strokes]


class TestStrokeRegistry:
    def test_all_digits_have_blocky_stroke(self):
        assert available_digits() == sorted("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        for ch in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            stroke = get_stroke(ch)
            assert stroke.char == ch
            assert stroke.variant == "blocky"
            assert stroke.points.shape[1] == 2
            assert stroke.points.dtype == np.float64
            assert len(stroke.points) >= 2

    def test_focus_digits_have_both_variants(self):
        for ch in ("0", "2", "7"):
            assert available_variants(ch) == ["blocky", "rounded"]
            for v in ("blocky", "rounded"):
                stroke = get_stroke(ch, v)
                assert stroke.variant == v
                assert len(stroke.points) >= 2

    def test_variant_falls_back_to_blocky(self):
        assert get_stroke("3", "rounded").variant == "blocky"
        assert get_stroke("8", "rounded").variant == "blocky"

    def test_blocky_strokes_align_with_orthogonal_grid(self):
        """Blocky strokes use only axis-aligned segments."""
        for ch in "0123456789":
            pts = get_stroke(ch).points
            d = np.diff(pts, axis=0)
            dx_zero = np.abs(d[:, 0]) < 1e-12
            dy_zero = np.abs(d[:, 1]) < 1e-12
            assert np.all(dx_zero | dy_zero), f"digit {ch!r} has an oblique blocky segment"

    def test_unknown_char_raises(self):
        with pytest.raises(ValueError):
            get_stroke("?")

    def test_strokes_stay_in_normalized_box(self):
        for ch in "0123456789":
            for v in available_variants(ch):
                pts = get_stroke(ch, v).points
                assert pts[:, 0].min() >= -1e-9 and pts[:, 0].max() <= ASPECT + 1e-9, (ch, v, "x")
                assert pts[:, 1].min() >= -1e-9 and pts[:, 1].max() <= 1.0 + 1e-9, (ch, v, "y")


class TestBuildTargetText:
    def test_2027_structure(self):
        tt = build_target_text("2027", center_x=10.0, center_y=20.0, digit_height_m=100.0, sample_step_m=50.0)
        assert isinstance(tt, TargetText)
        assert tt.text == "2027"
        assert tt.digit_chars == ["2", "0", "2", "7"]
        assert len(tt.digit_strokes) == 4

        M = tt.all_points.shape[0]
        assert M > 0
        assert tt.all_points.shape == (M, 2)
        assert tt.tangent_vectors.shape == (M, 2)
        assert tt.digit_indices.shape == (M,)

        expected_idx = np.concatenate(
            [np.full(len(d), i, dtype=np.int64) for i, d in enumerate(tt.digit_strokes)]
        )
        np.testing.assert_array_equal(tt.digit_indices, expected_idx)

        # all_points is the concatenation of the per-digit arrays
        np.testing.assert_array_equal(tt.all_points, np.concatenate(tt.digit_strokes, axis=0))

        # unit tangents
        np.testing.assert_allclose(np.linalg.norm(tt.tangent_vectors, axis=1), 1.0, rtol=1e-9, atol=0.0)

        # sample spacing: consecutive samples are step_m apart in arc length, so
        # the straight-line gap is at most the step (equal when no corner is crossed)
        for d in tt.digit_strokes:
            assert d.shape[0] >= 2
            gaps = np.linalg.norm(np.diff(d, axis=0), axis=1)
            assert np.all(gaps <= 50.0 + 1e-6)

    def test_sample_spacing_exact(self):
        """Samples sit at exact step_m arc-length intervals on the digit polyline.

        Blocky '2' at height 100 m is the polyline (rel. to the box corner)
        (0,100) (65,100) (65,50) (0,50) (0,0) (65,0) with segment lengths
        65, 50, 65, 50, 65 (total 295 m); step 50 m gives s = 0, 50, 100, 150,
        200, 250, 295 (endpoint appended).
        """
        tt = build_target_text("2027", center_x=10.0, center_y=20.0, digit_height_m=100.0, sample_step_m=50.0)
        expected_second = np.array(
            [
                [-172.5, 70.0],
                [-122.5, 70.0],
                [-107.5, 35.0],
                [-142.5, 20.0],
                [-172.5, 0.0],
                [-152.5, -30.0],
                [-107.5, -30.0],
            ]
        )
        np.testing.assert_allclose(tt.digit_strokes[0], expected_second, atol=1e-9)
        # sample counts follow total lengths 295, 330, 295, 165 m
        assert [len(d) for d in tt.digit_strokes] == [7, 8, 7, 5]

    def test_layout_centering(self):
        # every blocky digit of "2027" spans the full normalized box, so the
        # resampled bounding box is centered exactly on the requested center
        tt = build_target_text("2027", center_x=-12.5, center_y=7.5, digit_height_m=100.0, sample_step_m=50.0)
        center = (tt.all_points.min(axis=0) + tt.all_points.max(axis=0)) / 2.0
        np.testing.assert_allclose(center, [-12.5, 7.5], atol=1e-6)

    def test_rotation_invariance_of_total_length(self):
        lengths = [
            sum(_digit_lengths(build_target_text("2027", 0.0, 0.0, 100.0, angle_deg=a, sample_step_m=50.0).digit_strokes))
            for a in (0.0, 37.5, 90.0, -45.0, 180.0)
        ]
        base = lengths[0]
        assert base > 0.0
        for L in lengths[1:]:
            assert abs(L - base) <= 1e-4 * max(1.0, base), f"length {L} drifted from {base} under rotation"

        # tangents stay unit-length after rotation
        tt = build_target_text("2027", 0.0, 0.0, 100.0, angle_deg=37.5, sample_step_m=50.0)
        np.testing.assert_allclose(np.linalg.norm(tt.tangent_vectors, axis=1), 1.0, rtol=1e-9, atol=0.0)

    def test_short_digit_yields_two_samples(self):
        # '7' at height 30 m is 0.65*30 + 30 = 49.5 m long < 50 m step
        tt = build_target_text("7", 0.0, 0.0, 30.0, sample_step_m=50.0)
        assert tt.all_points.shape == (2, 2)
        np.testing.assert_allclose(np.linalg.norm(tt.tangent_vectors, axis=1), 1.0, rtol=1e-9, atol=0.0)

    def test_rounded_variant_changes_geometry(self):
        blocky = build_target_text("027", 0.0, 0.0, 100.0, variant="blocky")
        rounded = build_target_text("027", 0.0, 0.0, 100.0, variant="rounded")
        L_b = sum(_digit_lengths(blocky.digit_strokes))
        L_r = sum(_digit_lengths(rounded.digit_strokes))
        assert not math.isclose(L_r, L_b, rel_tol=0.05), f"rounded length {L_r} too close to blocky {L_b}"

    def test_invalid_input_raises(self):
        with pytest.raises(ValueError):
            build_target_text("2?27", 0.0, 0.0, 100.0)
        with pytest.raises(ValueError):
            build_target_text("", 0.0, 0.0, 100.0)
        with pytest.raises(ValueError):
            build_target_text("2027", 0.0, 0.0, -1.0)


class TestDigitCorners:
    """TargetText.digit_corners: per-digit key corner/end vertices in meters."""

    def test_blocky_corners_populated(self):
        tt = build_target_text("2027", center_x=10.0, center_y=20.0, digit_height_m=100.0, sample_step_m=50.0)
        assert len(tt.digit_corners) == 4
        for i, corners in enumerate(tt.digit_corners):
            assert corners.dtype == np.float64
            assert corners.ndim == 2 and corners.shape[1] == 2
            assert 2 <= corners.shape[0] <= 9
            # corners match the digit_strokes endpoints
            np.testing.assert_allclose(corners[0], tt.digit_strokes[i][0], atol=1e-9)
            np.testing.assert_allclose(corners[-1], tt.digit_strokes[i][-1], atol=1e-9)

    def test_blocky_corner_values(self):
        # "2027": x0 = 10 - 365/2 = -172.5, y0 = 20 - 50 = -30, A = 65 m
        tt = build_target_text("2027", center_x=10.0, center_y=20.0, digit_height_m=100.0, sample_step_m=50.0)
        expected_first = np.array(
            [[-172.5, 70.0], [-107.5, 70.0], [-107.5, 20.0], [-172.5, 20.0], [-172.5, -30.0], [-107.5, -30.0]]
        )
        np.testing.assert_allclose(tt.digit_corners[0], expected_first, atol=1e-9)

    def test_rounded_corners_are_simplified_key_points(self):
        for ch in "027":
            tt = build_target_text(ch, 0.0, 0.0, 100.0, variant="rounded")
            corners = tt.digit_corners[0]
            stroke_pts = tt.digit_strokes[0]
            # dense rounded strokes are reduced to 4-9 key vertices, endpoints kept
            assert 4 <= corners.shape[0] <= 9, (ch, corners.shape)
            np.testing.assert_allclose(corners[0], stroke_pts[0], atol=1e-9)
            np.testing.assert_allclose(corners[-1], stroke_pts[-1], atol=1e-9)

    def test_corners_follow_rotation(self):
        base = build_target_text("2027", 0.0, 0.0, 100.0, angle_deg=0.0, sample_step_m=50.0)
        rot = build_target_text("2027", 0.0, 0.0, 100.0, angle_deg=37.5, sample_step_m=50.0)
        th = math.radians(37.5)
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        for cb, cr in zip(base.digit_corners, rot.digit_corners):
            np.testing.assert_allclose(cr, (R @ cb.T).T, atol=1e-9)


class TestSyntheticGrid:
    def test_default_grid_counts(self):
        G = create_synthetic_grid(width_m=4000.0, height_m=3000.0, block_size_m=100.0)
        # 40 x 30 blocks -> 41 x 31 nodes; 40*31 horizontal + 30*41 vertical segments,
        # each present in both directions
        assert G.number_of_nodes() == 41 * 31
        assert G.number_of_edges() == 2 * (40 * 31 + 30 * 41)
        assert G.graph["crs"] == "local_metric"

    def test_bidirectional_edges_with_length_and_geometry(self):
        G = create_synthetic_grid(width_m=1000.0, height_m=1000.0, block_size_m=500.0)
        assert G.number_of_nodes() == 9
        assert G.number_of_edges() == 24

        lengths = set()
        for u, v, _key, data in G.edges(keys=True, data=True):
            # reverse direction exists with the same length
            assert G.has_edge(v, u)
            rev = G.get_edge_data(v, u)
            assert any(d["length"] == data["length"] for d in rev.values())
            # geometry matches node coordinates
            assert isinstance(data["geometry"], shapely.geometry.LineString)
            coords = list(data["geometry"].coords)
            assert len(coords) == 2
            assert math.isclose(coords[0][0], G.nodes[u]["x"]) and math.isclose(coords[0][1], G.nodes[u]["y"])
            assert math.isclose(coords[1][0], G.nodes[v]["x"]) and math.isclose(coords[1][1], G.nodes[v]["y"])
            assert math.isclose(data["length"], math.dist(coords[0], coords[1]), rel_tol=1e-12)
            lengths.add(data["length"])
        assert lengths == {500.0}

        # every node has metric x/y attributes
        for n, attrs in G.nodes(data=True):
            assert isinstance(attrs["x"], float) and isinstance(attrs["y"], float)

    def test_block_count_rounding(self):
        G = create_synthetic_grid(width_m=1000.0, height_m=950.0, block_size_m=300.0)
        assert G.graph["width_m"] == 900.0
        assert G.graph["height_m"] == 900.0

    def test_graph_to_edges_array_small(self):
        G = create_synthetic_grid(width_m=2000.0, height_m=1000.0, block_size_m=500.0, origin_x=100.0, origin_y=200.0)
        E = G.number_of_edges()
        arr = graph_to_edges_array(G)
        assert arr.shape == (E, 2, 2)
        assert arr.dtype == np.float64

        # per-row segment length matches the stored edge length (same iteration order)
        seg_len = np.linalg.norm(arr[:, 1] - arr[:, 0], axis=1)
        graph_len = np.array([d["length"] for _u, _v, _k, d in G.edges(keys=True, data=True)], dtype=float)
        np.testing.assert_allclose(seg_len, graph_len, rtol=1e-12)

        # all segments live inside the requested footprint
        assert arr[:, :, 0].min() == 100.0 and arr[:, :, 0].max() == 100.0 + 2000.0
        assert arr[:, :, 1].min() == 200.0 and arr[:, :, 1].max() == 200.0 + 1000.0

    def test_graph_to_edges_array_default(self):
        G = create_synthetic_grid()
        arr = graph_to_edges_array(G)
        assert arr.shape == (G.number_of_edges(), 2, 2)
        np.testing.assert_allclose(np.linalg.norm(arr[:, 1] - arr[:, 0], axis=1), 100.0, rtol=1e-12)


class TestPruneDeadEnds:
    def test_pristine_grid_is_unchanged(self):
        G = create_synthetic_grid(width_m=1000.0, height_m=500.0, block_size_m=500.0)
        H = prune_dead_ends(G)
        assert set(H.nodes) == set(G.nodes)
        assert H.number_of_edges() == G.number_of_edges()
        # G itself was not modified (2x1 blocks -> 3x2 nodes, 14 directed edges)
        assert G.number_of_nodes() == 6
        assert G.number_of_edges() == 14

    def test_dead_end_stub_removed(self):
        G = create_synthetic_grid(width_m=1000.0, height_m=1000.0, block_size_m=500.0)
        x0, y0 = G.nodes[0]["x"], G.nodes[0]["y"]
        G.add_node(100, x=x0 + 50.0, y=y0 - 50.0)
        G.add_edge(0, 100, length=70.710678, geometry=shapely.geometry.LineString([(x0, y0), (x0 + 50.0, y0 - 50.0)]))
        G.add_edge(100, 0, length=70.710678, geometry=shapely.geometry.LineString([(x0 + 50.0, y0 - 50.0), (x0, y0)]))
        grid_edges = G.number_of_edges() - 2
        H = prune_dead_ends(G)
        assert 100 not in H.nodes
        assert set(H.nodes) == set(G.nodes) - {100}
        assert H.number_of_edges() == grid_edges  # every grid street survives
        # original graph untouched (copy semantics)
        assert 100 in G.nodes

    def test_iterative_peeling_of_stub_chain(self):
        G = create_synthetic_grid(width_m=1000.0, height_m=1000.0, block_size_m=500.0)
        x0, y0 = G.nodes[0]["x"], G.nodes[0]["y"]
        G.add_node(100, x=x0 + 50.0, y=y0 - 50.0)
        G.add_node(101, x=x0 + 100.0, y=y0 - 100.0)
        G.add_edge(0, 100, length=70.710678, geometry=shapely.geometry.LineString([(x0, y0), (x0 + 50.0, y0 - 50.0)]))
        G.add_edge(100, 0, length=70.710678, geometry=shapely.geometry.LineString([(x0 + 50.0, y0 - 50.0), (x0, y0)]))
        G.add_edge(100, 101, length=70.710678, geometry=shapely.geometry.LineString([(x0 + 50.0, y0 - 50.0), (x0 + 100.0, y0 - 100.0)]))
        G.add_edge(101, 100, length=70.710678, geometry=shapely.geometry.LineString([(x0 + 100.0, y0 - 100.0), (x0 + 50.0, y0 - 50.0)]))
        H = prune_dead_ends(G)
        # both chain links are cul-de-sacs and are peeled iteratively
        assert not ({100, 101} & set(H.nodes))
        assert set(H.nodes) == set(G.nodes) - {100, 101}
        assert H.number_of_edges() == G.number_of_edges() - 4

    def test_one_way_stub_removed(self):
        G = create_synthetic_grid(width_m=500.0, height_m=500.0, block_size_m=500.0)
        x0, y0 = G.nodes[0]["x"], G.nodes[0]["y"]
        G.add_node(50, x=x0 + 25.0, y=y0)
        G.add_edge(0, 50, length=25.0, geometry=shapely.geometry.LineString([(x0, y0), (x0 + 25.0, y0)]))
        H = prune_dead_ends(G)
        assert 50 not in H.nodes
        assert set(H.nodes) == set(G.nodes) - {50}
        assert H.number_of_edges() == G.number_of_edges() - 1


def _add_edge_pair(G, u, v, x, y, **attrs):
    """Bidirectional edge pair of length 100 m along the +x axis."""
    G.add_edge(u, v, length=100.0, geometry=shapely.geometry.LineString([(x, y), (x + 100.0, y)]), **attrs)
    G.add_edge(v, u, length=100.0, geometry=shapely.geometry.LineString([(x + 100.0, y), (x, y)]), **attrs)


class TestHighwayWeights:
    @staticmethod
    def _weighted_street_line() -> tuple["nx.MultiDiGraph", list[tuple[int, int, float]]]:
        import networkx as nx

        G = nx.MultiDiGraph()
        G.graph["crs"] = "local_metric"
        for k in range(1, 15):
            G.add_node(k, x=float(100.0 * (k - 1)), y=0.0)
        cases = [
            ((1, 2), {"highway": "residential"}, 1.0),
            ((2, 3), {"highway": "primary"}, 1.3),
            ((3, 4), {"highway": "motorway", "access": "no"}, 1e6),
            ((4, 5), {"highway": "residential", "access": "private"}, 1e6),
            ((5, 6), {"highway": "service"}, 1.8),
            ((6, 7), {"highway": "footway", "foot": "no"}, 1e6),
            ((7, 8), {"highway": "pedestrian"}, 2.2),
            ((8, 9), {"highway": "track"}, 1.8),
            ((9, 10), {"highway": "steps"}, 2.2),
            ((10, 11), {"highway": "secondary"}, 1.0),
            ((11, 12), {"highway": "tertiary"}, 1.0),
            ((12, 13), {"highway": "living_street"}, 1.0),
            ((13, 14), {}, 1.0),  # no recognized highway tag -> default multiplier
        ]
        expected: list[tuple[int, int, float]] = []
        for i, ((u, v), tags, mult) in enumerate(cases):
            _add_edge_pair(G, u, v, 100.0 * i, 0.0, **tags)
            expected.append((u, v, mult))
            expected.append((v, u, mult))
        return G, expected

    def test_run_weight_by_street_class(self):
        G, expected = self._weighted_street_line()
        H = apply_highway_weights(G)
        assert isinstance(H, type(G))
        assert H.number_of_nodes() == G.number_of_nodes()
        for u, v, mult in expected:
            for data in H.get_edge_data(u, v).values():
                assert data["run_multiplier"] == mult, (u, v, data)
                assert data["run_weight"] == pytest.approx(mult * 100.0)

    def test_original_graph_not_modified(self):
        G, _ = self._weighted_street_line()
        apply_highway_weights(G)
        for data in list(G.get_edge_data(1, 2).values()):
            assert "run_weight" not in data and "run_multiplier" not in data

    def test_weighted_edges_are_reflected_in_edges_with_weights(self):
        G, _ = self._weighted_street_line()
        H = apply_highway_weights(G)
        edges_m, multipliers = graph_to_edges_with_weights(H)
        assert edges_m.shape == (H.number_of_edges(), 2, 2)
        assert multipliers.shape == (H.number_of_edges(),)
        # per-edge multipliers in the same order as G.edges
        per_edge = [float(d.get("run_multiplier", 1.0)) for _u, _v, _k, d in H.edges(keys=True, data=True)]
        np.testing.assert_allclose(multipliers, np.array(per_edge, dtype=np.float64))


class TestGraphToEdgesWithWeights:
    def test_default_multipliers_on_unweighted_graph(self):
        G = create_synthetic_grid(width_m=2000.0, height_m=1000.0, block_size_m=500.0)
        edges_m, multipliers = graph_to_edges_with_weights(G)
        np.testing.assert_array_equal(edges_m, graph_to_edges_array(G))
        assert multipliers.shape == (G.number_of_edges(),)
        np.testing.assert_allclose(multipliers, 1.0)

    def test_empty_graph(self):
        import networkx as nx

        edges_m, multipliers = graph_to_edges_with_weights(nx.MultiDiGraph())
        assert edges_m.shape == (0, 2, 2)
        assert multipliers.shape == (0,)


def _cache_files() -> list[Path]:
    """Cached OSM walk networks that ship with this checkout (cache/ is gitignored)."""
    root = Path(__file__).resolve().parent.parent
    return sorted((root / "cache").glob("walk_network_*.graphml"))


class TestOsmLoader:
    """Exercise the GraphML caching path; skips the OSM-specific tests when no
    cached walk network ships with this checkout (cache/ is gitignored)."""

    def test_graphml_safe_roundtrip(self, tmp_path):
        """Non-serializable attrs (pyproj CRS, shapely geometry, dicts) are
        stripped for GraphML; int node keys and WGS84 crs are restored on read."""
        import networkx as nx
        import pyproj
        from shapely.geometry import LineString

        from dorado.network import _graphml_safe, _read_graphml_cached

        G = nx.MultiDiGraph()
        G.graph["crs"] = pyproj.CRS.from_epsg(4326)
        G.graph["created_at"] = "2026-01-01T00:00:00"
        G.graph["tags"] = {"amenity": "bank"}  # dict: not GraphML-serializable
        G.add_node(1, x=110.35, y=-7.79, street_name="Jl. Malioboro")
        G.add_node(2, x=110.36, y=-7.78, street_name="Jl. Malioboro")
        G.add_edge(1, 2, length=101.5, geometry=LineString([(110.35, -7.79), (110.36, -7.78)]))

        cache_file = tmp_path / "walk_network_test.graphml"
        nx.write_graphml(_graphml_safe(G), cache_file)
        H = _read_graphml_cached(cache_file)

        assert set(H.nodes) == {1, 2}  # int keys restored
        assert H.graph["crs"] is not None  # WGS84 crs restored for project_graph
        data = next(iter(H.get_edge_data(1, 2).values()))
        assert data["length"] == 101.5
        assert "geometry" not in data  # shapely object stripped
        assert "tags" not in H.graph  # dict stripped

    @pytest.mark.skipif(not _cache_files(), reason="no cached OSM walk network (cache/) in this checkout")
    def test_load_osm_walk_network_from_cache(self):
        import osmnx as ox

        from dorado.network import _read_graphml_cached

        root = Path(__file__).resolve().parent.parent
        default_file = root / "cache" / "walk_network_Yogyakarta_Indonesia.graphml"
        if default_file.exists():
            G, meta = load_osm_walk_network(cache_dir=str(root / "cache"))
            assert meta["source"] == "cache"
            assert meta["n_nodes"] == G.number_of_nodes()
            assert meta["n_edges"] == G.number_of_edges()
            assert meta["crs"] is not None
            assert meta["transformer_to_latlon"] is not None
        else:
            # cache dir present but not under the default place name: exercise
            # the same low-level path a default call would take on it
            G0 = _read_graphml_cached(_cache_files()[0])
            G = ox.project_graph(G0)
        x, y = next(iter(G.nodes.values()))["x"], next(iter(G.nodes.values()))["y"]
        # UTM 49S (EPSG:32749, 108-114E) covers Yogyakarta: x ~ 4.3e5 m, y ~ 9.1e7 m
        assert 0.0 < x < 1e6
        assert 0.0 < y < 1e9
