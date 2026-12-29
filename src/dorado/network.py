"""Street-network construction: synthetic orthogonal grid + OSMnx walk networks.

The synthetic grid works entirely in local metric coordinates (meters) and
needs no network access; the OSMnx loader downloads/caches a walkable street
network for a place (default: Yogyakarta, Indonesia) and projects it to the
local UTM zone so it can be matched against target strokes in meters.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import networkx as nx
import numpy as np
import pyproj
from shapely.geometry import LineString


def create_synthetic_grid(
    width_m: float = 4000.0,
    height_m: float = 3000.0,
    block_size_m: float = 100.0,
    origin_x: float = 0.0,
    origin_y: float = 0.0,
) -> nx.MultiDiGraph:
    """Build a clean bidirectional street grid in local metric coordinates.

    The grid has integer block counts ``round(width_m / block_size_m)`` and
    ``round(height_m / block_size_m)`` (so the realized width/height may
    differ slightly from the request; see ``G.graph["width_m"]``).
    Nodes carry ``x``/``y`` attributes in meters, edges carry ``length``
    (meters) and ``geometry`` (shapely :class:`~shapely.geometry.LineString`),
    and every street segment is present in both directions.
    """
    if width_m <= 0 or height_m <= 0:
        raise ValueError("width_m and height_m must be positive")
    if block_size_m <= 0:
        raise ValueError("block_size_m must be positive")

    n_blocks_x = int(round(width_m / block_size_m))
    n_blocks_y = int(round(height_m / block_size_m))
    if n_blocks_x < 1 or n_blocks_y < 1:
        raise ValueError("grid must span at least one block in each direction")

    G = nx.MultiDiGraph()
    G.graph["crs"] = "local_metric"
    G.graph["synthetic"] = True
    G.graph["block_size_m"] = block_size_m
    G.graph["width_m"] = n_blocks_x * block_size_m
    G.graph["height_m"] = n_blocks_y * block_size_m
    G.graph["origin_x"] = float(origin_x)
    G.graph["origin_y"] = float(origin_y)

    node_id = np.arange((n_blocks_x + 1) * (n_blocks_y + 1), dtype=np.int64).reshape(
        n_blocks_y + 1, n_blocks_x + 1
    )

    def _xy(i: int, j: int) -> tuple[float, float]:
        return origin_x + i * block_size_m, origin_y + j * block_size_m

    for j in range(n_blocks_y + 1):
        for i in range(n_blocks_x + 1):
            u = int(node_id[j, i])
            x, y = _xy(i, j)
            G.add_node(u, x=x, y=y)

    def _add_edge_pair(u: int, v: int) -> None:
        x1, y1 = float(G.nodes[u]["x"]), float(G.nodes[u]["y"])
        x2, y2 = float(G.nodes[v]["x"]), float(G.nodes[v]["y"])
        length = float(np.hypot(x2 - x1, y2 - y1))
        G.add_edge(u, v, length=length, geometry=LineString([(x1, y1), (x2, y2)]))
        G.add_edge(v, u, length=length, geometry=LineString([(x2, y2), (x1, y1)]))

    for j in range(n_blocks_y + 1):
        for i in range(n_blocks_x):
            _add_edge_pair(int(node_id[j, i]), int(node_id[j, i + 1]))
    for i in range(n_blocks_x + 1):
        for j in range(n_blocks_y):
            _add_edge_pair(int(node_id[j, i]), int(node_id[j + 1, i]))

    return G


def graph_to_edges_array(G: nx.MultiDiGraph) -> np.ndarray:
    """Return every directed edge as segment endpoints ``[[x1, y1], [x2, y2]]``.

    Returns a float64 array of shape ``(E, 2, 2)`` in meters (local or
    projected coordinates, whatever the node ``x``/``y`` attributes hold).
    Raises ``KeyError`` if nodes lack ``x``/``y`` attributes.
    """
    rows = []
    for u, v, _key, _data in G.edges(keys=True, data=True):
        x1, y1 = float(G.nodes[u]["x"]), float(G.nodes[u]["y"])
        x2, y2 = float(G.nodes[v]["x"]), float(G.nodes[v]["y"])
        rows.append(((x1, y1), (x2, y2)))
    if not rows:
        return np.empty((0, 2, 2), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64).reshape(len(rows), 2, 2)


def _cache_key(place_name: str, center_latlon: Optional[tuple[float, float]], dist_m: Optional[float]) -> str:
    if center_latlon is not None:
        raw = f"point_{center_latlon[0]:.5f}_{center_latlon[1]:.5f}_{dist_m:g}m"
    else:
        raw = place_name
    return re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_") or "place"


def _graphml_safe(G: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """Copy ``G`` keeping only GraphML-serializable (scalar) attributes."""
    H = G.copy()
    ok = (str, int, float, bool, np.integer, np.floating)
    for key in list(H.graph):
        if not isinstance(H.graph[key], ok):
            del H.graph[key]
    for _u, _v, _key, data in H.edges(keys=True, data=True):
        for k in list(data):
            if not isinstance(data[k], ok):
                del data[k]
    for _n, data in H.nodes(data=True):
        for k in list(data):
            if not isinstance(data[k], ok):
                del data[k]
    return H


def _read_graphml_cached(path: Path) -> nx.MultiDiGraph:
    """Read a cached graph back as a ``MultiDiGraph`` with int node keys.

    ``nx.read_graphml`` always yields a plain ``DiGraph`` with string keys and
    folds parallel edges into a single one, so the graphml ``id`` edge
    attribute is restored as the MultiDiGraph edge key.  The WGS84 CRS is
    re-added (GraphML cannot store pyproj objects) so
    ``ox.project_graph`` works on the result.
    """
    raw = nx.read_graphml(path)
    keys = list(raw.nodes)
    if keys and all(isinstance(k, str) and k.isdigit() for k in keys):
        raw = nx.relabel_nodes(raw, {k: int(k) for k in keys})

    G = nx.MultiDiGraph()
    G.graph.update(raw.graph)
    for n, attrs in raw.nodes(data=True):
        G.add_node(n, **attrs)
    if isinstance(raw, nx.MultiDiGraph):
        # parallel edges survive as (u, v, key, data)
        for u, v, key, attrs in raw.edges(keys=True, data=True):
            data = {k: val for k, val in attrs.items() if k != "id"}
            G.add_edge(u, v, key=key, **data)
    else:
        # plain DiGraph: the graphml edge id is stored as an "id" attribute
        for u, v, attrs in raw.edges(data=True):
            key = attrs.get("id", 0)
            if isinstance(key, str) and key.isdigit():
                key = int(key)
            data = {k: val for k, val in attrs.items() if k != "id"}
            G.add_edge(u, v, key=key, **data)
    # GraphML cannot store pyproj objects; restore what ox.project_graph needs.
    G.graph["crs"] = pyproj.CRS.from_epsg(4326)
    return G


def load_osm_walk_network(
    place_name: str = "Yogyakarta, Indonesia",
    dist_m: Optional[float] = None,
    center_latlon: Optional[tuple[float, float]] = None,
    cache_dir: str = "cache",
) -> tuple[nx.MultiDiGraph, dict]:
    """Download (or load from cache) a walkable street network, projected to UTM.

    Parameters
    ----------
    place_name
        Nominatim query used by :func:`osmnx.graph_from_place`.
    dist_m
        Radius in meters; required when ``center_latlon`` is given
        (defaults to 2000 m).
    center_latlon
        Optional ``(lat, lon)`` center; when set the network comes from
        :func:`osmnx.graph_from_point` instead of the place query.
    cache_dir
        Directory for the GraphML cache so repeated runs are instant.
        Note: OSMnx separately caches raw HTTP responses in its own
        `cache_folder` (default `./cache`, relative to the CWD), so a
        second run with no network still works as long as both caches
        are present.

    Returns
    -------
    (G_proj, metadata)
        ``G_proj`` is the UTM-projected walk network (metric ``x``/``y``
        node attributes in meters) and ``metadata`` holds ``crs``
        (pyproj CRS), ``transformer_to_latlon`` (a
        :class:`pyproj.Transformer` for ``(x, y)`` -> ``(lon, lat)``),
        cache bookkeeping and node/edge counts.
    """
    import osmnx as ox  # deferred: keep the synthetic-grid path dependency-light

    if center_latlon is not None and dist_m is None:
        dist_m = 2000.0
    if center_latlon is not None:
        center = (float(center_latlon[0]), float(center_latlon[1]))
    else:
        center = None

    cache_file = Path(cache_dir) / f"walk_network_{_cache_key(place_name, center_latlon, dist_m)}.graphml"

    if cache_file.exists():
        G = _read_graphml_cached(cache_file)
        source = "cache"
    else:
        # keep OSMnx's raw HTTP-response cache (default ./cache) next to our
        # graphml cache, so a later download path stays reproducible offline
        ox.settings.cache_folder = str(cache_file.parent)
        if center is not None:
            G = ox.graph_from_point(center, dist=float(dist_m), network_type="walk")
        else:
            G = ox.graph_from_place(place_name, network_type="walk")
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        nx.write_graphml(_graphml_safe(G), cache_file)
        source = "download"

    G_proj = ox.project_graph(G)
    crs = G_proj.graph.get("crs")
    if crs is None:
        crs = pyproj.CRS.from_epsg(32749)  # UTM 49S (108-114E), Yogyakarta
    transformer = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    G_proj.graph["transformer_to_latlon"] = transformer

    metadata = {
        "crs": crs,
        "transformer_to_latlon": transformer,
        "place_name": None if center is not None else place_name,
        "center_latlon": center,
        "dist_m": dist_m,
        "cache_file": str(cache_file),
        "source": source,
        "n_nodes": G_proj.number_of_nodes(),
        "n_edges": G_proj.number_of_edges(),
    }
    return G_proj, metadata
