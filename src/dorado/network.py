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


def graph_to_edges_with_weights(
    G: nx.MultiDiGraph,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(edges_m, run_multipliers)`` for weighted street-hierarchy routing.

    ``edges_m`` is the same ``(E, 2, 2)`` array as
    :func:`graph_to_edges_array` (same edge order) and ``run_multipliers`` is a
    float64 array of shape ``(E,)`` holding the per-edge ``run_multiplier``
    attribute (set by :func:`apply_highway_weights`; edges without the
    attribute default to ``1.0``).  Multiply ``run_multipliers`` by the
    per-row segment length to obtain ``run_weight``; downstream code (e.g.
    ``funnel.py``) can use it to prefer clean runnable streets over footpaths
    or penalized motorways without changing the backward-compatible
    :func:`graph_to_edges_array` contract.
    """
    edges_m = graph_to_edges_array(G)
    multipliers = np.array(
        [float(data.get("run_multiplier", 1.0)) for _u, _v, _k, data in G.edges(keys=True, data=True)],
        dtype=np.float64,
    )
    if edges_m.shape[0] == 0:
        multipliers = np.empty((0,), dtype=np.float64)
    return edges_m, multipliers


#: Street classes excluded from running (heavily penalized rather than dropped
#: so the graph topology stays connected for the router).
_EXCLUDED_HIGHWAYS = {"motorway", "motorway_link", "trunk", "trunk_link"}
_EXCLUDED_MULTIPLIER = 1e6

#: Highway tag -> run multiplier (``run_weight = length * multiplier``).
_HIGHWAY_MULTIPLIERS: dict[str, float] = {
    # clean runnable streets
    "residential": 1.0,
    "tertiary": 1.0,
    "secondary": 1.0,
    "unclassified": 1.0,
    "living_street": 1.0,
    "primary": 1.3,
    "service": 1.8,
    "track": 1.8,
    # hard-surface foot paths: runnable but penalized
    "footway": 2.2,
    "path": 2.2,
    "pedestrian": 2.2,
    "steps": 2.2,
}


def prune_dead_ends(G: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """Remove cul-de-sac (dead-end) alleys from a *copy* of ``G``.

    A dead-end node has at most one distinct neighbor and total degree
    (in + out) <= 2, i.e. a single bidirectional or one-way stub.  Removal is
    iterative: peeling one stub can turn its neighbor into a new dead end, so
    the walk continues until no such node remains.  The router therefore never
    detours into a gang / dead-end alley.  ``G`` is not modified; the pruned
    copy is returned.
    """
    H = G.copy()

    def _is_dead(n) -> bool:
        neighbors = (set(H.predecessors(n)) | set(H.successors(n))) - {n}
        return len(neighbors) <= 1 and H.in_degree(n) + H.out_degree(n) <= 2

    dead = [n for n in H.nodes if _is_dead(n)]
    if not dead:
        return H
    frontier = set()
    for n in dead:
        frontier.update(H.predecessors(n))
        frontier.update(H.successors(n))
    frontier.difference_update(dead)
    H.remove_nodes_from(dead)
    while frontier:
        newly = [n for n in frontier if _is_dead(n)]
        if not newly:
            break
        next_frontier = set()
        for n in newly:
            next_frontier.update(H.predecessors(n))
            next_frontier.update(H.successors(n))
        next_frontier.difference_update(newly)
        H.remove_nodes_from(newly)
        frontier = next_frontier
    return H


def apply_highway_weights(G: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """Tag every edge of a *copy* of ``G`` with street-hierarchy run weights.

    Each edge receives two attributes:

    - ``run_multiplier`` (float): the class multiplier below, or
      ``1e6`` when the edge is excluded from running (``access == "private"``,
      ``foot == "no"``, or a motorway/trunk-class ``highway``).
    - ``run_weight`` (float): ``length * run_multiplier`` (the edge ``length``
      attribute in meters, or the segment length from the node ``x``/``y``
      attributes when ``length`` is missing).

    Multipliers: ``residential``/``tertiary``/``secondary``/``unclassified``/
    ``living_street`` -> 1.0, ``primary`` -> 1.3, ``service``/``track`` ->
    1.8, ``footway``/``path``/``pedestrian``/``steps`` -> 2.2; edges without
    a recognized ``highway`` tag keep 1.0.  ``G`` is not modified.
    """
    H = G.copy()
    for u, v, key, data in H.edges(keys=True, data=True):
        highway = str(data.get("highway") or "").lower()
        access = str(data.get("access") or "").lower()
        foot = str(data.get("foot") or "").lower()
        if (
            access == "private"
            or foot == "no"
            or highway in _EXCLUDED_HIGHWAYS
        ):
            multiplier = _EXCLUDED_MULTIPLIER
        else:
            multiplier = _HIGHWAY_MULTIPLIERS.get(highway, 1.0)
        length = data.get("length")
        if length is None:
            x1, y1 = float(H.nodes[u]["x"]), float(H.nodes[u]["y"])
            x2, y2 = float(H.nodes[v]["x"]), float(H.nodes[v]["y"])
            length = float(np.hypot(x2 - x1, y2 - y1))
        data["run_multiplier"] = float(multiplier)
        data["run_weight"] = float(multiplier) * float(length)
    return H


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
    clean: bool = True,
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
    clean
        When ``True`` (default) the projected network is passed through
        :func:`prune_dead_ends` and :func:`apply_highway_weights` so the
        router never detours into dead-end alleys and can prefer clean
        runnable streets; set ``False`` for the raw projected graph.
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

    if clean:
        G_proj = prune_dead_ends(G_proj)
        G_proj = apply_highway_weights(G_proj)

    metadata = {
        "crs": crs,
        "transformer_to_latlon": transformer,
        "place_name": None if center is not None else place_name,
        "center_latlon": center,
        "dist_m": dist_m,
        "cache_file": str(cache_file),
        "source": source,
        "clean": bool(clean),
        "n_nodes": G_proj.number_of_nodes(),
        "n_edges": G_proj.number_of_edges(),
    }
    return G_proj, metadata
