"""Strava-style preview PNG, zoomed debug overlay PNG, and GPX 1.1 exporter."""

from __future__ import annotations

from pathlib import Path

import gpxpy
import gpxpy.gpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

from dorado.models import RouteCandidate, TargetText

_STRAVA_ORANGE = "#FC4C02"
_CONNECTOR_PREVIEW = "#E8713A"
_CONNECTOR_DEBUG = "#F59E0B"
_DARK_BG = "#141418"
_GRID_GRAY = "#C8CCD0"
_TARGET_BLUE = "#1E88E5"
_START_GREEN = "#16A34A"
_FINISH_BLACK = "#111111"


def _ensure_parent(out_path: str) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _route_endpoints(candidate: RouteCandidate) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return first and last coordinate across routed digits."""
    start: np.ndarray | None = None
    end: np.ndarray | None = None
    for rd in candidate.routed_digits:
        if rd.coords_m.shape[0] > 0:
            if start is None:
                start = rd.coords_m[0]
            end = rd.coords_m[-1]
    return start, end


def _compute_debug_bounds(
    target: TargetText, candidate: RouteCandidate
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Compute tight zoomed-in (xlim, ylim) around the routed candidate with margin."""
    chunks: list[np.ndarray] = []
    for rd in candidate.routed_digits:
        if rd.coords_m.shape[0] > 0:
            chunks.append(rd.coords_m)
    for conn in candidate.connector_coords_m:
        if conn.shape[0] > 0:
            chunks.append(conn)
    for stroke in target.digit_strokes:
        pts = np.asarray(stroke, dtype=np.float64)
        if pts.ndim == 2 and pts.shape[0] > 0:
            chunks.append(pts)

    if not chunks:
        return (0.0, 1000.0), (0.0, 1000.0)

    all_xy = np.vstack(chunks)
    min_x, min_y = float(np.min(all_xy[:, 0])), float(np.min(all_xy[:, 1]))
    max_x, max_y = float(np.max(all_xy[:, 0])), float(np.max(all_xy[:, 1]))
    span = max(max_x - min_x, max_y - min_y, 1.0)
    margin = max(200.0, 0.25 * span)
    return (min_x - margin, max_x + margin), (min_y - margin, max_y + margin)


def render_strava_preview(candidate: RouteCandidate, out_path: str) -> None:
    """Render a minimal, continuous Strava-style PNG with start/finish markers."""
    path = _ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    fig.patch.set_facecolor(_DARK_BG)
    ax.set_facecolor(_DARK_BG)

    has_connectors = any(c.shape[0] > 0 for c in candidate.connector_coords_m)
    for conn in candidate.connector_coords_m:
        if conn.shape[0] == 0:
            continue
        ax.plot(
            conn[:, 0],
            conn[:, 1],
            color=_CONNECTOR_PREVIEW,
            linewidth=2.0,
            alpha=0.85,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=2,
        )

    prev_end: np.ndarray | None = None
    for rd in candidate.routed_digits:
        coords = rd.coords_m
        if coords.shape[0] == 0:
            continue
        if prev_end is not None and not has_connectors:
            ax.plot(
                [prev_end[0], coords[0, 0]],
                [prev_end[1], coords[0, 1]],
                color=_STRAVA_ORANGE,
                linestyle="--",
                linewidth=1.0,
                alpha=0.25,
                zorder=1,
            )
        ax.plot(
            coords[:, 0],
            coords[:, 1],
            color=_STRAVA_ORANGE,
            linewidth=3.2,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3,
        )
        prev_end = coords[-1]

    start_pt, end_pt = _route_endpoints(candidate)
    if start_pt is not None:
        ax.scatter(
            [start_pt[0]],
            [start_pt[1]],
            s=45,
            color=_START_GREEN,
            edgecolors="white",
            linewidths=0.9,
            zorder=5,
        )
    if end_pt is not None:
        ax.scatter(
            [end_pt[0]],
            [end_pt[1]],
            s=45,
            color=_FINISH_BLACK,
            edgecolors="white",
            linewidths=0.9,
            zorder=5,
        )

    ax.set_aspect("equal", adjustable="datalim")
    ax.autoscale(enable=True, tight=False)
    ax.margins(0.12)
    ax.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(path, facecolor=_DARK_BG, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def render_debug_overlay(
    edges_m: np.ndarray,
    target: TargetText,
    candidate: RouteCandidate,
    out_path: str,
) -> None:
    """Render zoomed-in street network, target strokes, routed digits, connectors, and score."""
    path = _ensure_parent(out_path)
    xlim, ylim = _compute_debug_bounds(target, candidate)

    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    edges = np.asarray(edges_m, dtype=np.float64)
    if edges.ndim == 3 and edges.shape[0] > 0:
        seg_min_x = np.min(edges[:, :, 0], axis=1)
        seg_max_x = np.max(edges[:, :, 0], axis=1)
        seg_min_y = np.min(edges[:, :, 1], axis=1)
        seg_max_y = np.max(edges[:, :, 1], axis=1)
        in_view = (
            (seg_max_x >= xlim[0])
            & (seg_min_x <= xlim[1])
            & (seg_max_y >= ylim[0])
            & (seg_min_y <= ylim[1])
        )
        cropped_edges = edges[in_view]
        if cropped_edges.shape[0] > 0:
            lc = LineCollection(
                cropped_edges, colors=_GRID_GRAY, linewidths=0.6, alpha=0.8, zorder=1
            )
            ax.add_collection(lc)

    for idx, stroke in enumerate(target.digit_strokes):
        pts = np.asarray(stroke, dtype=np.float64)
        if pts.shape[0] == 0:
            continue
        label = "Target" if idx == 0 else None
        ax.plot(
            pts[:, 0],
            pts[:, 1],
            color=_TARGET_BLUE,
            linestyle="--",
            linewidth=1.8,
            label=label,
            zorder=2,
        )

    conn_labeled = False
    for conn in candidate.connector_coords_m:
        if conn.shape[0] == 0:
            continue
        label = "Connector" if not conn_labeled else None
        conn_labeled = True
        ax.plot(
            conn[:, 0],
            conn[:, 1],
            color=_CONNECTOR_DEBUG,
            linewidth=2.0,
            alpha=0.9,
            solid_capstyle="round",
            solid_joinstyle="round",
            label=label,
            zorder=3,
        )

    for idx, rd in enumerate(candidate.routed_digits):
        coords = rd.coords_m
        if coords.shape[0] == 0:
            continue
        label = "Routed" if idx == 0 else None
        ax.plot(
            coords[:, 0],
            coords[:, 1],
            color=_STRAVA_ORANGE,
            linewidth=2.6,
            solid_capstyle="round",
            solid_joinstyle="round",
            label=label,
            zorder=4,
        )

    start_pt, end_pt = _route_endpoints(candidate)
    if start_pt is not None:
        ax.scatter(
            [start_pt[0]],
            [start_pt[1]],
            s=55,
            color=_START_GREEN,
            edgecolors="white",
            linewidths=0.9,
            label="Start",
            zorder=6,
        )
    if end_pt is not None:
        ax.scatter(
            [end_pt[0]],
            [end_pt[1]],
            s=55,
            color=_FINISH_BLACK,
            edgecolors="white",
            linewidths=0.9,
            label="Finish",
            zorder=6,
        )

    s = candidate.score
    dist_km = s.total_distance_m / 1000.0
    ax.set_title(
        f"Score: {s.total_score:.3f} | Cov: {s.coverage:.2f} | Exc: {s.excess:.2f} "
        f"| Dir: {s.direction:.2f} | Worst: {s.worst_digit:.2f} | Dist: {dist_km:.2f} km",
        fontsize=10,
    )
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="best", fontsize=8)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def export_gpx(candidate: RouteCandidate, out_path: str, name: str = "2027") -> None:
    """Export a ``RouteCandidate`` to a valid GPX 1.1 file.

    When ``connector_coords_m`` is populated and included in ``coords_latlon``,
    digits and connectors are interleaved into a single continuous ``<trkseg>``.
    Otherwise, preserves backward-compatible per-digit ``<trkseg>`` export.
    """
    if candidate.coords_latlon is None:
        raise ValueError(
            "candidate.coords_latlon is required to export GPX 1.1 coordinates."
        )

    latlon = np.asarray(candidate.coords_latlon, dtype=np.float64)
    if latlon.ndim != 2 or latlon.shape[1] != 2:
        raise ValueError("candidate.coords_latlon must have shape (L, 2) as [lat, lon].")

    digit_pts = sum(rd.coords_m.shape[0] for rd in candidate.routed_digits)
    conn_pts = sum(c.shape[0] for c in candidate.connector_coords_m)
    has_connectors = conn_pts > 0 and latlon.shape[0] == digit_pts + conn_pts

    if not has_connectors and latlon.shape[0] != digit_pts:
        raise ValueError(
            f"candidate.coords_latlon length ({latlon.shape[0]}) does not match "
            f"routed digit coordinate count ({digit_pts})"
            f"{f' or continuous count ({digit_pts + conn_pts})' if conn_pts > 0 else ''}."
        )

    path = _ensure_parent(out_path)
    gpx = gpxpy.gpx.GPX()
    track = gpxpy.gpx.GPXTrack(name=name)
    gpx.tracks.append(track)

    if has_connectors:
        seg = gpxpy.gpx.GPXTrackSegment()
        offset = 0
        conn_idx = 0
        first_digit = True
        last_pt: tuple[float, float] | None = None

        for rd in candidate.routed_digits:
            n_pts = rd.coords_m.shape[0]
            if n_pts == 0:
                continue
            if not first_digit and conn_idx < len(candidate.connector_coords_m):
                c_n = candidate.connector_coords_m[conn_idx].shape[0]
                conn_idx += 1
                for lat, lon in latlon[offset : offset + c_n]:
                    pt = (float(lat), float(lon))
                    if pt != last_pt:
                        seg.points.append(
                            gpxpy.gpx.GPXTrackPoint(latitude=pt[0], longitude=pt[1])
                        )
                        last_pt = pt
                offset += c_n

            for lat, lon in latlon[offset : offset + n_pts]:
                pt = (float(lat), float(lon))
                if pt != last_pt:
                    seg.points.append(
                        gpxpy.gpx.GPXTrackPoint(latitude=pt[0], longitude=pt[1])
                    )
                    last_pt = pt
            offset += n_pts
            first_digit = False

        if seg.points:
            track.segments.append(seg)
    else:
        offset = 0
        for rd in candidate.routed_digits:
            n_pts = rd.coords_m.shape[0]
            if n_pts == 0:
                continue
            seg = gpxpy.gpx.GPXTrackSegment()
            for lat, lon in latlon[offset : offset + n_pts]:
                seg.points.append(
                    gpxpy.gpx.GPXTrackPoint(latitude=float(lat), longitude=float(lon))
                )
            track.segments.append(seg)
            offset += n_pts

    path.write_text(gpx.to_xml(version="1.1"), encoding="utf-8")
