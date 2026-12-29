"""Strava-style preview PNG, debug overlay PNG, and GPX 1.1 exporter."""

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
_DARK_BG = "#141418"
_GRID_GRAY = "#C8CCD0"
_TARGET_BLUE = "#1E88E5"


def _ensure_parent(out_path: str) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def render_strava_preview(candidate: RouteCandidate, out_path: str) -> None:
    """Render a minimal, route-only Strava-style PNG with no axes or overlays."""
    path = _ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    fig.patch.set_facecolor(_DARK_BG)
    ax.set_facecolor(_DARK_BG)

    prev_end: np.ndarray | None = None
    for rd in candidate.routed_digits:
        coords = rd.coords_m
        if coords.shape[0] == 0:
            continue
        if prev_end is not None:
            ax.plot(
                [prev_end[0], coords[0, 0]],
                [prev_end[1], coords[0, 1]],
                color=_STRAVA_ORANGE,
                linestyle="--",
                linewidth=1.0,
                alpha=0.25,
            )
        ax.plot(
            coords[:, 0],
            coords[:, 1],
            color=_STRAVA_ORANGE,
            linewidth=3.2,
            solid_capstyle="round",
            solid_joinstyle="round",
        )
        prev_end = coords[-1]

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
    """Render street network, target strokes, routed digits, and score metrics."""
    path = _ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    edges = np.asarray(edges_m, dtype=np.float64)
    if edges.ndim == 3 and edges.shape[0] > 0:
        lc = LineCollection(edges, colors=_GRID_GRAY, linewidths=0.6, alpha=0.8, zorder=1)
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
            zorder=3,
        )

    s = candidate.score
    dist_km = s.total_distance_m / 1000.0
    ax.set_title(
        f"Score: {s.total_score:.3f} | Cov: {s.coverage:.2f} | Exc: {s.excess:.2f} "
        f"| Dir: {s.direction:.2f} | Worst: {s.worst_digit:.2f} | Dist: {dist_km:.2f} km",
        fontsize=10,
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.autoscale(enable=True, tight=False)
    ax.margins(0.1)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="best", fontsize=8)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def export_gpx(candidate: RouteCandidate, out_path: str, name: str = "2027") -> None:
    """Export a ``RouteCandidate`` to a valid GPX 1.1 file (one ``<trkseg>`` per digit)."""
    if candidate.coords_latlon is None:
        raise ValueError(
            "candidate.coords_latlon is required to export GPX 1.1 coordinates."
        )

    latlon = np.asarray(candidate.coords_latlon, dtype=np.float64)
    if latlon.ndim != 2 or latlon.shape[1] != 2:
        raise ValueError("candidate.coords_latlon must have shape (L, 2) as [lat, lon].")

    expected_pts = sum(rd.coords_m.shape[0] for rd in candidate.routed_digits)
    if latlon.shape[0] != expected_pts:
        raise ValueError(
            f"candidate.coords_latlon length ({latlon.shape[0]}) does not match "
            f"routed digit coordinate count ({expected_pts})."
        )

    path = _ensure_parent(out_path)
    gpx = gpxpy.gpx.GPX()
    track = gpxpy.gpx.GPXTrack(name=name)
    gpx.tracks.append(track)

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
