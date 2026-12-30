"""Shared data models for the Strava-art text-to-route prototype."""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class DigitStroke:
    """Single-line vector stroke for one character in normalized [0, 1] x [0, 1] space."""

    char: str
    points: np.ndarray  # shape (N, 2), float64 in normalized units (x right, y up)
    variant: str = "blocky"


@dataclass(frozen=True)
class TargetText:
    """Sampled target text in local metric coordinates (meters)."""

    text: str
    digit_strokes: list[np.ndarray]  # per-digit sampled points, each (Mi, 2) in meters
    digit_chars: list[str]
    all_points: np.ndarray  # concatenated (M, 2) in meters
    tangent_vectors: np.ndarray  # unit tangent (M, 2) per sample point
    digit_indices: np.ndarray  # (M,) int index into digit_chars
    digit_corners: list[np.ndarray] = field(default_factory=list)  # per-digit key corners (Ci, 2) in meters


@dataclass(frozen=True)
class PlacementCandidate:
    """A candidate placement (center, digit height, rotation) in metric coordinates."""

    center_x: float
    center_y: float
    digit_height_m: float
    angle_deg: float
    rough_score: float
    distance_score: float = 0.0
    direction_score: float = 0.0


@dataclass(frozen=True)
class RoutedDigit:
    """Routed path for a single digit on the street graph."""

    char: str
    node_ids: list[int]
    coords_m: np.ndarray  # (K, 2) metric coordinates along the street edges
    length_m: float


@dataclass(frozen=True)
class ScoreBreakdown:
    """4-component shape score + distance metrics."""

    coverage: float  # [0, 1], weight 0.35
    excess: float  # [0, 1], weight 0.25 (1.0 = no excess)
    direction: float  # [0, 1], weight 0.15
    worst_digit: float  # [0, 1], weight 0.25
    total_score: float  # weighted sum in [0, 1]
    per_digit_scores: list[float] = field(default_factory=list)
    total_distance_m: float = 0.0
    rejected: bool = False


@dataclass(frozen=True)
class RouteCandidate:
    """Complete routed and scored candidate."""

    placement: PlacementCandidate
    routed_digits: list[RoutedDigit]
    score: ScoreBreakdown
    full_coords_m: np.ndarray  # concatenated route coordinates in meters
    coords_latlon: Optional[np.ndarray] = None  # (L, 2) [lat, lon]
    connector_coords_m: list[np.ndarray] = field(default_factory=list)  # street connectors between digits
