"""Point-cloud preprocessing: range / Doppler / RCS / SNR gating and outlier removal."""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.spatial import cKDTree


def gate_mask(points: np.ndarray, cfg: Dict) -> np.ndarray:
    r, vr = points["range"], points["radial_velocity"]
    return ((r >= cfg["min_range"]) & (r <= cfg["max_range"])
            & (vr >= cfg["min_radial_velocity"]) & (vr <= cfg["max_radial_velocity"])
            & (points["rcs"] >= cfg["min_rcs"]) & (points["snr"] >= cfg["min_snr"]))


def radius_outlier_mask(points: np.ndarray, radius: float, min_neighbors: int) -> np.ndarray:
    """Keep points with at least `min_neighbors` other points within `radius` (BEV)."""
    if len(points) == 0 or min_neighbors <= 0:
        return np.ones(len(points), bool)
    xy = np.column_stack([points["x"], points["y"]])
    counts = cKDTree(xy).query_ball_point(xy, r=radius, return_length=True) - 1
    return counts >= min_neighbors


def preprocess(points: np.ndarray, cfg: Dict) -> np.ndarray:
    """Returns indices of the points kept (so labels can follow the points)."""
    idx = np.where(gate_mask(points, cfg))[0]
    keep = radius_outlier_mask(points[idx], cfg["outlier_radius"], cfg["outlier_min_neighbors"])
    return idx[keep]
