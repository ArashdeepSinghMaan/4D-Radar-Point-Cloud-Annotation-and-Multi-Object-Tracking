"""Ego-motion estimation and Doppler compensation.

For a stationary scatterer seen along the unit line of sight u (sensor frame), the measured
radial velocity is  v_r = -u . v_s  where v_s is the sensor's own velocity. Because most
radar returns come from the static world, v_s can be estimated from a single scan with
RANSAC + least squares, without any odometry. The ego-compensated radial velocity

    v_r,comp = v_r + u . v_s

is the target's *ground* velocity projected on the line of sight: ~0 for anything static.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from .types import EgoState


def line_of_sight(points: np.ndarray) -> np.ndarray:
    """Unit vectors (N, 3) in the sensor frame."""
    ce = np.cos(points["elevation"])
    return np.column_stack([ce * np.cos(points["azimuth"]), ce * np.sin(points["azimuth"]),
                            np.sin(points["elevation"])])


def estimate_sensor_velocity_doppler(points: np.ndarray, cfg: Dict,
                                     rng: Optional[np.random.Generator] = None,
                                     prior: Optional[np.ndarray] = None
                                     ) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """RANSAC fit of the 2D sensor velocity (sensor frame) from one radar scan.

    Returns (v_s or None, inlier mask). Elevation enters through the line of sight;
    vertical ego velocity is assumed zero.

    If `prior` (e.g. wheel odometry) is given, hypotheses further than `prior_gate` m/s
    from it are rejected. Without a prior the largest consensus set wins, which fails when
    most returns come from traffic moving with the ego vehicle (dense highway): that
    traffic then looks "static".
    """
    rng = rng or np.random.default_rng(0)
    n = len(points)
    inl = np.zeros(n, bool)
    if n < cfg["min_inliers"]:
        return None, inl
    U = line_of_sight(points)[:, :2]
    b = -points["radial_velocity"].astype(float)
    thr = cfg["ransac_inlier_threshold"]
    best, best_count = None, -1
    for _ in range(cfg["ransac_iterations"]):
        i, j = rng.choice(n, 2, replace=False)
        A = U[[i, j]]
        if abs(np.linalg.det(A)) < 1e-3:
            continue
        v = np.linalg.solve(A, b[[i, j]])
        if prior is not None and np.linalg.norm(v - prior) > cfg.get("prior_gate", 1.5):
            continue
        cnt = int(np.sum(np.abs(U @ v - b) < thr))
        if cnt > best_count:
            best, best_count = v, cnt
    # the prior itself (or v = 0 for a standing vehicle when no prior) is always a candidate
    v0 = prior if prior is not None else np.zeros(2)
    cnt0 = int(np.sum(np.abs(U @ v0 - b) < thr))
    if cnt0 > best_count:
        best, best_count = v0.copy(), cnt0
    if best is None or best_count < cfg["min_inliers"]:
        return None, inl
    inl = np.abs(U @ best - b) < thr
    v, *_ = np.linalg.lstsq(U[inl], b[inl], rcond=None)
    inl = np.abs(U @ v - b) < thr
    return v, inl


def sensor_velocity_from_odometry(ego: EgoState, mount_xyz, mount_yaw: float = 0.0) -> np.ndarray:
    """Sensor velocity in the sensor frame from wheel odometry (speed, yaw rate)."""
    mx, my = mount_xyz[0], mount_xyz[1]
    v_base = np.array([ego.odom_speed - ego.odom_yaw_rate * my, ego.odom_yaw_rate * mx])
    c, s = np.cos(mount_yaw), np.sin(mount_yaw)
    return np.array([c * v_base[0] + s * v_base[1], -s * v_base[0] + c * v_base[1]])


def compensate(points: np.ndarray, v_sensor: Optional[np.ndarray]) -> np.ndarray:
    """Ego-compensated radial velocity per point."""
    if v_sensor is None:
        return points["radial_velocity"].astype(float).copy()
    U = line_of_sight(points)[:, :2]
    return points["radial_velocity"] + U @ v_sensor
