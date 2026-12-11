"""Doppler-aware DBSCAN clustering on P_i = [x_i, y_i, z_i, v_r,i]."""
from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.cluster import DBSCAN


def cluster(points: np.ndarray, vr_comp: np.ndarray, cfg: Dict) -> np.ndarray:
    """Returns a cluster label per point (-1 = noise)."""
    if len(points) == 0:
        return np.zeros(0, int)
    feats = [points["x"], points["y"], cfg["z_weight"] * points["z"]]
    if cfg.get("use_doppler", True):
        feats.append(cfg["velocity_weight"] * vr_comp)
    X = np.column_stack(feats)
    return DBSCAN(eps=cfg["eps"], min_samples=cfg["min_samples"]).fit_predict(X)
