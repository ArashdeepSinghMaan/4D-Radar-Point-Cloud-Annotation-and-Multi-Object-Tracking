"""Cluster -> object candidate: features, classification, box completion, static/dynamic."""
from __future__ import annotations

import pickle
from typing import Dict, List, Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .types import (CLASSIFIER_CLASSES, CLASS_DIMS, CLASS_TO_ID, LABEL_BACKGROUND, LABEL_CLUTTER,
                    RadarObject, SensorPose)

FEATURE_NAMES = [
    "n_points", "range_norm_count", "range", "extent_major", "extent_minor", "extent_z", "z_mean",
    "rcs_mean", "rcs_max", "rcs_min", "rcs_std", "vr_mean", "vr_abs_mean", "vr_std", "vr_span",
    "snr_mean", "static_fraction",
]


def cluster_features(pts: np.ndarray, vr_comp: np.ndarray, static_thr: float) -> np.ndarray:
    n = len(pts)
    xy = np.column_stack([pts["x"], pts["y"]])
    rng = float(np.mean(pts["range"]))
    if n >= 2:
        c = xy - xy.mean(0)
        _, vecs = np.linalg.eigh(c.T @ c + 1e-9 * np.eye(2))
        proj = c @ vecs
        ext_minor, ext_major = np.ptp(proj[:, 0]), np.ptp(proj[:, 1])
    else:
        ext_minor = ext_major = 0.0
    rcs = pts["rcs"]
    return np.array([
        n, n * rng / 25.0, rng, ext_major, ext_minor, np.ptp(pts["z"]), float(np.mean(pts["z"])),
        rcs.mean(), rcs.max(), rcs.min(), rcs.std(), vr_comp.mean(), np.abs(vr_comp).mean(),
        vr_comp.std(), np.ptp(vr_comp), pts["snr"].mean(), float(np.mean(np.abs(vr_comp) < static_thr)),
    ], dtype=float)


def cluster_gt_label(point_labels: np.ndarray, gt_class_by_id: Dict[int, str]) -> tuple:
    """Majority-vote ground-truth (object id, class) for a cluster; Background if no object wins."""
    ids, counts = np.unique(point_labels, return_counts=True)
    best = ids[np.argmax(counts)]
    if best in (LABEL_BACKGROUND, LABEL_CLUTTER) or best not in gt_class_by_id:
        return -1, "Background"
    return int(best), gt_class_by_id[int(best)]


class ObjectClassifier:
    """Random forest over hand-crafted cluster features (trained on the annotated split)."""

    def __init__(self, model: Optional[RandomForestClassifier] = None):
        self.model = model

    def fit(self, X: np.ndarray, y: List[str], seed: int = 0) -> "ObjectClassifier":
        self.model = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=2,
                                            class_weight="balanced_subsample", random_state=seed)
        self.model.fit(X, y)
        self.model.n_jobs = 1          # per-frame inference: thread start-up costs more than it saves
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probabilities in CLASSIFIER_CLASSES order."""
        out = np.zeros((len(X), len(CLASSIFIER_CLASSES)))
        if len(X) == 0:
            return out
        p = self.model.predict_proba(X)
        for j, c in enumerate(self.model.classes_):
            out[:, CLASSIFIER_CLASSES.index(c)] = p[:, j]
        return out

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            return cls(pickle.load(f))


def _lshape_yaw(xy: np.ndarray, step_deg: float = 3.0) -> float:
    """Orientation (mod 90 deg) maximising the closeness criterion of Zhang et al. (2017)."""
    best, best_score = 0.0, -1.0
    for th in np.deg2rad(np.arange(0.0, 90.0, step_deg)):
        e1 = np.array([np.cos(th), np.sin(th)]); e2 = np.array([-e1[1], e1[0]])
        c1, c2 = xy @ e1, xy @ e2
        d1 = np.minimum(c1 - c1.min(), c1.max() - c1)
        d2 = np.minimum(c2 - c2.min(), c2.max() - c2)
        score = np.sum(1.0 / np.maximum(np.minimum(d1, d2), 0.05))
        if score > best_score:
            best, best_score = th, score
    return best


def _complete_axis(proj: np.ndarray, s: float, dim: float) -> tuple:
    """Box centre along one axis given point projections and the sensor projection.
    Points lie on the sensor-facing surface, so the box extends *away* from the sensor."""
    lo, hi = proj.min(), proj.max()
    d = max(dim, hi - lo)
    if s <= lo:
        return lo + d / 2, d
    if s >= hi:
        return hi - d / 2, d
    return (lo + hi) / 2, d


def refit_position(det: RadarObject, yaw_world: float, length: float, width: float) -> np.ndarray:
    """Box centre (world) for a detection when the heading is known (e.g. from a track)."""
    sp = det.sensor_pose
    yaw_s = yaw_world - sp.yaw
    e1 = np.array([np.cos(yaw_s), np.sin(yaw_s)]); e2 = np.array([-e1[1], e1[0]])
    c1, _ = _complete_axis(det.points_xy @ e1, 0.0, length)
    c2, _ = _complete_axis(det.points_xy @ e2, 0.0, width)
    ctr = c1 * e1 + c2 * e2
    wx, wy = sp.to_world(np.array([ctr[0]]), np.array([ctr[1]]))
    return np.array([wx[0], wy[0], det.position[2]])


def fit_box(xy: np.ndarray, length: float, width: float, ego_aligned_prior: float = 0.3) -> tuple:
    """Visible-surface box completion in the sensor frame.

    Returns (cx, cy, yaw, l, w). Candidate headings: L-shape fit (and +90 deg) for well-observed
    clusters, plus the ego-aligned heading (traffic is mostly parallel to the ego vehicle).
    The candidate whose observed extents best fit the class size prior wins.
    """
    cands = [0.0]
    ext = np.ptp(xy, axis=0) if len(xy) > 1 else np.zeros(2)
    if len(xy) >= 3 and np.hypot(*ext) > 1.0:
        th = _lshape_yaw(xy)
        cands += [th, th + np.pi / 2]
    best = None
    for yaw in cands:
        e1 = np.array([np.cos(yaw), np.sin(yaw)]); e2 = np.array([-e1[1], e1[0]])
        p1, p2 = xy @ e1, xy @ e2
        cost = max(0.0, np.ptp(p1) - length) + max(0.0, np.ptp(p2) - width)
        dev = abs(((yaw + np.pi / 2) % np.pi) - np.pi / 2)
        cost += ego_aligned_prior * dev
        if best is None or cost < best[0]:
            c1, l = _complete_axis(p1, 0.0, length)
            c2, w = _complete_axis(p2, 0.0, width)
            ctr = c1 * e1 + c2 * e2
            best = (cost, (float(ctr[0]), float(ctr[1]), float(yaw), float(l), float(w)))
    return best[1]


def build_objects(points: np.ndarray, vr_comp: np.ndarray, labels: np.ndarray, sensor: SensorPose,
                  timestamp: float, cfg_obj: Dict, static_thr: float,
                  classifier: Optional[ObjectClassifier] = None,
                  index_map: Optional[np.ndarray] = None) -> List[RadarObject]:
    objs: List[RadarObject] = []
    cluster_ids = [c for c in np.unique(labels) if c >= 0]
    if not cluster_ids:
        return objs
    feats = []
    members = []
    for cid in cluster_ids:
        m = np.where(labels == cid)[0]
        members.append(m)
        feats.append(cluster_features(points[m], vr_comp[m], static_thr))
    feats = np.array(feats)
    probs = classifier.predict_proba(feats) if classifier is not None else None
    bg = CLASSIFIER_CLASSES.index("Background")
    for k, m in enumerate(members):
        p = points[m]
        cx, cy, cz = float(p["x"].mean()), float(p["y"].mean()), float(p["z"].mean())
        los_angle_s = np.arctan2(cy, cx)
        if probs is not None:
            pr = probs[k]
            fg = pr.copy(); fg[bg] = 0
            cls = CLASSIFIER_CLASSES[int(np.argmax(fg))]
            conf = 1.0 - pr[bg]
        else:
            pr, cls, conf = None, "Unknown", 1.0
        L, W, H = CLASS_DIMS[cls]
        f = feats[k]
        bx, by, yaw_s, L, W = fit_box(np.column_stack([p["x"], p["y"]]).astype(float), L, W)
        wx, wy = sensor.to_world(np.array([bx]), np.array([by]))
        rx, ry = sensor.to_world(np.array([cx]), np.array([cy]))
        los_w = np.array([np.cos(los_angle_s + sensor.yaw), np.sin(los_angle_s + sensor.yaw)])
        vr_mean = float(np.mean(vr_comp[m]))
        objs.append(RadarObject(
            id=k, class_id=CLASS_TO_ID.get(cls, CLASS_TO_ID["Unknown"]),
            position=np.array([wx[0], wy[0], H / 2.0]), centroid=np.array([rx[0], ry[0], cz + sensor.z]),
            dimensions=np.array([L, W, H]), yaw=float(yaw_s + sensor.yaw), radial_velocity=vr_mean,
            los=los_w, mean_rcs=float(p["rcs"].mean()), mean_snr=float(p["snr"].mean()),
            point_count=len(m), confidence=float(conf), timestamp=timestamp,
            is_dynamic=abs(vr_mean) > cfg_obj["dynamic_threshold"], class_probs=pr, features=f,
            point_indices=(index_map[m] if index_map is not None else m),
            points_xy=np.column_stack([p["x"], p["y"]]).astype(float), sensor_pose=sensor))
    return objs
