"""End-to-end radar perception pipeline (framework independent; wrapped by the ROS 2 nodes)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .clustering import cluster
from .ego_motion import compensate, estimate_sensor_velocity_doppler, sensor_velocity_from_odometry
from .objects import ObjectClassifier, build_objects, cluster_features, cluster_gt_label
from .preprocessing import preprocess
from .tracker import MultiObjectTracker, TrackOutput
from .types import CLASSIFIER_CLASSES, Frame, RadarObject


@dataclass
class FrameResult:
    kept: np.ndarray                 # indices of points surviving preprocessing
    vr_comp: np.ndarray              # compensated Doppler of kept points
    cluster_labels: np.ndarray       # per kept point
    v_sensor: Optional[np.ndarray]   # estimated sensor velocity (sensor frame)
    static_inliers: np.ndarray       # per kept point (Doppler-RANSAC inliers)
    detections: List[RadarObject]    # after background rejection
    all_objects: List[RadarObject]   # before background rejection
    tracks: List[TrackOutput]
    timings_ms: Dict[str, float] = field(default_factory=dict)


class RadarPipeline:
    def __init__(self, cfg: Dict, classifier: Optional[ObjectClassifier] = None, seed: int = 0):
        self.cfg = cfg
        self.classifier = classifier
        self.rng = np.random.default_rng(seed)
        self.tracker = MultiObjectTracker(cfg["tracker"], 1.0 / cfg["sensor"]["frame_rate_hz"])

    def reset(self):
        self.tracker = MultiObjectTracker(self.cfg["tracker"], 1.0 / self.cfg["sensor"]["frame_rate_hz"])

    def front_end(self, frame: Frame):
        """Preprocessing, ego-motion, clustering, object extraction (no tracking)."""
        cfg = self.cfg
        tm = {}
        t0 = time.perf_counter()
        kept = preprocess(frame.points, cfg["preprocessing"])
        pts = frame.points[kept]
        t1 = time.perf_counter(); tm["preprocess"] = (t1 - t0) * 1e3

        src = cfg["ego_motion"]["source"]
        v_s, inl = None, np.zeros(len(pts), bool)
        v_odom = sensor_velocity_from_odometry(frame.ego, cfg["sensor"]["mount_xyz"], cfg["sensor"].get("mount_yaw", 0.0))
        if src in ("doppler", "doppler_only"):
            prior = v_odom if src == "doppler" else None
            v_s, inl = estimate_sensor_velocity_doppler(pts, cfg["ego_motion"], self.rng, prior)
            if v_s is None:   # fall back to odometry
                v_s = v_odom
        elif src == "odometry":
            v_s = v_odom
        vr_comp = compensate(pts, v_s)
        if src not in ("doppler", "doppler_only"):
            inl = np.abs(vr_comp) < cfg["ego_motion"]["ransac_inlier_threshold"]
        t2 = time.perf_counter(); tm["ego_motion"] = (t2 - t1) * 1e3

        labels = cluster(pts, vr_comp, cfg["clustering"])
        t3 = time.perf_counter(); tm["clustering"] = (t3 - t2) * 1e3

        objs = build_objects(pts, vr_comp, labels, frame.sensor, frame.timestamp, cfg["objects"],
                             cfg["ego_motion"]["static_threshold"], self.classifier, index_map=kept)
        bg = CLASSIFIER_CLASSES.index("Background")
        thr = cfg["objects"]["background_reject_prob"]
        dets = [o for o in objs if o.class_probs is None or o.class_probs[bg] < thr]
        t4 = time.perf_counter(); tm["objects"] = (t4 - t3) * 1e3
        return kept, vr_comp, labels, v_s, inl, objs, dets, tm

    def process(self, frame: Frame) -> FrameResult:
        kept, vr_comp, labels, v_s, inl, objs, dets, tm = self.front_end(frame)
        t0 = time.perf_counter()
        tracks = self.tracker.update(dets, np.array([frame.sensor.x, frame.sensor.y]))
        tm["tracking"] = (time.perf_counter() - t0) * 1e3
        tm["total"] = sum(tm.values())
        return FrameResult(kept, vr_comp, labels, v_s, inl, dets, objs, tracks, tm)


def classifier_training_set(sequences: List[List[Frame]], cfg: Dict):
    """Cluster every annotated frame and label clusters from point-level annotations."""
    pipe = RadarPipeline(cfg, classifier=None)
    X, y = [], []
    for frames in sequences:
        for f in frames:
            kept, vr_comp, labels, *_ = pipe.front_end(f)
            gt_cls = {o.id: o.cls for o in f.objects}
            pl = f.point_labels[kept]
            for cid in np.unique(labels):
                if cid < 0:
                    continue
                m = labels == cid
                X.append(cluster_features(f.points[kept][m], vr_comp[m], cfg["ego_motion"]["static_threshold"]))
                y.append(cluster_gt_label(pl[m], gt_cls)[1])
    return np.array(X), y
