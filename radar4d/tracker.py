"""Multi-object tracker: constant-velocity Kalman filter with a Doppler measurement,
Hungarian data association and an explicit track lifecycle.

State (world / odom frame):   x = [x, y, v_x, v_y]^T
Measurement:                  z = [x, y, v_r]^T,   v_r = u . v  (ego-compensated Doppler)
where u is the measured unit line of sight from the radar to the object. Given u the model
is linear, so this is an exact Kalman update (H depends on the measurement direction).

Lifecycle:  NEW -> TENTATIVE -(min_hits)-> CONFIRMED -(miss)-> LOST -(max_age)-> DELETED
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from .objects import refit_position
from .types import CLASSIFIER_CLASSES, CLASS_DIMS, CLASSES, RadarObject


class TrackState(Enum):
    NEW = 0
    TENTATIVE = 1
    CONFIRMED = 2
    LOST = 3
    DELETED = 4


@dataclass
class Track:
    id: int
    x: np.ndarray
    P: np.ndarray
    state: TrackState = TrackState.NEW
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    class_score: np.ndarray = field(default_factory=lambda: np.zeros(len(CLASSIFIER_CLASSES)))
    rcs: float = 0.0
    vr_ema: float = 0.0
    z: float = 0.8
    det_yaw: float = 0.0
    last_detection: Optional[RadarObject] = None

    @property
    def speed(self) -> float:
        return float(np.hypot(self.x[2], self.x[3]))

    @property
    def cls(self) -> str:
        s = self.class_score.copy()
        s[CLASSIFIER_CLASSES.index("Background")] = 0
        if s.sum() <= 0:
            return "Unknown"
        return CLASSIFIER_CLASSES[int(np.argmax(s))]

    @property
    def confidence(self) -> float:
        tot = self.class_score.sum()
        return float(1 - self.class_score[CLASSIFIER_CLASSES.index("Background")] / tot) if tot > 0 else 1.0


@dataclass
class TrackOutput:
    id: int
    cls: str
    x: float
    y: float
    z: float
    length: float
    width: float
    height: float
    yaw: float
    vx: float
    vy: float
    is_dynamic: bool
    confidence: float
    state: str


class MultiObjectTracker:
    def __init__(self, cfg: Dict, dt: float):
        self.cfg = cfg
        self.dt = dt
        self.tracks: List[Track] = []
        self.next_id = 1
        q = cfg["process_noise_accel"] ** 2
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        self.Q = G @ G.T * q

    # ---- Kalman filter -----------------------------------------------------------------
    def _det_position(self, det: RadarObject, tr: Optional[Track]) -> np.ndarray:
        """Detection box centre; re-fitted with the track heading for established moving tracks."""
        if (tr is None or det.points_xy is None or tr.hits < 3 or tr.speed < 2.0
                or not self.cfg.get("heading_refit", True)):
            return det.position
        L, W, _ = CLASS_DIMS[tr.cls]
        return refit_position(det, float(np.arctan2(tr.x[3], tr.x[2])), L, W)

    def _meas(self, det: RadarObject, sensor_xy: np.ndarray, tr: Optional[Track] = None):
        pos = self._det_position(det, tr)
        rng = float(np.linalg.norm(pos[:2] - sensor_xy))
        sp = self.cfg["meas_sigma_pos"] * (1.0 + rng / 60.0)
        if self.cfg["use_doppler"]:
            ux, uy = det.los
            H = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, ux, uy]], float)
            z = np.array([pos[0], pos[1], det.radial_velocity])
            R = np.diag([sp ** 2, sp ** 2, self.cfg["meas_sigma_vr"] ** 2])
        else:
            H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
            z = pos[:2].copy()
            R = np.diag([sp ** 2, sp ** 2])
        return z, H, R

    def _init_track(self, det: RadarObject, sensor_xy: np.ndarray) -> Track:
        _, _, R = self._meas(det, sensor_xy)
        P = np.zeros((4, 4))
        P[:2, :2] = R[:2, :2]
        if self.cfg["use_doppler"]:
            u = det.los
            t = np.array([-u[1], u[0]])
            v0 = det.radial_velocity * u
            # Doppler pins the velocity along the line of sight; tangential part unknown
            P[2:, 2:] = 0.5 ** 2 * np.outer(u, u) + 8.0 ** 2 * np.outer(t, t)
        else:
            v0 = np.zeros(2)
            P[2:, 2:] = np.eye(2) * 8.0 ** 2
        tr = Track(self.next_id, np.array([det.position[0], det.position[1], v0[0], v0[1]]), P)
        self.next_id += 1
        self._absorb(tr, det)
        return tr

    def _absorb(self, tr: Track, det: RadarObject):
        if det.class_probs is not None:
            tr.class_score += det.class_probs
        a = 0.3 if tr.hits > 1 else 1.0
        tr.rcs = (1 - a) * tr.rcs + a * det.mean_rcs
        tr.vr_ema = (1 - a) * tr.vr_ema + a * det.radial_velocity
        tr.z = det.position[2]
        tr.det_yaw = det.yaw
        tr.last_detection = det

    def predict(self):
        for tr in self.tracks:
            tr.x = self.F @ tr.x
            tr.P = self.F @ tr.P @ self.F.T + self.Q
            tr.age += 1
            tr.time_since_update += 1

    # ---- association -----------------------------------------------------------------
    def _cost_matrix(self, dets: List[RadarObject], sensor_xy):
        nT, nD = len(self.tracks), len(dets)
        C = np.full((nT, nD), 1e6)
        cfg = self.cfg
        for j, d in enumerate(dets):
            for i, tr in enumerate(self.tracks):
                z, H, R = self._meas(d, sensor_xy, tr)
                dp = z[:2] - tr.x[:2]
                if np.hypot(*dp) > cfg["max_match_distance"] + 0.5 * np.sqrt(np.trace(tr.P[:2, :2])):
                    continue
                y = z - H @ tr.x
                S = H @ tr.P @ H.T + R
                Sinv = np.linalg.inv(S)
                d2_pos = float(dp @ np.linalg.inv(S[:2, :2]) @ dp)
                d2 = float(y @ Sinv @ y)
                if d2 > cfg["gate_chi2"]:
                    continue
                d2_vel = max(d2 - d2_pos, 0.0)
                c = cfg["w_position"] * d2_pos + cfg["w_velocity"] * d2_vel + cfg["w_rcs"] * abs(tr.rcs - d.mean_rcs)
                if tr.state in (TrackState.NEW, TrackState.TENTATIVE):
                    c += 1.0     # prefer established tracks
                C[i, j] = c
        return C

    def update(self, dets: List[RadarObject], sensor_xy: np.ndarray) -> List[TrackOutput]:
        cfg = self.cfg
        self.predict()
        matched_t, matched_d = set(), set()
        if self.tracks and dets:
            C = self._cost_matrix(dets, sensor_xy)
            rows, cols = linear_sum_assignment(C)
            for i, j in zip(rows, cols):
                if C[i, j] >= 1e6:
                    continue
                tr, d = self.tracks[i], dets[j]
                z, H, R = self._meas(d, sensor_xy, tr)
                S = H @ tr.P @ H.T + R
                K = tr.P @ H.T @ np.linalg.inv(S)
                tr.x = tr.x + K @ (z - H @ tr.x)
                tr.P = (np.eye(4) - K @ H) @ tr.P
                tr.hits += 1
                tr.time_since_update = 0
                self._absorb(tr, d)
                matched_t.add(i); matched_d.add(j)
        # lifecycle
        for i, tr in enumerate(self.tracks):
            if i in matched_t:
                if tr.hits >= cfg["min_hits"]:
                    tr.state = TrackState.CONFIRMED
                else:
                    tr.state = TrackState.TENTATIVE
            else:
                if tr.state in (TrackState.NEW, TrackState.TENTATIVE):
                    if tr.time_since_update > cfg["max_tentative_misses"]:
                        tr.state = TrackState.DELETED
                elif tr.time_since_update > cfg["max_age"]:
                    tr.state = TrackState.DELETED
                else:
                    tr.state = TrackState.LOST
        self.tracks = [t for t in self.tracks if t.state != TrackState.DELETED]
        # births: skip fragments that fall inside an existing track's footprint
        for j, d in enumerate(dets):
            if j in matched_d:
                continue
            absorbed = False
            for tr in self.tracks:
                if tr.time_since_update == 0 and tr.hits >= 2:
                    L = CLASS_DIMS[tr.cls][0]
                    if np.hypot(*(d.position[:2] - tr.x[:2])) < 0.5 * L + 1.0:
                        absorbed = True
                        break
            if not absorbed:
                self.tracks.append(self._init_track(d, sensor_xy))
        return self.outputs()

    def outputs(self) -> List[TrackOutput]:
        out = []
        for tr in self.tracks:
            if tr.state not in (TrackState.CONFIRMED, TrackState.LOST):
                continue
            if tr.time_since_update > self.cfg["output_coast_frames"]:
                continue
            cls = tr.cls
            L, W, H = CLASS_DIMS[cls]
            yaw = float(np.arctan2(tr.x[3], tr.x[2])) if tr.speed > 1.0 else tr.det_yaw
            dyn = tr.speed > self.cfg["track_dynamic_speed"] or abs(tr.vr_ema) > 0.5
            out.append(TrackOutput(tr.id, cls, float(tr.x[0]), float(tr.x[1]), H / 2, L, W, H, yaw,
                                   float(tr.x[2]), float(tr.x[3]), bool(dyn), tr.confidence, tr.state.name))
        return out
