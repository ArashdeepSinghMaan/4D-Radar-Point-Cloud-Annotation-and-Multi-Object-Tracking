"""Core data types: radar point clouds, object candidates, frames."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

CLASSES: List[str] = [
    "Car", "Truck", "Bus", "Motorcycle", "Bicycle", "Pedestrian", "StaticObject", "Unknown",
]
# Classifier label set = annotation classes + Background (clutter, guard-rails, ghosts ...)
CLASSIFIER_CLASSES: List[str] = CLASSES[:-1] + ["Background"]
CLASS_TO_ID: Dict[str, int] = {c: i for i, c in enumerate(CLASSES)}

# Point-level label conventions
LABEL_BACKGROUND = -1   # real but un-annotated static environment (guard-rail, facade, vegetation)
LABEL_CLUTTER = -2      # false alarms and multipath ghosts

POINT_DTYPE = np.dtype([
    ("x", "f4"), ("y", "f4"), ("z", "f4"),
    ("range", "f4"), ("azimuth", "f4"), ("elevation", "f4"),
    ("radial_velocity", "f4"), ("rcs", "f4"), ("snr", "f4"),
    ("timestamp", "f8"),
])

# Size priors (length, width, height) used for box completion when a class is known.
CLASS_DIMS: Dict[str, tuple] = {
    "Car": (4.5, 1.85, 1.55),
    "Truck": (8.5, 2.5, 3.2),
    "Bus": (12.0, 2.55, 3.2),
    "Motorcycle": (2.1, 0.8, 1.4),
    "Bicycle": (1.8, 0.6, 1.7),
    "Pedestrian": (0.6, 0.6, 1.75),
    "StaticObject": (0.4, 0.4, 2.5),
    "Unknown": (2.0, 1.0, 1.5),
    "Background": (1.0, 1.0, 1.0),
}


def make_points(n: int) -> np.ndarray:
    return np.zeros(n, dtype=POINT_DTYPE)


@dataclass
class EgoState:
    """Pose of base_link in the world (odom) frame plus its motion."""
    x: float
    y: float
    yaw: float
    speed: float
    yaw_rate: float
    # Noisy odometry measurement of (speed, yaw_rate)
    odom_speed: float = 0.0
    odom_yaw_rate: float = 0.0


@dataclass
class SensorPose:
    """Radar pose in the world frame and its velocity (world frame)."""
    x: float
    y: float
    z: float
    yaw: float
    vx: float
    vy: float

    def to_world(self, xs: np.ndarray, ys: np.ndarray):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return self.x + c * xs - s * ys, self.y + s * xs + c * ys

    def to_sensor(self, xw: np.ndarray, yw: np.ndarray):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        dx, dy = xw - self.x, yw - self.y
        return c * dx + s * dy, -s * dx + c * dy

    def velocity_in_sensor(self):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([c * self.vx + s * self.vy, -s * self.vx + c * self.vy])


@dataclass
class GTObject:
    """Object-level ground truth / annotation (world frame)."""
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
    num_points: int = 0
    mean_rcs: float = float("nan")
    mean_radial_velocity: float = float("nan")

    @property
    def speed(self) -> float:
        return float(np.hypot(self.vx, self.vy))


@dataclass
class Frame:
    index: int
    timestamp: float
    points: np.ndarray                 # POINT_DTYPE, sensor frame
    point_labels: np.ndarray           # object id per point (or LABEL_*)
    objects: List[GTObject]
    ego: EgoState
    sensor: SensorPose
    meta: Dict = field(default_factory=dict)


@dataclass
class RadarObject:
    """A clustered object candidate (mirrors the C++ struct in the spec)."""
    id: int
    class_id: int
    position: np.ndarray               # world frame (x, y, z), box-completed
    centroid: np.ndarray               # world frame raw point centroid
    dimensions: np.ndarray             # (l, w, h)
    yaw: float
    radial_velocity: float             # ego-compensated mean radial velocity
    los: np.ndarray                    # unit line of sight (world frame, 2D) sensor -> object
    mean_rcs: float
    mean_snr: float
    point_count: int
    confidence: float
    timestamp: float
    is_dynamic: bool = False
    class_probs: Optional[np.ndarray] = None
    features: Optional[np.ndarray] = None
    point_indices: Optional[np.ndarray] = None
    points_xy: Optional[np.ndarray] = None    # member points (sensor frame) for box re-fitting
    sensor_pose: Optional["SensorPose"] = None
