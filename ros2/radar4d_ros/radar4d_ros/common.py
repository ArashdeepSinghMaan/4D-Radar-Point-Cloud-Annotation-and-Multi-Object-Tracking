"""Shared helpers: config loading, PointCloud2 <-> structured numpy, TF lookups, message packing.

The radar4d core library must be importable (pip install -e <repo root>).
"""
from __future__ import annotations

import math

import numpy as np
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2 as pc2

from radar4d.config import load_config
from radar4d.types import CLASSES, POINT_DTYPE, SensorPose

RADAR_FIELDS = ["x", "y", "z", "range", "azimuth", "elevation", "radial_velocity", "rcs", "snr"]


def declare_config(node):
    node.declare_parameter("config_file", "")
    path = node.get_parameter("config_file").get_parameter_value().string_value
    return load_config(path or None)


def cloud_to_array(msg: PointCloud2, extra=()) -> np.ndarray:
    names = RADAR_FIELDS + list(extra)
    raw = pc2.read_points(msg, field_names=names, skip_nans=True)
    out = np.zeros(len(raw), dtype=POINT_DTYPE)
    for n in RADAR_FIELDS:
        out[n] = raw[n]
    out["timestamp"] = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
    if extra:
        return out, {e: np.asarray(raw[e]) for e in extra}
    return out


def array_to_cloud(header, pts: np.ndarray, extra: dict | None = None) -> PointCloud2:
    names = list(RADAR_FIELDS) + list((extra or {}).keys())
    fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate(names)]
    cols = [pts[n].astype(np.float32) for n in RADAR_FIELDS] + [np.asarray(v, np.float32) for v in (extra or {}).values()]
    data = np.column_stack(cols) if len(pts) else np.zeros((0, len(names)), np.float32)
    return pc2.create_cloud(header, fields, data.tolist())


def sensor_pose_from_tf(tf_buffer, world_frame, radar_frame, stamp, v_world=(0.0, 0.0)) -> SensorPose | None:
    try:
        t = tf_buffer.lookup_transform(world_frame, radar_frame, stamp)
    except Exception:
        return None
    q = t.transform.rotation
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    tr = t.transform.translation
    return SensorPose(tr.x, tr.y, tr.z, yaw, v_world[0], v_world[1])


def class_name(class_id: int) -> str:
    return CLASSES[class_id] if 0 <= class_id < len(CLASSES) else "Unknown"
