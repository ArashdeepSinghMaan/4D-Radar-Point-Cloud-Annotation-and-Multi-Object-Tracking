"""Radar dataset on disk: structured annotation format, export and loading.

Layout (matches the project spec):

dataset/
├── sequences/
│   └── sequence_001/
│       ├── radar/000000.npy            # structured array, POINT_DTYPE, sensor frame
│       ├── timestamps.txt
│       └── annotations/
│           ├── 000000.yaml             # frame + object level
│           └── 000000_points.npy       # point level: object_id per point (-1 bg, -2 clutter)
├── calibration/radar.yaml
└── metadata/scenes.json

Object annotations follow the spec example (id, class, position, dimensions, yaw, velocity,
radar block). Positions/yaw/velocity are in the world (odom) frame; the frame block stores
the sensor pose so the box can be expressed in the radar frame as well.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

from .types import CLASSES, EgoState, Frame, GTObject, SensorPose

SCHEMA_VERSION = "1.0"


def _r(x, n=3):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), n)


def object_to_dict(o: GTObject) -> Dict:
    return {"object": {
        "id": int(o.id), "class": o.cls,
        "position": {"x": _r(o.x), "y": _r(o.y), "z": _r(o.z)},
        "dimensions": {"length": _r(o.length), "width": _r(o.width), "height": _r(o.height)},
        "yaw": _r(o.yaw, 4),
        "velocity": {"vx": _r(o.vx), "vy": _r(o.vy)},
        "radar": {"mean_rcs": _r(o.mean_rcs, 2), "mean_radial_velocity": _r(o.mean_radial_velocity),
                  "point_count": int(o.num_points)},
    }}


def dict_to_object(d: Dict) -> GTObject:
    o = d["object"]
    nan = float("nan")
    return GTObject(o["id"], o["class"], o["position"]["x"], o["position"]["y"], o["position"]["z"],
                    o["dimensions"]["length"], o["dimensions"]["width"], o["dimensions"]["height"], o["yaw"],
                    o["velocity"]["vx"], o["velocity"]["vy"], o["radar"]["point_count"],
                    o["radar"]["mean_rcs"] if o["radar"]["mean_rcs"] is not None else nan,
                    o["radar"]["mean_radial_velocity"] if o["radar"]["mean_radial_velocity"] is not None else nan)


def frame_annotation(f: Frame, scene_type: str, weather: str = "clear") -> Dict:
    sp, e = f.sensor, f.ego
    return {
        "schema_version": SCHEMA_VERSION,
        "frame": {
            "index": f.index, "timestamp": round(f.timestamp, 6),
            "sensor_pose": {"x": _r(sp.x), "y": _r(sp.y), "z": _r(sp.z), "yaw": _r(sp.yaw, 5),
                            "vx": _r(sp.vx, 4), "vy": _r(sp.vy, 4)},
            "ego": {"x": _r(e.x), "y": _r(e.y), "yaw": _r(e.yaw, 5), "speed": _r(e.speed, 4),
                    "yaw_rate": _r(e.yaw_rate, 5), "odom_speed": _r(e.odom_speed, 4),
                    "odom_yaw_rate": _r(e.odom_yaw_rate, 5)},
            "number_of_objects": len(f.objects),
            "number_of_points": int(len(f.points)),
            "weather": weather, "scene_type": scene_type,
        },
        "objects": [object_to_dict(o) for o in f.objects],
    }


def export_sequence(frames: List[Frame], root: Path, seq_name: str, scene_type: str) -> Path:
    sdir = Path(root) / "sequences" / seq_name
    (sdir / "radar").mkdir(parents=True, exist_ok=True)
    (sdir / "annotations").mkdir(parents=True, exist_ok=True)
    with open(sdir / "timestamps.txt", "w") as ts:
        for f in frames:
            stem = f"{f.index:06d}"
            np.save(sdir / "radar" / f"{stem}.npy", f.points)
            np.save(sdir / "annotations" / f"{stem}_points.npy", f.point_labels.astype(np.int32))
            with open(sdir / "annotations" / f"{stem}.yaml", "w") as fh:
                yaml.safe_dump(frame_annotation(f, scene_type), fh, sort_keys=False)
            ts.write(f"{f.timestamp:.6f}\n")
    return sdir


def write_calibration(root: Path, sensor_cfg: Dict) -> None:
    (Path(root) / "calibration").mkdir(parents=True, exist_ok=True)
    calib = {
        "frame_id": "radar_front", "parent_frame": "base_link",
        "translation": {"x": sensor_cfg["mount_xyz"][0], "y": sensor_cfg["mount_xyz"][1], "z": sensor_cfg["mount_xyz"][2]},
        "rotation_rpy": [0.0, 0.0, sensor_cfg.get("mount_yaw", 0.0)],
        "frame_rate_hz": sensor_cfg["frame_rate_hz"], "max_range": sensor_cfg["max_range"],
        "fov_azimuth_deg": sensor_cfg["fov_azimuth_deg"], "fov_elevation_deg": sensor_cfg["fov_elevation_deg"],
        "noise": {k: sensor_cfg[k] for k in sensor_cfg if k.startswith("sigma_")},
        "point_fields": ["x", "y", "z", "range", "azimuth", "elevation", "radial_velocity", "rcs", "snr", "timestamp"],
        "conventions": {"radial_velocity": "positive = moving away from the sensor",
                        "azimuth": "atan2(y, x), counter-clockwise positive", "units": "SI, angles in rad, RCS in dBsm, SNR in dB"},
    }
    with open(Path(root) / "calibration" / "radar.yaml", "w") as f:
        yaml.safe_dump(calib, f, sort_keys=False)


def write_metadata(root: Path, scenes: List[Dict]) -> None:
    (Path(root) / "metadata").mkdir(parents=True, exist_ok=True)
    with open(Path(root) / "metadata" / "scenes.json", "w") as f:
        json.dump({"schema_version": SCHEMA_VERSION, "classes": CLASSES, "scenes": scenes}, f, indent=2)


def load_sequence(sdir: Path) -> List[Frame]:
    sdir = Path(sdir)
    frames = []
    for ann_path in sorted((sdir / "annotations").glob("*.yaml")):
        stem = ann_path.stem
        with open(ann_path) as fh:
            ann = yaml.safe_load(fh)
        fr = ann["frame"]
        sp = SensorPose(**fr["sensor_pose"])
        e = fr["ego"]
        ego = EgoState(e["x"], e["y"], e["yaw"], e["speed"], e["yaw_rate"], e["odom_speed"], e["odom_yaw_rate"])
        pts = np.load(sdir / "radar" / f"{stem}.npy")
        lab = np.load(sdir / "annotations" / f"{stem}_points.npy")
        objs = [dict_to_object(o) for o in ann["objects"]]
        frames.append(Frame(fr["index"], fr["timestamp"], pts, lab, objs, ego, sp, {"scenario": fr["scene_type"]}))
    return frames


def export_for_annotator(frames: List[Frame], path: Path, stride: int = 1, max_frames: int = 80) -> None:
    """Compact JSON consumed by tools/annotator/annotator.html (radar frame coordinates)."""
    from .ego_motion import compensate, sensor_velocity_from_odometry
    out = {"schema_version": SCHEMA_VERSION, "classes": CLASSES, "frame_rate_hz": 10.0, "frames": []}
    for f in frames[::stride][:max_frames]:
        sp = f.sensor
        vs = sp.velocity_in_sensor()
        vc = compensate(f.points, vs)
        pts = [[round(float(p["x"]), 2), round(float(p["y"]), 2), round(float(p["z"]), 2),
                round(float(p["radial_velocity"]), 2), round(float(c), 2), round(float(p["rcs"]), 1),
                round(float(p["snr"]), 1), int(l)] for p, c, l in zip(f.points, vc, f.point_labels)]
        objs = []
        for o in f.objects:
            if o.num_points == 0:
                continue
            x, y = sp.to_sensor(np.array([o.x]), np.array([o.y]))
            c, s = np.cos(-sp.yaw), np.sin(-sp.yaw)
            objs.append({"id": o.id, "class": o.cls, "x": round(float(x[0]), 2), "y": round(float(y[0]), 2),
                         "z": round(o.z, 2), "length": round(o.length, 2), "width": round(o.width, 2),
                         "height": round(o.height, 2), "yaw": round(float(o.yaw - sp.yaw), 3),
                         "vx": round(float(c * o.vx - s * o.vy), 2), "vy": round(float(s * o.vx + c * o.vy), 2),
                         "point_count": o.num_points})
        out["frames"].append({"index": f.index, "timestamp": round(f.timestamp, 3),
                              "ego_speed": round(f.ego.speed, 2), "points": pts, "objects": objs})
    with open(path, "w") as fh:
        json.dump(out, fh, separators=(",", ":"))
