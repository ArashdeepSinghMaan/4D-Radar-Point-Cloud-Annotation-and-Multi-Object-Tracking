"""Glue between the pipeline outputs and the evaluation code."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from .evaluation import EvalBox, evaluate_detections, evaluate_tracking
from .pipeline import RadarPipeline
from .types import CLASSES, Frame


def gt_boxes(frame: Frame, mode: str, max_range: float, dyn_speed: float, min_points: int = 1):
    """Split frame GT into (evaluated, ignored) according to the evaluation mode."""
    ev, ign = [], []
    sx, sy = frame.sensor.x, frame.sensor.y
    for o in frame.objects:
        b = EvalBox(o.id, o.cls, o.x, o.y, o.z, o.length, o.width, o.height, o.yaw, o.vx, o.vy,
                    o.speed > dyn_speed)
        r = np.hypot(o.x - sx, o.y - sy)
        visible = o.num_points >= min_points and r <= max_range
        if mode == "dynamic" and not b.is_dynamic:
            ign.append(b)          # static objects are don't-care in the moving-object benchmark
        elif visible:
            ev.append(b)
        else:
            ign.append(b)
    return ev, ign


def det_boxes(result, mode: str) -> List[EvalBox]:
    out = []
    for d in result.detections:
        if mode == "dynamic" and not d.is_dynamic:
            continue
        out.append(EvalBox(-1, CLASSES[d.class_id], d.position[0], d.position[1], d.position[2],
                           *d.dimensions, d.yaw, is_dynamic=d.is_dynamic, vr=d.radial_velocity,
                           los=tuple(d.los)))
    return out


def track_boxes(result, mode: str) -> List[EvalBox]:
    out = []
    for t in result.tracks:
        if mode == "dynamic" and not t.is_dynamic:
            continue
        out.append(EvalBox(t.id, t.cls, t.x, t.y, t.z, t.length, t.width, t.height, t.yaw, t.vx, t.vy,
                           t.is_dynamic))
    return out


def run_sequence(pipe: RadarPipeline, frames: List[Frame]):
    pipe.reset()
    return [pipe.process(f) for f in frames]


def true_sensor_velocity(frame: Frame) -> np.ndarray:
    return frame.sensor.velocity_in_sensor()


def evaluate_run(seqs: List[List[Frame]], results: List[List], cfg: Dict) -> Dict:
    ev = cfg["evaluation"]
    out = {}
    for mode in ("all", "dynamic"):
        P_det, P_trk, G, I, S = [], [], [], [], []
        for frames, res in zip(seqs, results):
            for f, r in zip(frames, res):
                g, i = gt_boxes(f, mode, ev["eval_max_range"], ev["dynamic_speed"], ev.get("min_points", 1))
                G.append(g); I.append(i)
                P_det.append(det_boxes(r, mode)); P_trk.append(track_boxes(r, mode))
                S.append(np.array([f.sensor.x, f.sensor.y]))
        _uniquify(seqs, G, I, P_trk)
        out[f"detection_{mode}"] = evaluate_detections(P_det, G, I, S, ev["match_distance"])
        out[f"tracking_{mode}"] = evaluate_tracking(P_trk, G, I, ev["match_distance"])
    # ego-motion / Doppler
    errs = []
    for frames, res in zip(seqs, results):
        for f, r in zip(frames, res):
            if r.v_sensor is not None:
                errs.append(np.linalg.norm(r.v_sensor - true_sensor_velocity(f)))
    out["ego_velocity_error_mean"] = float(np.mean(errs)) if errs else float("nan")
    out["ego_velocity_error_p95"] = float(np.percentile(errs, 95)) if errs else float("nan")
    lat = np.array([r.timings_ms["total"] for res in results for r in res])
    out["latency_ms_mean"] = float(lat.mean())
    out["latency_ms_p95"] = float(np.percentile(lat, 95))
    return out


def _uniquify(seqs, G, I, P):
    """Give every sequence its own id space (k-th sequence ids += k * 1e6)."""
    k = 0
    pos = 0
    for frames in seqs:
        for _ in frames:
            for b in G[pos] + I[pos]:
                b.id = b.id + k * 1_000_000
            for b in P[pos]:
                b.id = b.id + k * 1_000_000
            pos += 1
        k += 1
