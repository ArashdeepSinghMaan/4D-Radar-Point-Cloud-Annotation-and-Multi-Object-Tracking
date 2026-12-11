import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from radar4d.clustering import cluster
from radar4d.config import load_config
from radar4d.dataset import export_sequence, load_sequence
from radar4d.ego_motion import compensate, estimate_sensor_velocity_doppler
from radar4d.evaluation import EvalBox, evaluate_tracking
from radar4d.geometry import bev_iou, cartesian_to_spherical, iou_3d, spherical_to_cartesian
from radar4d.objects import fit_box
from radar4d.simulator import simulate_sequence
from radar4d.tracker import MultiObjectTracker
from radar4d.types import RadarObject, make_points

CFG = load_config()


def _points(x, y, z, vr):
    p = make_points(len(x))
    p["x"], p["y"], p["z"] = x, y, z
    r, az, el = cartesian_to_spherical(np.asarray(x), np.asarray(y), np.asarray(z))
    p["range"], p["azimuth"], p["elevation"], p["radial_velocity"] = r, az, el, vr
    p["rcs"], p["snr"] = 5.0, 20.0
    return p


def test_spherical_roundtrip():
    rng = np.random.default_rng(0)
    x, y, z = rng.uniform(1, 80, 100), rng.uniform(-40, 40, 100), rng.uniform(-2, 3, 100)
    xx, yy, zz = spherical_to_cartesian(*cartesian_to_spherical(x, y, z))
    assert np.allclose([x, y, z], [xx, yy, zz])


def test_iou():
    b = (0, 0, 4, 2, 0.3)
    assert bev_iou(b, b) == pytest.approx(1.0)
    assert bev_iou(b, (10, 0, 4, 2, 0)) == 0.0
    assert bev_iou((0, 0, 2, 2, 0), (1, 0, 2, 2, 0)) == pytest.approx(1 / 3)
    assert iou_3d((0, 0, 1, 2, 2, 2, 0), (0, 0, 2, 2, 2, 2, 0)) == pytest.approx(1 / 3)


def test_doppler_ego_velocity_recovers_truth():
    rng = np.random.default_rng(1)
    n = 80
    az = rng.uniform(-1, 1, n); r = rng.uniform(5, 80, n)
    x, y = r * np.cos(az), r * np.sin(az)
    v_s = np.array([12.0, 0.8])
    vr = -(np.cos(az) * v_s[0] + np.sin(az) * v_s[1]) + rng.normal(0, 0.05, n)
    vr[:15] += rng.uniform(-10, 10, 15)          # moving objects = outliers
    p = _points(x, y, np.zeros(n), vr)
    est, inl = estimate_sensor_velocity_doppler(p, CFG["ego_motion"], rng)
    assert np.linalg.norm(est - v_s) < 0.1
    assert np.abs(compensate(p, est)[inl]).max() < CFG["ego_motion"]["ransac_inlier_threshold"]


def test_doppler_separates_adjacent_objects():
    # a cyclist passing right next to a parked car: same place, different Doppler.
    # Co-located points separate once |dv| > eps / velocity_weight (1.6 / 0.9 = 1.8 m/s).
    x = np.r_[np.full(6, 20.0) + np.linspace(0, 1, 6), np.full(4, 20.5)]
    y = np.r_[np.linspace(0, 1.5, 6), np.full(4, 1.0) + np.linspace(0, 0.3, 4)]
    vr = np.r_[np.zeros(6), np.full(4, 2.5)]
    p = _points(x, y, np.zeros(10), vr)
    labs_v = cluster(p, vr, CFG["clustering"])
    labs_xyz = cluster(p, vr, {**CFG["clustering"], "use_doppler": False})
    assert len(set(labs_v[labs_v >= 0])) == 2
    assert len(set(labs_xyz[labs_xyz >= 0])) == 1


def test_box_completion_moves_centre_away_from_sensor():
    # rear face of a car 30 m ahead, seen head-on: centre must be ~half a length behind the face
    xy = np.column_stack([np.full(5, 30.0), np.linspace(-0.9, 0.9, 5)])
    cx, cy, yaw, l, w = fit_box(xy, 4.5, 1.85)
    assert cx == pytest.approx(32.25, abs=0.05) and abs(cy) < 0.05


def _det(x, y, vr, los):
    return RadarObject(0, 0, np.array([x, y, 0.8]), np.array([x, y, 0.8]), np.array([4.5, 1.8, 1.5]), 0.0,
                       vr, np.asarray(los, float), 10.0, 20.0, 8, 1.0, 0.0, class_probs=None)


def test_tracker_converges_and_keeps_id():
    cfg = CFG["tracker"]
    tr = MultiObjectTracker(cfg, 0.1)
    ids = set()
    for k in range(40):
        x, y = 20 + 1.5 * k, 5 + 0.5 * k    # target at (15, 5) m/s
        los = np.array([x, y]) / np.hypot(x, y)
        out = tr.update([_det(x, y, 15 * los[0] + 5 * los[1], los)], np.zeros(2))
        ids |= {o.id for o in out}
    assert len(ids) == 1
    assert out[0].vx == pytest.approx(15, abs=0.5) and out[0].vy == pytest.approx(5, abs=0.5)


def test_perfect_tracking_scores_one():
    gts, preds = [], []
    for k in range(20):
        g = [EvalBox(1, "Car", k, 0, 0.8, 4, 2, 1.5, 0), EvalBox(2, "Car", k, 5, 0.8, 4, 2, 1.5, 0)]
        gts.append(g); preds.append([EvalBox(b.id + 10, b.cls, b.x, b.y, b.z, b.l, b.w, b.h, b.yaw) for b in g])
    m = evaluate_tracking(preds, gts, [[]] * 20, 2.0)
    assert m["MOTA"] == 1.0 and m["IDF1"] == 1.0 and m["IDSW"] == 0
    assert m["HOTA"] == pytest.approx(1.0)


def test_id_switch_is_counted():
    gts, preds = [], []
    for k in range(10):
        gts.append([EvalBox(1, "Car", k, 0, 0.8, 4, 2, 1.5, 0)])
        preds.append([EvalBox(7 if k < 5 else 8, "Car", k, 0, 0.8, 4, 2, 1.5, 0)])
    m = evaluate_tracking(preds, gts, [[]] * 10, 2.0)
    assert m["IDSW"] == 1 and m["IDF1"] == pytest.approx(0.5)


def test_dataset_roundtrip(tmp_path):
    frames = simulate_sequence("urban", 5, CFG["sensor"], duration=0.5)
    export_sequence(frames, tmp_path, "sequence_x", "urban")
    back = load_sequence(tmp_path / "sequences" / "sequence_x")
    assert len(back) == len(frames)
    assert np.array_equal(back[2].points, frames[2].points)
    assert np.array_equal(back[2].point_labels, frames[2].point_labels)
    assert [o.id for o in back[2].objects] == [o.id for o in frames[2].objects]


def test_simulated_static_points_have_zero_compensated_doppler():
    f = simulate_sequence("highway", 3, CFG["sensor"], duration=8.0)[1]
    vc = compensate(f.points, f.sensor.velocity_in_sensor())
    static = f.point_labels == -1
    # residual is measurement noise only (angle noise * ego speed + Doppler noise)
    assert np.median(np.abs(vc[static])) < 0.3
