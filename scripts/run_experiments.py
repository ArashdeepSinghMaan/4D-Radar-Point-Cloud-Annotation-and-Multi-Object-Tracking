#!/usr/bin/env python3
"""Train the cluster classifier, run the full pipeline + ablations on the test split,
and write every number that appears in RESULTS.md to results/.

Protocol
  train (9 seq): classifier training (cluster labels from point-level annotations)
  val   (3 seq): used during development to pick parameters
  test  (9 seq): reported numbers only; never used for tuning
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from radar4d.config import apply_overrides, load_config  # noqa: E402
from radar4d.dataset import load_sequence  # noqa: E402
from radar4d.experiment import evaluate_run, gt_boxes, run_sequence  # noqa: E402
from radar4d.objects import FEATURE_NAMES, ObjectClassifier, cluster_gt_label  # noqa: E402
from radar4d.pipeline import RadarPipeline, classifier_training_set  # noqa: E402
from radar4d.types import CLASSIFIER_CLASSES  # noqa: E402

ABLATIONS = [
    # name, overrides, retrain classifier?
    ("full pipeline", {}, False),
    ("DBSCAN without Doppler (x,y,z only)", {"clustering.use_doppler": False}, True),
    ("no ego-motion compensation", {"ego_motion.source": "none"}, True),
    ("ego velocity from odometry only", {"ego_motion.source": "odometry"}, True),
    ("ego velocity from Doppler only (no odometry prior)", {"ego_motion.source": "doppler_only"}, True),
    ("tracker without Doppler measurement", {"tracker.use_doppler": False}, False),
    ("tracker with heading re-fit of boxes", {"tracker.heading_refit": True}, False),
    ("no classifier (no background rejection)", {"__no_classifier__": True}, False),
    ("min_hits = 1 (no confirmation delay)", {"tracker.min_hits": 1}, False),
]


def summarise(m):
    out = {}
    for mode in ("all", "dynamic"):
        d, t = m[f"detection_{mode}"], m[f"tracking_{mode}"]
        out[mode] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in
                     {**{f"det_{k}": d[k] for k in ("precision", "recall", "F1")},
                      **{k: t[k] for k in ("MOTA", "MOTP_m", "IDF1", "HOTA", "DetA", "AssA", "IDSW", "Frag",
                                           "velocity_MAE", "static_dynamic_accuracy")}}.items()}
    out["ego_velocity_error_mean"] = round(m["ego_velocity_error_mean"], 4)
    out["latency_ms_mean"] = round(m["latency_ms_mean"], 2)
    return out


def load_split(root: Path, split: str):
    meta = json.load(open(root / "metadata" / "scenes.json"))
    names = [s for s in meta["scenes"] if s["split"] == split]
    return [load_sequence(root / "sequences" / s["sequence"]) for s in names], names


def train_classifier(train, cfg):
    X, y = classifier_training_set(train, cfg)
    return ObjectClassifier().fit(X, y), X, y


def range_binned_recall(test, results, cfg, bins=(0, 25, 50, 75, 100)):
    """Detection and tracking recall per range bin (all classes)."""
    from radar4d.evaluation import _dist_matrix
    from radar4d.experiment import det_boxes, track_boxes
    from scipy.optimize import linear_sum_assignment
    thr = cfg["evaluation"]["match_distance"]
    stats = {k: defaultdict(lambda: [0, 0]) for k in ("detection", "tracking")}
    for frames, res in zip(test, results):
        for f, r in zip(frames, res):
            g, _ = gt_boxes(f, "all", 100.0, 0.5, cfg["evaluation"]["min_points"])
            s = np.array([f.sensor.x, f.sensor.y])
            for key, preds in (("detection", det_boxes(r, "all")), ("tracking", track_boxes(r, "all"))):
                matched = set()
                if g and preds:
                    D = _dist_matrix(g, preds)
                    a, b = linear_sum_assignment(np.where(D <= thr, D, 1e6))
                    matched = {i for i, j in zip(a, b) if D[i, j] <= thr}
                for i, o in enumerate(g):
                    rr = np.linalg.norm(o.xy - s)
                    k = int(np.digitize(rr, bins)) - 1
                    lab = f"{bins[k]}-{bins[k + 1]} m" if 0 <= k < len(bins) - 1 else ">100 m"
                    stats[key][lab][1] += 1
                    stats[key][lab][0] += i in matched
    return {k: {b: {"recall": v[0] / max(v[1], 1), "gt": v[1]} for b, v in sorted(d.items(), key=lambda x: float(x[0].split("-")[0].strip(">m ")))}
            for k, d in stats.items()}


def classifier_report(clf, test, cfg):
    X, y = classifier_training_set(test, cfg)
    pred_p = clf.predict_proba(X)
    pred = [CLASSIFIER_CLASSES[i] for i in pred_p.argmax(1)]
    labels = [c for c in CLASSIFIER_CLASSES if c in set(y) | set(pred)]
    cm = np.zeros((len(labels), len(labels)), int)
    for a, b in zip(y, pred):
        cm[labels.index(a), labels.index(b)] += 1
    acc = float(np.mean(np.array(y) == np.array(pred)))
    per_class = {c: {"precision": float(cm[i, i] / max(cm[:, i].sum(), 1)), "recall": float(cm[i, i] / max(cm[i].sum(), 1)),
                     "support": int(cm[i].sum())} for i, c in enumerate(labels)}
    imp = dict(sorted(zip(FEATURE_NAMES, clf.model.feature_importances_.round(4).tolist()), key=lambda x: -x[1]))
    return {"accuracy": acc, "labels": labels, "confusion": cm.tolist(), "per_class": per_class,
            "feature_importance": imp, "n_clusters": len(y)}


def latency_benchmark(pipe, test, repeats=1):
    per_stage = defaultdict(list)
    cpu0 = time.process_time(); wall0 = time.perf_counter(); n = 0
    for _ in range(repeats):
        for frames in test:
            pipe.reset()
            for f in frames:
                r = pipe.process(f)
                n += 1
                for k, v in r.timings_ms.items():
                    per_stage[k].append(v)
    wall = time.perf_counter() - wall0; cpu = time.process_time() - cpu0
    stages = {k: {"mean_ms": float(np.mean(v)), "p50_ms": float(np.percentile(v, 50)),
                  "p95_ms": float(np.percentile(v, 95)), "max_ms": float(np.max(v))} for k, v in per_stage.items()}
    return {"frames": n, "fps": n / wall, "stages": stages,
            "cpu_utilisation_pct_of_one_core": 100.0 * cpu / wall,
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
            "cpu": os.cpu_count()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset")
    ap.add_argument("--out", default="results")
    ap.add_argument("--skip-ablations", action="store_true")
    args = ap.parse_args()
    root, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()

    t0 = time.time()
    train, _ = load_split(root, "train")
    test, test_meta = load_split(root, "test")
    print(f"loaded {len(train)} train / {len(test)} test sequences ({time.time() - t0:.1f}s)")

    clf, X, y = train_classifier(train, cfg)
    clf.save(out / "classifier.pkl")
    print(f"classifier trained on {len(y)} clusters")

    # ---- main run ----------------------------------------------------------------------
    pipe = RadarPipeline(cfg, clf)
    results = [run_sequence(pipe, f) for f in test]
    main_m = evaluate_run(test, results, cfg)
    per_scene = {}
    for scene in ("highway", "urban", "intersection"):
        idx = [i for i, m in enumerate(test_meta) if m["scene_type"] == scene]
        per_scene[scene] = summarise(evaluate_run([test[i] for i in idx], [results[i] for i in idx], cfg))
    main_m["per_scene"] = per_scene
    main_m["range_binned_recall"] = range_binned_recall(test, results, cfg)
    main_m["classifier"] = classifier_report(clf, test, cfg)
    main_m["dataset"] = {
        "test_sequences": len(test), "test_frames": sum(len(f) for f in test),
        "test_points": int(sum(len(fr.points) for f in test for fr in f)),
        "test_gt_boxes_evaluated": main_m["tracking_all"]["GT"],
        "test_gt_tracks": main_m["tracking_all"]["GT_tracks"],
        "train_sequences": len(train), "train_clusters": len(y),
    }
    json.dump(main_m, open(out / "metrics_main.json", "w"), indent=2, default=float)
    print(json.dumps(summarise(main_m), indent=1))

    # keep per-frame outputs of a few sequences for the figures
    keep = {}
    for i, m in enumerate(test_meta):
        if m["seed"] == 21:
            keep[m["scene_type"]] = {"sequence": m["sequence"], "results": [
                {"tracks": r.tracks, "v_sensor": r.v_sensor, "kept": r.kept, "vr_comp": r.vr_comp,
                 "cluster_labels": r.cluster_labels,
                 "detections": [(d.position, d.dimensions, d.yaw, d.class_id, d.is_dynamic) for d in r.detections]}
                for r in results[i]]}
    pickle.dump(keep, open(out / "figure_data.pkl", "wb"))

    # ---- latency ------------------------------------------------------------------------
    lat = latency_benchmark(RadarPipeline(cfg, clf), test)
    json.dump(lat, open(out / "latency.json", "w"), indent=2)
    print(f"latency: {lat['fps']:.1f} FPS, total mean {lat['stages']['total']['mean_ms']:.2f} ms")

    # ---- ablations ------------------------------------------------------------------------
    if not args.skip_ablations:
        abl = {}
        for name, ov, retrain in ABLATIONS:
            t1 = time.time()
            no_clf = ov.pop("__no_classifier__", False)
            c2 = apply_overrides(cfg, ov)
            model = None if no_clf else (train_classifier(train, c2)[0] if retrain else clf)
            p2 = RadarPipeline(c2, model)
            res2 = results if name == "full pipeline" else [run_sequence(p2, f) for f in test]
            m2 = main_m if name == "full pipeline" else evaluate_run(test, res2, c2)
            abl[name] = {"overrides": ov, "retrained_classifier": retrain, **summarise(m2),
                         "detection_static_dynamic_accuracy": round(m2["detection_all"]["static_dynamic_accuracy"], 4),
                         "radial_velocity_MAE": round(m2["detection_all"]["radial_velocity_MAE"], 4)}
            if no_clf:
                ov["__no_classifier__"] = True
            print(f"[{time.time() - t1:5.1f}s] {name}: MOTA(dyn)={abl[name]['dynamic']['MOTA']:.3f} "
                  f"HOTA(dyn)={abl[name]['dynamic']['HOTA']:.3f} IDF1(dyn)={abl[name]['dynamic']['IDF1']:.3f}")
        json.dump(abl, open(out / "ablations.json", "w"), indent=2)
    print(f"all done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
