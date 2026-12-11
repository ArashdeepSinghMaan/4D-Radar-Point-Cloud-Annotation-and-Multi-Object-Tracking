#!/usr/bin/env python3
"""Figures for RESULTS.md, built only from files written by run_experiments.py and the dataset."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar4d.config import load_config  # noqa: E402
from radar4d.dataset import load_sequence  # noqa: E402
from radar4d.ego_motion import compensate, estimate_sensor_velocity_doppler, sensor_velocity_from_odometry  # noqa: E402
from radar4d.geometry import box_corners_2d  # noqa: E402
from radar4d.preprocessing import preprocess  # noqa: E402

# reference palette (light mode)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#257de0", "#f47230", "#00b894", "#f2a600",
                                                          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CLASS_COLOR = {"Car": BLUE, "Truck": VIOLET, "Bus": ORANGE, "Motorcycle": AQUA, "Bicycle": YELLOW,
               "Pedestrian": MAGENTA, "StaticObject": "#8a8a8a", "Unknown": "#b0b0b0"}
DIVERGING = LinearSegmentedColormap.from_list("doppler", ["#1f5fbf", "#9aa0aa", "#d6402f"])

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "semibold",
    "axes.titlesize": 11, "axes.titlelocation": "left", "figure.dpi": 150, "savefig.bbox": "tight",
})


def bev_snapshot(data_root, figdata, out, scene="urban", k=95):
    seq = figdata[scene]["sequence"]
    frames = load_sequence(data_root / "sequences" / seq)
    f, r = frames[k], figdata[scene]["results"][k]
    sp = f.sensor
    pts = f.points
    vc = compensate(pts, sp.velocity_in_sensor())
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    sc = ax.scatter(pts["y"], pts["x"], c=np.clip(vc, -4, 4), cmap=DIVERGING, vmin=-4, vmax=4, s=10, lw=0, zorder=3)
    for o in f.objects:
        if o.num_points == 0:
            continue
        x, y = sp.to_sensor(np.array([o.x]), np.array([o.y]))
        c = box_corners_2d(x[0], y[0], o.length, o.width, o.yaw - sp.yaw)
        ax.add_patch(Polygon(c[:, ::-1], closed=True, fill=False, ec="#9a9a9a", lw=1.0, ls="--", zorder=2))
    for t in r["tracks"]:
        x, y = sp.to_sensor(np.array([t.x]), np.array([t.y]))
        c = box_corners_2d(x[0], y[0], t.length, t.width, t.yaw - sp.yaw)
        col = CLASS_COLOR.get(t.cls, "#b0b0b0")
        ax.add_patch(Polygon(c[:, ::-1], closed=True, fill=False, ec=col, lw=1.8, zorder=4))
        cyw, syw = np.cos(-sp.yaw), np.sin(-sp.yaw)
        vx, vy = cyw * t.vx - syw * t.vy, syw * t.vx + cyw * t.vy
        if np.hypot(vx, vy) > 0.5:
            ax.annotate("", xy=(y[0] + 0.6 * vy, x[0] + 0.6 * vx), xytext=(y[0], x[0]),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2), zorder=5)
        ax.text(y[0] - t.width / 2 - 0.4, x[0], f"{t.id}", fontsize=7.5, color=TEXT, ha="right", va="center", zorder=6)
    ax.plot(0, 0, marker="^", color=TEXT, ms=9, zorder=6)
    ax.set_xlim(22, -22); ax.set_ylim(-2, 62); ax.set_aspect("equal")
    ax.set_xlabel("y, lateral (m)  ← right   left →"); ax.set_ylabel("x, forward (m)")
    ax.set_title(f"Urban test sequence, t = {f.timestamp:.1f} s: radar points, ground truth and tracks")
    cb = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("ego-compensated radial velocity (m/s)", color=TEXT2)
    handles = [plt.Line2D([], [], color="#9a9a9a", ls="--", label="ground-truth box")]
    for cls in ("Car", "Bus", "Bicycle", "Pedestrian", "StaticObject"):
        handles.append(plt.Line2D([], [], color=CLASS_COLOR[cls], lw=1.8, label=f"track: {cls}"))
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=8)
    fig.savefig(out / "fig_bev_snapshot.png"); plt.close(fig)


def trajectories(data_root, figdata, out, scene="intersection"):
    frames = load_sequence(data_root / "sequences" / figdata[scene]["sequence"])
    res = figdata[scene]["results"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharex=True, sharey=True)
    gt = {}
    for f in frames:
        for o in f.objects:
            if o.num_points >= 2:
                gt.setdefault(o.id, []).append((o.x, o.y))
    for tr in gt.values():
        a = np.array(tr); axes[0].plot(a[:, 0], a[:, 1], ".", color="#7a7a7a", ms=2.5)
    trk = {}
    for r in res:
        for t in r["tracks"]:
            trk.setdefault(t.id, []).append((t.x, t.y))
    cols = [BLUE, ORANGE, AQUA, VIOLET, RED, GREEN, MAGENTA, YELLOW]
    for i, (tid, tr) in enumerate(sorted(trk.items())):
        a = np.array(tr); axes[1].plot(a[:, 0], a[:, 1], "-", color=cols[i % len(cols)], lw=1.6)
    ego = np.array([(f.ego.x, f.ego.y) for f in frames])
    for ax in axes:
        ax.plot(ego[:, 0], ego[:, 1], color=TEXT, lw=2.5)
        ax.set_aspect("equal"); ax.set_xlim(-5, 100); ax.set_ylim(-45, 45); ax.set_xlabel("x, world (m)")
    axes[0].set_ylabel("y, world (m)")
    axes[0].set_title(f"Ground truth (frames with ≥2 radar points), {len(gt)} objects")
    axes[1].set_title(f"Confirmed tracks, {len(trk)} track IDs (colour = ID)")
    axes[0].annotate("ego path", xy=(10, 0), xytext=(8, -12), color=TEXT, fontsize=8,
                     arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    fig.suptitle("Intersection test sequence: trajectories over 15 s", x=0.06, ha="left", fontweight="semibold")
    fig.savefig(out / "fig_trajectories.png"); plt.close(fig)


def ego_velocity(data_root, figdata, out, cfg, scene="highway"):
    frames = load_sequence(data_root / "sequences" / figdata[scene]["sequence"])
    rng = np.random.default_rng(0)
    t, true, odo, dop, dop_only = [], [], [], [], []
    for f in frames:
        p = f.points[preprocess(f.points, cfg["preprocessing"])]
        vo = sensor_velocity_from_odometry(f.ego, cfg["sensor"]["mount_xyz"])
        v1, _ = estimate_sensor_velocity_doppler(p, cfg["ego_motion"], rng, vo)
        v2, _ = estimate_sensor_velocity_doppler(p, cfg["ego_motion"], rng, None)
        t.append(f.timestamp); true.append(f.sensor.velocity_in_sensor()); odo.append(vo)
        dop.append(v1 if v1 is not None else vo); dop_only.append(v2 if v2 is not None else np.full(2, np.nan))
    true, odo, dop, dop_only = map(np.array, (true, odo, dop, dop_only))
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw=dict(wspace=0.55))
    ax = axes[0]
    ax.plot(t, dop_only[:, 0], color=ORANGE, lw=1.4, label="Doppler RANSAC, no prior")
    ax.plot(t, dop[:, 0], color=BLUE, lw=2, label="Doppler RANSAC, odometry-gated")
    ax.plot(t, true[:, 0], color=TEXT, lw=1.2, ls="--", label="truth")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", fontsize=8, loc="center right")
    ax.set_ylim(-2, 30); ax.set_xlabel("time (s)"); ax.set_ylabel("sensor forward velocity (m/s)")
    ax.set_title("Highway: ego velocity from a single radar scan")
    ax.text(t[3], 5.0, "without a prior, RANSAC often locks onto\ntraffic moving with the ego vehicle", color=TEXT, fontsize=8)
    ax = axes[1]
    e_odo = np.linalg.norm(odo - true, axis=1); e_dop = np.linalg.norm(dop - true, axis=1)
    e_only = np.linalg.norm(dop_only - true, axis=1)
    labels = ["Doppler only", "odometry", "Doppler + odometry gate"]
    vals = [np.nanmedian(e_only), np.median(e_odo), np.median(e_dop)]
    y = np.arange(3)
    ax.barh(y, vals, color=[ORANGE, AQUA, BLUE], height=0.55)
    for yi, v in zip(y, vals):
        ax.text(v * 1.08, yi, f"{v:.2f} m/s", va="center", color=TEXT, fontsize=9)
    ax.set_xscale("log"); ax.set_yticks(y, labels); ax.set_xlabel("median |v̂ − v| on this sequence (m/s, log)")
    ax.set_title("Ego-velocity error"); ax.grid(axis="y", visible=False)
    fig.savefig(out / "fig_ego_velocity.png"); plt.close(fig)


def ablations(out, abl):
    names = list(abl)
    short = {"full pipeline": "Full pipeline", "DBSCAN without Doppler (x,y,z only)": "DBSCAN without Doppler",
             "no ego-motion compensation": "No ego-motion compensation", "ego velocity from odometry only": "Ego velocity: odometry only",
             "ego velocity from Doppler only (no odometry prior)": "Ego velocity: Doppler only",
             "tracker without Doppler measurement": "KF without Doppler measurement",
             "tracker with heading re-fit of boxes": "KF + heading box re-fit",
             "no classifier (no background rejection)": "No classifier / bg rejection",
             "min_hits = 1 (no confirmation delay)": "min_hits = 1"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, key, title in zip(axes, ("HOTA", "MOTA", "IDF1"), ("HOTA", "MOTA", "IDF1")):
        vals = [abl[n]["dynamic"][key] for n in names]
        cols = [BLUE if n == "full pipeline" else "#a9c7ee" for n in names]
        ax.barh(y, np.maximum(vals, 0), color=cols, height=0.62)
        ref = abl["full pipeline"]["dynamic"][key]
        ax.axvline(ref, color=TEXT2, lw=0.8, ls=":", zorder=0)
        for yi, v in zip(y, vals):
            ax.text(max(v, 0) + 0.01, yi, f"{v:.3f}", va="center", fontsize=8, color=TEXT)
        ax.set_xlim(0, 0.75); ax.set_title(f"{title} (moving objects)"); ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [short.get(n, n) for n in names])
    fig.suptitle("Ablations on the test split (9 sequences, 1,350 frames). Negative MOTA drawn at 0.",
                 x=0.01, ha="left", fontsize=10, color=TEXT2)
    fig.savefig(out / "fig_ablations.png"); plt.close(fig)


def range_recall(out, m):
    rb = m["range_binned_recall"]
    bins = list(rb["detection"])
    x = np.arange(len(bins)); w = 0.36
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    d = [rb["detection"][b]["recall"] for b in bins]; t = [rb["tracking"][b]["recall"] for b in bins]
    ax.bar(x - w / 2 - 0.01, d, w, color=BLUE, label="detections")
    ax.bar(x + w / 2 + 0.01, t, w, color=ORANGE, label="confirmed tracks")
    for xi, a, b in zip(x, d, t):
        ax.text(xi - w / 2, a + 0.015, f"{a:.2f}", ha="center", fontsize=8, color=TEXT)
        ax.text(xi + w / 2, b + 0.015, f"{b:.2f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, [f"{b}\n(n={rb['detection'][b]['gt']:,})" for b in bins])
    ax.set_ylim(0, 1); ax.set_ylabel("recall @ 2 m"); ax.grid(axis="x", visible=False)
    ax.set_title("Recall vs range (all classes)"); ax.legend(frameon=False, loc="upper right")
    fig.savefig(out / "fig_range_recall.png"); plt.close(fig)


def confusion(out, m):
    c = m["classifier"]; labels = c["labels"]; cm = np.array(c["confusion"], float)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cfe0f7", "#257de0", "#0d3f7a"])
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j] > 0:
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if norm[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right"); ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("true (majority point label)"); ax.grid(False)
    ax.set_title(f"Cluster classifier, test split (row-normalised, n={c['n_clusters']:,}, acc={c['accuracy']:.3f})")
    fig.savefig(out / "fig_confusion.png"); plt.close(fig)


def latency(out, lat):
    st = lat["stages"]
    names = ["preprocess", "ego_motion", "clustering", "objects", "tracking"]
    labels = ["Preprocessing", "Ego-motion (RANSAC)", "DBSCAN", "Objects + classifier", "Tracking"]
    mean = [st[n]["mean_ms"] for n in names]; p95 = [st[n]["p95_ms"] for n in names]
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    y = np.arange(len(names))[::-1]
    ax.barh(y, mean, color=BLUE, height=0.55, label="mean")
    ax.scatter(p95, y, color=ORANGE, s=40, zorder=3, label="p95", edgecolor="white", linewidth=1.5)
    for yi, a, b in zip(y, mean, p95):
        ax.text(b + 0.3, yi, f"{a:.2f} / {b:.2f} ms", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, labels); ax.set_xlabel("ms per frame"); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(p95) * 1.45)
    tot = st["total"]
    ax.set_title(f"Per-stage latency, 1 CPU thread: total {tot['mean_ms']:.1f} ms mean, {tot['p95_ms']:.1f} ms p95, {lat['fps']:.0f} FPS")
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(out / "fig_latency.png"); plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1]
    data_root, res = root / "data" / "dataset", root / "results"
    out = res / "figures"; out.mkdir(exist_ok=True)
    cfg = load_config()
    figdata = pickle.load(open(res / "figure_data.pkl", "rb"))
    m = json.load(open(res / "metrics_main.json")); abl = json.load(open(res / "ablations.json"))
    lat = json.load(open(res / "latency.json"))
    bev_snapshot(data_root, figdata, out)
    trajectories(data_root, figdata, out)
    ego_velocity(data_root, figdata, out, cfg)
    ablations(out, abl)
    range_recall(out, m)
    confusion(out, m)
    latency(out, lat)
    print("figures ->", out)


if __name__ == "__main__":
    main()
