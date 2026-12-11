"""Detection, tracking (CLEAR-MOT, IDF1, HOTA) and radar-specific metrics.

Matching is done in bird's-eye view on centre distance (nuScenes-style, default 2 m), which is
the usual choice for sparse radar where box IoU is unreliable. 3D IoU is reported separately
for matched pairs.

Ground truth that is inside the field of view but produced **no radar point** in a frame is
treated as *ignore*: predictions near it are neither TP nor FP. This keeps coasting tracks
from being punished for objects the sensor physically could not see in that frame.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import iou_3d


@dataclass
class EvalBox:
    """A prediction or GT in world frame, the common currency of the metrics."""
    id: int
    cls: str
    x: float
    y: float
    z: float
    l: float
    w: float
    h: float
    yaw: float
    vx: float = 0.0
    vy: float = 0.0
    is_dynamic: bool = False
    vr: float = float("nan")         # predictions: measured compensated Doppler
    los: Tuple[float, float] = (1.0, 0.0)

    @property
    def xy(self):
        return np.array([self.x, self.y])


def _dist_matrix(a: Sequence[EvalBox], b: Sequence[EvalBox]) -> np.ndarray:
    if not a or not b:
        return np.zeros((len(a), len(b)))
    A = np.array([[o.x, o.y] for o in a]); B = np.array([[o.x, o.y] for o in b])
    return np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)


def filter_ignored(preds, gts, ignored, thr):
    """Drop predictions that are not matched to a real GT but sit on an ignored GT."""
    if not preds or not ignored:
        return list(preds)
    D = _dist_matrix(preds, gts)
    matched = set()
    if len(gts):
        r, c = linear_sum_assignment(np.where(D <= thr, D, 1e6))
        matched = {i for i, j in zip(r, c) if D[i, j] <= thr}
    Di = _dist_matrix(preds, ignored)
    return [p for i, p in enumerate(preds) if i in matched or Di[i].min() > thr]


# --------------------------------------------------------------------------------------
# Detection metrics
# --------------------------------------------------------------------------------------

def evaluate_detections(frames_pred: List[List[EvalBox]], frames_gt: List[List[EvalBox]],
                        frames_ign: List[List[EvalBox]], sensor_xy: List[np.ndarray], thr: float) -> Dict:
    tp = fp = fn = 0
    ious, cls_ok, rng_err, vr_err, sd_ok = [], [], [], [], []
    per_class = defaultdict(lambda: [0, 0])     # class -> [tp, gt]
    for preds, gts, ign, s in zip(frames_pred, frames_gt, frames_ign, sensor_xy):
        preds = filter_ignored(preds, gts, ign, thr)
        for g in gts:
            per_class[g.cls][1] += 1
        if not preds:
            fn += len(gts); continue
        if not gts:
            fp += len(preds); continue
        D = _dist_matrix(preds, gts)
        r, c = linear_sum_assignment(np.where(D <= thr, D, 1e6))
        pairs = [(i, j) for i, j in zip(r, c) if D[i, j] <= thr]
        tp += len(pairs); fp += len(preds) - len(pairs); fn += len(gts) - len(pairs)
        for i, j in pairs:
            p, g = preds[i], gts[j]
            per_class[g.cls][0] += 1
            ious.append(iou_3d((p.x, p.y, p.z, p.l, p.w, p.h, p.yaw), (g.x, g.y, g.z, g.l, g.w, g.h, g.yaw)))
            cls_ok.append(p.cls == g.cls)
            rng_err.append(abs(np.linalg.norm(p.xy - s) - np.linalg.norm(g.xy - s)))
            if np.isfinite(p.vr):
                vr_err.append(abs(p.vr - (g.vx * p.los[0] + g.vy * p.los[1])))
            sd_ok.append(p.is_dynamic == (np.hypot(g.vx, g.vy) > 0.5))
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return dict(
        TP=tp, FP=fp, FN=fn, precision=prec, recall=rec, F1=2 * prec * rec / max(prec + rec, 1e-9),
        mean_IoU3D=float(np.mean(ious)) if ious else 0.0,
        IoU3D_at_0_25=float(np.mean(np.array(ious) >= 0.25)) if ious else 0.0,
        class_accuracy=float(np.mean(cls_ok)) if cls_ok else 0.0,
        range_MAE=float(np.mean(rng_err)) if rng_err else 0.0,
        radial_velocity_MAE=float(np.mean(vr_err)) if vr_err else 0.0,
        static_dynamic_accuracy=float(np.mean(sd_ok)) if sd_ok else 0.0,
        recall_per_class={k: v[0] / max(v[1], 1) for k, v in sorted(per_class.items())},
    )


# --------------------------------------------------------------------------------------
# Tracking metrics
# --------------------------------------------------------------------------------------

def evaluate_tracking(frames_pred: List[List[EvalBox]], frames_gt: List[List[EvalBox]],
                      frames_ign: List[List[EvalBox]], thr: float) -> Dict:
    """CLEAR-MOT (MOTA/MOTP/IDSW/Frag/MT/ML), IDF1, HOTA, velocity errors, static/dynamic."""
    frames_pred = [filter_ignored(p, g, i, thr) for p, g, i in zip(frames_pred, frames_gt, frames_ign)]
    n_gt = sum(len(g) for g in frames_gt)
    n_pr = sum(len(p) for p in frames_pred)
    fp = fn = idsw = 0
    dists, vel_err, speed_err, sd_ok = [], [], [], []
    last_match: Dict[int, int] = {}
    prev_pairs: Dict[int, int] = {}
    gt_track_hist: Dict[int, List[bool]] = defaultdict(list)
    pair_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    gt_counts: Dict[int, int] = defaultdict(int)
    pr_counts: Dict[int, int] = defaultdict(int)
    per_class = defaultdict(lambda: [0, 0])
    for preds, gts in zip(frames_pred, frames_gt):
        for g in gts:
            gt_counts[g.id] += 1
        for p in preds:
            pr_counts[p.id] += 1
        D = _dist_matrix(preds, gts)
        for i, p in enumerate(preds):
            for j, g in enumerate(gts):
                if D[i, j] <= thr:
                    pair_counts[(g.id, p.id)] += 1
        # CLEAR-MOT matching: keep last frame's correspondences when still valid
        pairs = {}
        pid_idx = {p.id: i for i, p in enumerate(preds)}
        used_p = set()
        for j, g in enumerate(gts):
            if g.id in prev_pairs and prev_pairs[g.id] in pid_idx:
                i = pid_idx[prev_pairs[g.id]]
                if D[i, j] <= thr and i not in used_p:
                    pairs[j] = i; used_p.add(i)
        rem_g = [j for j in range(len(gts)) if j not in pairs]
        rem_p = [i for i in range(len(preds)) if i not in used_p]
        if rem_g and rem_p:
            sub = D[np.ix_(rem_p, rem_g)]
            r, c = linear_sum_assignment(np.where(sub <= thr, sub, 1e6))
            for a, b in zip(r, c):
                if sub[a, b] <= thr:
                    pairs[rem_g[b]] = rem_p[a]
        prev_pairs = {}
        for j, g in enumerate(gts):
            matched = j in pairs
            gt_track_hist[g.id].append(matched)
            per_class[g.cls][1] += 1
            if not matched:
                fn += 1
                continue
            p = preds[pairs[j]]
            per_class[g.cls][0] += 1
            prev_pairs[g.id] = p.id
            if g.id in last_match and last_match[g.id] != p.id:
                idsw += 1
            last_match[g.id] = p.id
            dists.append(D[pairs[j], j])
            vel_err.append(np.hypot(p.vx - g.vx, p.vy - g.vy))
            speed_err.append(abs(np.hypot(p.vx, p.vy) - np.hypot(g.vx, g.vy)))
            sd_ok.append(p.is_dynamic == (np.hypot(g.vx, g.vy) > 0.5))
        fp += len(preds) - len(pairs)
    frag = 0
    mt = ml = 0
    for h in gt_track_hist.values():
        h = np.array(h)
        ratio = h.mean()
        mt += ratio >= 0.8; ml += ratio <= 0.2
        # a fragmentation is a tracked -> untracked -> tracked transition
        idx = np.where(h)[0]
        if len(idx) > 1:
            frag += int(np.sum(np.diff(idx) > 1))
    # IDF1 via optimal one-to-one identity assignment
    gids = sorted(gt_counts); pids = sorted(pr_counts)
    idtp = 0
    if gids and pids:
        gi = {g: k for k, g in enumerate(gids)}; pi = {p: k for k, p in enumerate(pids)}
        M = np.zeros((len(gids), len(pids)))
        for (g, p), c in pair_counts.items():
            M[gi[g], pi[p]] = c
        r, c = linear_sum_assignment(-M)
        idtp = int(M[r, c].sum())
    idfp, idfn = n_pr - idtp, n_gt - idtp
    hota = hota_metric(frames_pred, frames_gt, thr)
    return dict(
        MOTA=1 - (fn + fp + idsw) / max(n_gt, 1), MOTP_m=float(np.mean(dists)) if dists else 0.0,
        IDF1=2 * idtp / max(2 * idtp + idfp + idfn, 1), IDSW=idsw, Frag=frag, FP=fp, FN=fn, GT=n_gt,
        MT=int(mt), ML=int(ml), GT_tracks=len(gt_track_hist), pred_tracks=len(pids),
        velocity_MAE=float(np.mean(vel_err)) if vel_err else 0.0,
        speed_MAE=float(np.mean(speed_err)) if speed_err else 0.0,
        static_dynamic_accuracy=float(np.mean(sd_ok)) if sd_ok else 0.0,
        recall_per_class={k: v[0] / max(v[1], 1) for k, v in sorted(per_class.items())},
        **hota,
    )


def hota_metric(frames_pred, frames_gt, thr: float) -> Dict:
    """HOTA (Luiten et al. 2020) with similarity = max(0, 1 - d / thr), TrackEval algorithm."""
    alphas = np.arange(0.05, 0.99, 0.05)
    gids = sorted({g.id for f in frames_gt for g in f})
    pids = sorted({p.id for f in frames_pred for p in f})
    if not gids or not pids:
        return dict(HOTA=0.0, DetA=0.0, AssA=0.0, LocA=0.0)
    gi = {g: k for k, g in enumerate(gids)}; pi = {p: k for k, p in enumerate(pids)}
    pot = np.zeros((len(gids), len(pids)))
    gcnt = np.zeros(len(gids)); pcnt = np.zeros(len(pids))
    sims = []
    for preds, gts in zip(frames_pred, frames_gt):
        g_idx = np.array([gi[g.id] for g in gts], int); p_idx = np.array([pi[p.id] for p in preds], int)
        S = np.clip(1 - _dist_matrix(gts, preds) / thr, 0, None) if len(gts) and len(preds) else np.zeros((len(gts), len(preds)))
        sims.append((g_idx, p_idx, S))
        if len(gts) and len(preds):
            denom = S.sum(0)[None, :] + S.sum(1)[:, None] - S
            sim_iou = np.where(denom > 1e-9, S / np.maximum(denom, 1e-9), 0)
            pot[np.ix_(g_idx, p_idx)] += sim_iou
        gcnt[g_idx] += 1; pcnt[p_idx] += 1
    gas = pot / (gcnt[:, None] + pcnt[None, :] - pot)
    TP = np.zeros(len(alphas)); FN = np.zeros(len(alphas)); FP = np.zeros(len(alphas)); loc = np.zeros(len(alphas))
    mc = np.zeros((len(alphas), len(gids), len(pids)))
    for g_idx, p_idx, S in sims:
        if len(g_idx) == 0 or len(p_idx) == 0:
            FN += len(g_idx); FP += len(p_idx); continue
        score = gas[np.ix_(g_idx, p_idx)] * S
        r, c = linear_sum_assignment(-score)
        for a, al in enumerate(alphas):
            ok = S[r, c] >= al - 1e-10
            rr, cc = r[ok], c[ok]
            TP[a] += len(rr); FN[a] += len(g_idx) - len(rr); FP[a] += len(p_idx) - len(rr)
            loc[a] += S[rr, cc].sum()
            mc[a, g_idx[rr], p_idx[cc]] += 1
    DetA = TP / np.maximum(TP + FN + FP, 1)
    AssA = np.zeros(len(alphas))
    for a in range(len(alphas)):
        ass = mc[a] / np.maximum(gcnt[:, None] + pcnt[None, :] - mc[a], 1)
        AssA[a] = (mc[a] * ass).sum() / max(TP[a], 1)
    H = np.sqrt(DetA * AssA)
    LocA = loc / np.maximum(TP, 1)
    return dict(HOTA=float(H.mean()), DetA=float(DetA.mean()), AssA=float(AssA.mean()), LocA=float(LocA.mean()))
