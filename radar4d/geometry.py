"""Geometry helpers: spherical <-> Cartesian, oriented boxes, BEV / 3D IoU."""
from __future__ import annotations

import numpy as np


def cartesian_to_spherical(x, y, z):
    r = np.sqrt(x * x + y * y + z * z)
    az = np.arctan2(y, x)
    el = np.arctan2(z, np.sqrt(x * x + y * y))
    return r, az, el


def spherical_to_cartesian(r, az, el):
    ce = np.cos(el)
    return r * ce * np.cos(az), r * ce * np.sin(az), r * np.sin(el)


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def box_corners_2d(x, y, length, width, yaw) -> np.ndarray:
    """4x2 BEV corners, counter-clockwise."""
    c, s = np.cos(yaw), np.sin(yaw)
    dx = np.array([1, -1, -1, 1]) * length / 2
    dy = np.array([1, 1, -1, -1]) * width / 2
    return np.stack([x + c * dx - s * dy, y + s * dx + c * dy], axis=1)


def _polygon_area(p: np.ndarray) -> float:
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _clip(subject: np.ndarray, clipper: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman clipping of a convex polygon by a convex CCW polygon."""
    out = list(subject)
    n = len(clipper)
    for i in range(n):
        a, b = clipper[i], clipper[(i + 1) % n]
        inp, out = out, []
        if not inp:
            break
        edge = b - a

        def side(p):
            return edge[0] * (p[1] - a[1]) - edge[1] * (p[0] - a[0])

        def inside(p):
            return side(p) >= -1e-12

        def intersect(p, q):
            cp, cq = side(p), side(q)
            if abs(cp - cq) < 1e-15:
                return q
            return p + (cp / (cp - cq)) * (q - p)

        prev = inp[-1]
        for cur in inp:
            if inside(cur):
                if not inside(prev):
                    out.append(intersect(prev, cur))
                out.append(cur)
            elif inside(prev):
                out.append(intersect(prev, cur))
            prev = cur
    return np.array(out)


def bev_intersection(b1, b2) -> float:
    """b = (x, y, l, w, yaw)."""
    p1 = box_corners_2d(*b1)
    p2 = box_corners_2d(*b2)
    return _polygon_area(_clip(p1, p2))


def bev_iou(b1, b2) -> float:
    inter = bev_intersection(b1, b2)
    union = b1[2] * b1[3] + b2[2] * b2[3] - inter
    return inter / union if union > 0 else 0.0


def iou_3d(b1, b2) -> float:
    """b = (x, y, z, l, w, h, yaw), z is the box centre."""
    inter_bev = bev_intersection((b1[0], b1[1], b1[3], b1[4], b1[6]),
                                 (b2[0], b2[1], b2[3], b2[4], b2[6]))
    z_lo = max(b1[2] - b1[5] / 2, b2[2] - b2[5] / 2)
    z_hi = min(b1[2] + b1[5] / 2, b2[2] + b2[5] / 2)
    inter = inter_bev * max(0.0, z_hi - z_lo)
    v1 = b1[3] * b1[4] * b1[5]
    v2 = b2[3] * b2[4] * b2[5]
    union = v1 + v2 - inter
    return inter / union if union > 0 else 0.0
