"""Synthetic 4D imaging-radar simulator with full ground truth.

No public raw 4D-radar data can be downloaded in this environment, so the project
generates its own sequences. The simulator is deliberately *physically motivated*
rather than "clean": it reproduces the effects that make radar perception hard.

* sparse, range-dependent point counts (Poisson, ~1/r)
* only sensor-facing box faces reflect; inter-object occlusion
* range / azimuth / elevation / Doppler noise in the spherical measurement domain
* radial-velocity = projection of (point velocity - sensor velocity) on the line of sight,
  including rigid-body rotation of the target and ego yaw-rate at the mounting point
* micro-Doppler spread for pedestrians (limbs) and two-wheelers (wheels)
* class-dependent RCS, SNR ~ RCS - 40 log10(r), SNR detection threshold
* static environment returns (guard-rails, facades) that are real but not annotated
* uniform false alarms and multipath ghosts (same Doppler, longer range)
* noisy wheel odometry

Every point carries the id of the object that produced it, so point-, object- and
frame-level annotation is exact.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .geometry import cartesian_to_spherical, spherical_to_cartesian, wrap_angle
from .types import (LABEL_BACKGROUND, LABEL_CLUTTER, EgoState, Frame, GTObject, SensorPose,
                    make_points)

# Class physics: dims (l, w, h), mean RCS (dBsm), point-density factor, micro-Doppler factor
CLASS_PHYSICS: Dict[str, Dict] = {
    "Car":          dict(dims=(4.5, 1.85, 1.55), rcs=10.0, density=1.0, micro=0.10),
    "Truck":        dict(dims=(8.5, 2.5, 3.2), rcs=18.0, density=1.8, micro=0.10),
    "Bus":          dict(dims=(12.0, 2.55, 3.2), rcs=20.0, density=2.2, micro=0.10),
    "Motorcycle":   dict(dims=(2.1, 0.8, 1.4), rcs=3.0, density=0.45, micro=0.35),
    "Bicycle":      dict(dims=(1.8, 0.6, 1.7), rcs=-2.0, density=0.40, micro=0.45),
    "Pedestrian":   dict(dims=(0.6, 0.6, 1.75), rcs=-6.0, density=0.35, micro=0.60),
    "StaticObject": dict(dims=(0.4, 0.4, 2.5), rcs=6.0, density=0.35, micro=0.0),
}


@dataclass
class Actor:
    id: int
    cls: str
    x: float
    y: float
    yaw: float
    speed: float
    dims: Tuple[float, float, float]
    behaviour: str = "cv"                      # cv | lane_change | turn | walk | static
    params: Dict = field(default_factory=dict)
    yaw_rate: float = 0.0

    def step(self, t: float, dt: float, rng: np.random.Generator) -> None:
        b, p = self.behaviour, self.params
        if b == "static":
            self.speed, self.yaw_rate = 0.0, 0.0
            return
        if b == "lane_change":
            t0, T, A = p["t0"], p["T"], p["amp"]
            self.yaw_rate = A * np.sin(2 * np.pi * (t - t0) / T) if t0 <= t < t0 + T else 0.0
        elif b == "turn":
            t0, T, total = p["t0"], p["T"], p["angle"]
            self.yaw_rate = total / T if t0 <= t < t0 + T else 0.0
        elif b == "walk":
            # pedestrians wander slightly and sometimes pause
            self.yaw_rate = 0.0
            self.yaw += rng.normal(0, 0.03)
            if "stop_t" in p and p["stop_t"] <= t < p["stop_t"] + p.get("stop_T", 2.0):
                self.speed = 0.0
            else:
                self.speed = p.get("v", 1.3)
        if "accel" in p:
            self.speed = max(0.0, self.speed + p["accel"] * dt)
        self.yaw = wrap_angle(self.yaw + self.yaw_rate * dt)
        self.x += self.speed * np.cos(self.yaw) * dt
        self.y += self.speed * np.sin(self.yaw) * dt

    @property
    def vx(self):
        return self.speed * np.cos(self.yaw)

    @property
    def vy(self):
        return self.speed * np.sin(self.yaw)


@dataclass
class Scenario:
    name: str
    duration: float
    actors: List[Actor]
    scatterers: np.ndarray                     # (N, 4): x, y, z, rcs of static environment
    ego_profile: Callable[[float], Tuple[float, float]]   # t -> (speed, yaw_rate)


# --------------------------------------------------------------------------------------
# Scenario builders
# --------------------------------------------------------------------------------------

def _line_scatterers(x0, x1, y, spacing, z_range, rcs, rng, keep=0.8):
    xs = np.arange(x0, x1, spacing)
    xs = xs[rng.random(len(xs)) < keep]
    xs = xs + rng.normal(0, 0.2, len(xs))
    ys = np.full(len(xs), y) + rng.normal(0, 0.15, len(xs))
    zs = rng.uniform(*z_range, len(xs))
    rc = rng.normal(rcs, 3.0, len(xs))
    return np.stack([xs, ys, zs, rc], axis=1)


class _Ids:
    def __init__(self):
        self.n = 0

    def __call__(self):
        self.n += 1
        return self.n


def _vehicle_class(rng, probs=None):
    probs = probs or {"Car": 0.66, "Truck": 0.16, "Bus": 0.06, "Motorcycle": 0.12}
    return str(rng.choice(list(probs), p=np.array(list(probs.values())) / sum(probs.values())))


def _dims(cls, rng):
    l, w, h = CLASS_PHYSICS[cls]["dims"]
    s = rng.normal(1.0, 0.06)
    return (l * s, w * rng.normal(1.0, 0.04), h * rng.normal(1.0, 0.04))


def build_highway(rng: np.random.Generator, duration: float = 15.0) -> Scenario:
    nid = _Ids()
    actors: List[Actor] = []
    ego_v = 25.0
    for lane_y, base_v in [(3.5, rng.uniform(27, 31)), (-3.5, rng.uniform(21, 24)), (0.0, ego_v + rng.uniform(-1.5, 1.5))]:
        x = rng.uniform(-80, -40)
        while x < 650:
            if not (lane_y == 0.0 and -15 < x < 25):
                cls = _vehicle_class(rng)
                v = base_v + rng.uniform(-0.4, 0.4)
                if cls in ("Truck", "Bus"):
                    v = min(v, 24.0)
                a = Actor(nid(), cls, x, lane_y + rng.normal(0, 0.15), 0.0, v, _dims(cls, rng))
                if rng.random() < 0.15 and lane_y != 0.0:
                    a.behaviour = "lane_change"
                    T = rng.uniform(3.5, 5.0)
                    direction = -np.sign(lane_y)            # towards the centre lane
                    a.params = dict(t0=rng.uniform(1, duration - T), T=T,
                                    amp=direction * 3.5 * 2 * np.pi / (v * T * T))
                actors.append(a)
            x += rng.uniform(28, 60)
    # oncoming traffic behind the median
    for lane_y in (11.0, 14.5):
        x = rng.uniform(0, 30)
        while x < 1100:
            cls = _vehicle_class(rng)
            actors.append(Actor(nid(), cls, x, lane_y + rng.normal(0, 0.15), np.pi,
                                rng.uniform(24, 30), _dims(cls, rng)))
            x += rng.uniform(35, 90)
    # static annotated objects: broken-down car on the shoulder, sign posts
    for x in rng.uniform(80, 380, 2):
        actors.append(Actor(nid(), "Car", x, -5.3, rng.normal(0, 0.05), 0.0, _dims("Car", rng), "static"))
    for x in np.arange(rng.uniform(30, 60), 520, rng.uniform(70, 90)):
        actors.append(Actor(nid(), "StaticObject", x, -8.0, 0.0, 0.0, _dims("StaticObject", rng), "static"))
    scat = np.concatenate([
        _line_scatterers(-50, 560, -6.6, 2.0, (0.3, 0.8), 0.0, rng, 0.7),
        _line_scatterers(-50, 560, 7.4, 2.0, (0.3, 0.9), 2.0, rng, 0.7),
        _line_scatterers(-50, 560, 18.0, 2.5, (0.3, 0.8), 0.0, rng, 0.6),
    ])

    def ego(t):  # ego lane change to the left between 6 s and 10 s
        T, t0 = 4.0, 6.0
        A = 3.5 * 2 * np.pi / (ego_v * T * T)
        return ego_v, (A * np.sin(2 * np.pi * (t - t0) / T) if t0 <= t < t0 + T else 0.0)

    return Scenario("highway", duration, actors, scat, ego)


def build_urban(rng: np.random.Generator, duration: float = 15.0) -> Scenario:
    nid = _Ids()
    actors: List[Actor] = []
    # lead vehicle travelling with the ego vehicle (near-zero raw Doppler)
    actors.append(Actor(nid(), "Car", 22.0, 0.0, 0.0, 9.0, _dims("Car", rng), "cv", dict(accel=-0.15)))
    x = 45.0
    while x < 260:
        cls = _vehicle_class(rng, {"Car": 0.8, "Truck": 0.1, "Motorcycle": 0.1})
        actors.append(Actor(nid(), cls, x, rng.normal(0, 0.1), 0.0, rng.uniform(7, 11), _dims(cls, rng)))
        x += rng.uniform(25, 45)
    x = rng.uniform(20, 40)
    while x < 330:   # oncoming lane
        cls = _vehicle_class(rng, {"Car": 0.75, "Bus": 0.1, "Truck": 0.05, "Motorcycle": 0.1})
        actors.append(Actor(nid(), cls, x, 3.5 + rng.normal(0, 0.1), np.pi, rng.uniform(8, 12), _dims(cls, rng)))
        x += rng.uniform(22, 40)
    for y, h in ((-2.4, 0.0), (6.0, np.pi)):   # bike lanes
        for x in rng.uniform(5, 220, 3):
            actors.append(Actor(nid(), "Bicycle", x, y, h, rng.uniform(3.5, 6.0), _dims("Bicycle", rng)))
    x = rng.uniform(5, 12)
    while x < 230:   # parked cars (annotated Car, static)
        if rng.random() < 0.7:
            actors.append(Actor(nid(), "Car", x, -4.6 + rng.normal(0, 0.1), rng.normal(0, 0.03), 0.0,
                                _dims("Car", rng), "static"))
        x += rng.uniform(6.0, 9.0)
    for y in (-7.2, 9.6):   # sidewalk pedestrians
        for x in rng.uniform(0, 200, 7):
            h = rng.choice([0.0, np.pi])
            actors.append(Actor(nid(), "Pedestrian", x, y + rng.normal(0, 0.4), h, 1.3, _dims("Pedestrian", rng),
                                "walk", dict(v=rng.uniform(1.0, 1.7))))
    for x in rng.uniform(40, 150, 4):   # crossing pedestrians
        h = rng.choice([np.pi / 2, -np.pi / 2])
        y0 = -6.5 if h > 0 else 9.0
        actors.append(Actor(nid(), "Pedestrian", x, y0, h, 1.4, _dims("Pedestrian", rng), "walk",
                            dict(v=rng.uniform(1.1, 1.6), stop_t=rng.uniform(2, 10), stop_T=rng.uniform(1, 3))))
    for x in np.arange(rng.uniform(5, 15), 240, 22.0):
        actors.append(Actor(nid(), "StaticObject", x, -6.1, 0.0, 0.0, _dims("StaticObject", rng), "static"))
    scat = np.concatenate([
        _line_scatterers(-20, 260, -11.0, 1.0, (0.3, 4.0), 6.0, rng, 0.6),
        _line_scatterers(-20, 260, 13.0, 1.0, (0.3, 4.0), 6.0, rng, 0.6),
        np.column_stack([rng.uniform(-20, 260, 120), rng.uniform(-10, -8.5, 120),
                         rng.uniform(0.2, 2.5, 120), rng.normal(-4, 4, 120)]),   # vegetation / bins
    ])

    def ego(t):
        v = 9.0 if t < 5 else (9.0 - 0.8 * (t - 5) if t < 9 else 5.8)
        return max(v, 0.0), 0.02 * np.sin(2 * np.pi * t / 15.0)

    return Scenario("urban", duration, actors, scat, ego)


def build_intersection(rng: np.random.Generator, duration: float = 15.0) -> Scenario:
    nid = _Ids()
    actors: List[Actor] = []
    cx = 50.0       # intersection centre (x)
    # cross traffic: perpendicular to the radar line of sight -> almost no Doppler near boresight
    for lane_x, heading in ((cx - 1.75, np.pi / 2), (cx + 1.75, -np.pi / 2)):
        y = rng.uniform(-90, -60) if heading > 0 else rng.uniform(60, 90)
        for _ in range(7):
            cls = _vehicle_class(rng, {"Car": 0.75, "Truck": 0.1, "Bus": 0.05, "Motorcycle": 0.1})
            actors.append(Actor(nid(), cls, lane_x, y, heading, rng.uniform(8, 12), _dims(cls, rng)))
            y += (-1 if heading > 0 else 1) * rng.uniform(18, 35)
    # oncoming vehicle turning left across the ego path, and one turning right into the cross street
    actors.append(Actor(nid(), "Car", cx + 25, 3.5, np.pi, 8.0, _dims("Car", rng), "turn",
                        dict(t0=2.6, T=2.4, angle=np.pi / 2)))
    actors.append(Actor(nid(), "Car", cx + 40, 3.5, np.pi, 7.0, _dims("Car", rng), "turn",
                        dict(t0=7.0, T=2.2, angle=np.pi / 2)))
    actors.append(Actor(nid(), "Car", cx - 30, 0.0, 0.0, 6.0, _dims("Car", rng), "turn",
                        dict(t0=4.0, T=2.5, angle=-np.pi / 2)))
    # crosswalk pedestrians and cyclists
    for _ in range(6):
        h = rng.choice([np.pi / 2, -np.pi / 2])
        actors.append(Actor(nid(), "Pedestrian", cx - 8 + rng.normal(0, 0.8), rng.uniform(-9, 9), h, 1.3,
                            _dims("Pedestrian", rng), "walk", dict(v=rng.uniform(1.0, 1.6))))
    for _ in range(6):
        h = rng.choice([0.0, np.pi])
        actors.append(Actor(nid(), "Pedestrian", rng.uniform(5, 45), rng.choice([-7.0, 10.5]) + rng.normal(0, 0.3),
                            h, 1.3, _dims("Pedestrian", rng), "walk", dict(v=rng.uniform(1.0, 1.6))))
    for _ in range(3):
        h = rng.choice([np.pi / 2, -np.pi / 2])
        actors.append(Actor(nid(), "Bicycle", cx + rng.choice([-4.5, 4.5]), rng.uniform(-40, 40), h,
                            rng.uniform(3.5, 5.5), _dims("Bicycle", rng)))
    for x in rng.uniform(5, 35, 3):
        actors.append(Actor(nid(), "Car", x, -4.6, 0.0, 0.0, _dims("Car", rng), "static"))
    for (x, y) in ((cx - 7, -7), (cx + 7, -7), (cx - 7, 9), (cx + 7, 9)):
        actors.append(Actor(nid(), "StaticObject", x, y, 0.0, 0.0, _dims("StaticObject", rng), "static"))
    scat = np.concatenate([
        _line_scatterers(-10, cx - 10, -11.0, 1.0, (0.3, 5.0), 6.0, rng, 0.6),
        _line_scatterers(-10, cx - 10, 13.0, 1.0, (0.3, 5.0), 6.0, rng, 0.6),
        _line_scatterers(cx + 10, cx + 80, -11.0, 1.0, (0.3, 5.0), 6.0, rng, 0.6),
        _line_scatterers(cx + 10, cx + 80, 13.0, 1.0, (0.3, 5.0), 6.0, rng, 0.6),
    ])

    def ego(t):   # approach, stop at the line, wait, then proceed
        if t < 2.0:
            v = 8.0
        elif t < 6.0:
            v = 8.0 - 2.0 * (t - 2.0)
        elif t < 9.0:
            v = 0.0
        else:
            v = min(6.0, 2.0 * (t - 9.0))
        return max(v, 0.0), 0.0

    return Scenario("intersection", duration, actors, scat, ego)


SCENARIOS = {"highway": build_highway, "urban": build_urban, "intersection": build_intersection}


# --------------------------------------------------------------------------------------
# Radar measurement simulation
# --------------------------------------------------------------------------------------

class RadarSimulator:
    def __init__(self, sensor_cfg: Dict, seed: int = 0):
        self.cfg = sensor_cfg
        self.rng = np.random.default_rng(seed)
        self.dt = 1.0 / sensor_cfg["frame_rate_hz"]
        self.mount = np.array(sensor_cfg["mount_xyz"], dtype=float)
        self.fov_az = np.deg2rad(sensor_cfg["fov_azimuth_deg"])
        self.fov_el = np.deg2rad(sensor_cfg["fov_elevation_deg"])
        self.max_range = sensor_cfg["max_range"]
        self.snr_k = 85.0          # link-budget constant: SNR = RCS + K - 40 log10(r)
        self.snr_detect = 5.0      # sensor CFAR-like detection threshold (dB)

    # ---- helpers ----------------------------------------------------------------------
    def _sensor_pose(self, ego: EgoState) -> SensorPose:
        c, s = np.cos(ego.yaw), np.sin(ego.yaw)
        mx, my = c * self.mount[0] - s * self.mount[1], s * self.mount[0] + c * self.mount[1]
        vx = ego.speed * c - ego.yaw_rate * my
        vy = ego.speed * s + ego.yaw_rate * mx
        return SensorPose(ego.x + mx, ego.y + my, self.mount[2], ego.yaw + self.cfg.get("mount_yaw", 0.0), vx, vy)

    def _in_fov(self, r, az, el):
        return (r > 0.3) & (r < self.max_range) & (np.abs(az) < self.fov_az) & (np.abs(el) < self.fov_el)

    def _object_points(self, a: Actor, sp: SensorPose):
        rng = self.rng
        phys = CLASS_PHYSICS[a.cls]
        l, w, h = a.dims
        cx_s, cy_s = sp.to_sensor(np.array([a.x]), np.array([a.y]))
        rc = float(np.hypot(cx_s[0], cy_s[0]))
        if rc > self.max_range + 8 or rc < 1.0:
            return None
        if abs(np.arctan2(cy_s[0], cx_s[0])) > self.fov_az + 0.3:
            return None
        lam = phys["density"] * 7.0 * np.clip(25.0 / max(rc, 1.0), 0.3, 3.0)
        n = rng.poisson(lam)
        if n == 0:
            return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros(0)
        cyaw, syaw = np.cos(a.yaw), np.sin(a.yaw)
        # faces in the object frame: (centre offset, normal, tangent, face length)
        faces = [((l / 2, 0), (1, 0), (0, 1), w), ((-l / 2, 0), (-1, 0), (0, 1), w),
                 ((0, w / 2), (0, 1), (1, 0), l), ((0, -w / 2), (0, -1), (1, 0), l)]
        vis, weights = [], []
        for off, nrm, tan, flen in faces:
            fcx = a.x + cyaw * off[0] - syaw * off[1]
            fcy = a.y + syaw * off[0] + cyaw * off[1]
            nx, ny = cyaw * nrm[0] - syaw * nrm[1], syaw * nrm[0] + cyaw * nrm[1]
            dx, dy = fcx - sp.x, fcy - sp.y
            d = np.hypot(dx, dy)
            cosang = -(nx * dx + ny * dy) / max(d, 1e-6)
            if cosang > 0.02:
                vis.append((off, tan, flen))
                weights.append(flen * (0.3 + cosang))
        if not vis:
            return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros(0)
        weights = np.array(weights) / np.sum(weights)
        choice = rng.choice(len(vis), size=n, p=weights)
        pts = np.zeros((n, 3))
        for k, (off, tan, flen) in enumerate(vis):
            m = choice == k
            cnt = int(m.sum())
            if cnt == 0:
                continue
            u = rng.uniform(-flen / 2, flen / 2, cnt)
            ox = off[0] + tan[0] * u + rng.normal(0, 0.08, cnt)
            oy = off[1] + tan[1] * u + rng.normal(0, 0.08, cnt)
            pts[m, 0] = a.x + cyaw * ox - syaw * oy
            pts[m, 1] = a.y + syaw * ox + cyaw * oy
            pts[m, 2] = rng.uniform(0.15, h * (0.85 if a.cls not in ("Pedestrian", "StaticObject") else 1.0), cnt)
        # velocity of every scattering point: rigid body + micro-Doppler
        rx, ry = pts[:, 0] - a.x, pts[:, 1] - a.y
        vx = a.vx - a.yaw_rate * ry
        vy = a.vy + a.yaw_rate * rx
        if phys["micro"] > 0 and a.speed > 0.05:
            if a.cls == "Pedestrian":
                extra = rng.normal(0, phys["micro"] * max(a.speed, 0.4), n)
            else:   # wheels / limbs on a subset of points
                extra = np.where(rng.random(n) < 0.3, rng.uniform(-1, 1, n) * phys["micro"] * a.speed * 2, 0.0)
            vx = vx + extra * np.cos(a.yaw)
            vy = vy + extra * np.sin(a.yaw)
        rcs = rng.normal(phys["rcs"], 3.5, n)
        vel = np.stack([vx, vy], axis=1)
        return pts, vel, rcs

    # ---- main --------------------------------------------------------------------------
    def run(self, scenario: Scenario) -> List[Frame]:
        rng, dt = self.rng, self.dt
        n_frames = int(round(scenario.duration / dt))
        ego = EgoState(0.0, 0.0, 0.0, *scenario.ego_profile(0.0))
        sig_r = self.cfg["sigma_range"]
        sig_az = np.deg2rad(self.cfg["sigma_azimuth_deg"])
        sig_el = np.deg2rad(self.cfg["sigma_elevation_deg"])
        sig_vr = self.cfg["sigma_radial_velocity"]
        yaw_rate_bias = rng.normal(0, 0.002)
        frames: List[Frame] = []
        for k in range(n_frames):
            t = k * dt
            speed, yr = scenario.ego_profile(t)
            ego.speed, ego.yaw_rate = speed, yr
            ego.odom_speed = speed * (1 + rng.normal(0, 0.01)) + rng.normal(0, 0.05)
            ego.odom_yaw_rate = yr + yaw_rate_bias + rng.normal(0, 0.003)
            sp = self._sensor_pose(ego)

            all_xyz, all_vel, all_rcs, all_lab = [], [], [], []
            boxes = []
            for a in scenario.actors:
                out = self._object_points(a, sp)
                if out is None:
                    continue
                pts, vel, rcs = out
                all_xyz.append(pts); all_vel.append(vel); all_rcs.append(rcs)
                all_lab.append(np.full(len(pts), a.id))
                # angular footprint for occlusion
                corners = _corners(a)
                csx, csy = sp.to_sensor(corners[:, 0], corners[:, 1])
                az = np.arctan2(csy, csx)
                rng_min = float(np.min(np.hypot(csx, csy)))
                boxes.append((a.id, az.min(), az.max(), rng_min, a.dims[2]))
            # static environment scatterers
            sc = scenario.scatterers
            sx, sy = sp.to_sensor(sc[:, 0], sc[:, 1])
            rr = np.hypot(sx, sy)
            m = (sx > 0.5) & (rr < self.max_range) & (np.abs(np.arctan2(sy, sx)) < self.fov_az + 0.05)
            m &= rng.random(len(sc)) < 0.35 * np.clip(30.0 / np.maximum(rr, 1.0), 0.4, 1.5)
            all_xyz.append(sc[m, :3]); all_vel.append(np.zeros((m.sum(), 2)))
            all_rcs.append(sc[m, 3] + rng.normal(0, 2.0, m.sum())); all_lab.append(np.full(m.sum(), LABEL_BACKGROUND))

            xyz = np.concatenate(all_xyz) if all_xyz else np.zeros((0, 3))
            vel = np.concatenate(all_vel); rcs = np.concatenate(all_rcs); lab = np.concatenate(all_lab)
            # to sensor frame
            xs, ys = sp.to_sensor(xyz[:, 0], xyz[:, 1])
            zs = xyz[:, 2] - sp.z
            r, az, el = cartesian_to_spherical(xs, ys, zs)
            # occlusion: points behind a closer object's angular footprint are mostly lost
            keep = np.ones(len(r), bool)
            for (oid, amin, amax, rmin, oh) in boxes:
                if amax - amin > np.pi:
                    continue
                behind = (az > amin) & (az < amax) & (r > rmin + 1.0) & (lab != oid) & (xyz[:, 2] < oh + 0.3)
                keep &= ~(behind & (rng.random(len(r)) < 0.9))
            # radial velocity (positive = moving away)
            ux, uy, uz = xs / np.maximum(r, 1e-6), ys / np.maximum(r, 1e-6), zs / np.maximum(r, 1e-6)
            vs = sp.velocity_in_sensor()
            c, s = np.cos(sp.yaw), np.sin(sp.yaw)
            vxs = c * vel[:, 0] + s * vel[:, 1] - vs[0]
            vys = -s * vel[:, 0] + c * vel[:, 1] - vs[1]
            vr = vxs * ux + vys * uy
            snr = rcs + self.snr_k - 40 * np.log10(np.maximum(r, 1.0)) + rng.normal(0, 2.0, len(r))
            keep &= self._in_fov(r, az, el) & (snr > self.snr_detect)
            r, az, el, vr, rcs, snr, lab = r[keep], az[keep], el[keep], vr[keep], rcs[keep], snr[keep], lab[keep]

            # multipath ghosts: same Doppler and azimuth, longer path
            obj_idx = np.where(lab > 0)[0]
            gm = obj_idx[rng.random(len(obj_idx)) < 0.04]
            g_r = r[gm] * rng.uniform(1.3, 1.9, len(gm))
            g = (g_r, az[gm] + rng.normal(0, 0.02, len(gm)), el[gm], vr[gm], rcs[gm] - 8,
                 snr[gm] - 10)
            # false alarms
            nfa = rng.poisson(8)
            fa_az = rng.uniform(-self.fov_az, self.fov_az, nfa)
            fa_r = rng.uniform(2, self.max_range, nfa)
            fa_static_vr = -(vs[0] * np.cos(fa_az) + vs[1] * np.sin(fa_az))
            fa = (fa_r, fa_az, rng.normal(0, 0.04, nfa), fa_static_vr + rng.normal(0, 4, nfa),
                  rng.normal(-10, 5, nfa), rng.uniform(5, 12, nfa))
            r = np.concatenate([r, g[0], fa[0]]); az = np.concatenate([az, g[1], fa[1]])
            el = np.concatenate([el, g[2], fa[2]]); vr = np.concatenate([vr, g[3], fa[3]])
            rcs = np.concatenate([rcs, g[4], fa[4]]); snr = np.concatenate([snr, g[5], fa[5]])
            lab = np.concatenate([lab, np.full(len(gm) + nfa, LABEL_CLUTTER)])

            # measurement noise in the native (spherical) domain
            n = len(r)
            r = r + rng.normal(0, sig_r, n)
            az = az + rng.normal(0, sig_az, n)
            el = el + rng.normal(0, sig_el, n)
            vr = vr + rng.normal(0, sig_vr, n)
            x, y, z = spherical_to_cartesian(r, az, el)
            pts = make_points(n)
            pts["x"], pts["y"], pts["z"] = x, y, z
            pts["range"], pts["azimuth"], pts["elevation"] = r, az, el
            pts["radial_velocity"], pts["rcs"], pts["snr"], pts["timestamp"] = vr, rcs, snr, t

            # object-level ground truth for everything inside the field of view
            objects = []
            for a in scenario.actors:
                ox, oy = sp.to_sensor(np.array([a.x]), np.array([a.y]))
                orr = float(np.hypot(ox[0], oy[0]))
                oaz = float(np.arctan2(oy[0], ox[0]))
                if not (0.5 < orr < self.max_range and abs(oaz) < self.fov_az):
                    continue
                pm = lab == a.id
                objects.append(GTObject(
                    id=a.id, cls=a.cls, x=a.x, y=a.y, z=a.dims[2] / 2, length=a.dims[0], width=a.dims[1],
                    height=a.dims[2], yaw=a.yaw, vx=a.vx, vy=a.vy, num_points=int(pm.sum()),
                    mean_rcs=float(rcs[pm].mean()) if pm.any() else float("nan"),
                    mean_radial_velocity=float(vr[pm].mean()) if pm.any() else float("nan")))
            frames.append(Frame(k, t, pts, lab.astype(np.int32), objects,
                                EgoState(ego.x, ego.y, ego.yaw, ego.speed, ego.yaw_rate, ego.odom_speed,
                                         ego.odom_yaw_rate), sp, {"scenario": scenario.name}))
            # advance the world
            for a in scenario.actors:
                a.step(t, dt, rng)
            ego.yaw = wrap_angle(ego.yaw + ego.yaw_rate * dt)
            ego.x += ego.speed * np.cos(ego.yaw) * dt
            ego.y += ego.speed * np.sin(ego.yaw) * dt
        return frames


def _corners(a: Actor) -> np.ndarray:
    from .geometry import box_corners_2d
    return box_corners_2d(a.x, a.y, a.dims[0], a.dims[1], a.yaw)


def simulate_sequence(scenario: str, seed: int, sensor_cfg: Dict, duration: float = 15.0) -> List[Frame]:
    rng = np.random.default_rng(seed)
    sc = SCENARIOS[scenario](rng, duration)
    return RadarSimulator(sensor_cfg, seed=seed + 1000).run(sc)
