# Results

All numbers below come from `results/*.json`, produced by `scripts/run_experiments.py` on the
**test split**: 9 sequences, 1,350 frames (10 Hz, 15 s each), 112,147 radar points, 10,560
evaluated ground-truth boxes and 385 ground-truth tracks. Figures are in `results/figures/`.

> **Read this first: the data is simulated.** No raw 4D-radar recordings could be downloaded in
> the build environment, so every sequence comes from the project's own radar simulator
> (`radar4d/simulator.py`). The simulator models the effects that make radar hard: sparse
> points (about 1/r), visible-face reflections, occlusion, spherical-domain noise,
> micro-Doppler, RCS/SNR, guard-rail and facade returns, false alarms, multipath ghosts and
> noisy odometry. Treat the numbers as a **baseline you can reproduce and ablate**, not as
> real-world performance. Running on View-of-Delft or nuScenes radar is the next step.

## Protocol

| Item | Setting |
|---|---|
| Splits | train 9 seq (seeds 1–3) · val 3 seq (seed 11, used for all tuning) · test 9 seq (seeds 21–23, reported only) |
| Scenes | highway (25 m/s ego, lane change), urban (parked cars, pedestrians, cyclists, lead vehicle), intersection (ego stops; crossing traffic is perpendicular to the line of sight) |
| Match criterion | BEV centre distance ≤ 2 m (nuScenes-style), one-to-one Hungarian matching |
| Evaluated GT | objects with **≥ 2 radar points** in that frame, range ≤ 100 m. GT in view with fewer points is *ignore*: predictions on it are neither TP nor FP |
| "Moving objects" benchmark | GT speed > 0.5 m/s versus tracks flagged dynamic; static GT is ignore |
| Tracking metrics | CLEAR-MOT (MOTA, MOTP in m, IDSW, Frag, MT/ML), IDF1, HOTA (TrackEval algorithm with similarity = 1 − d/2 m) |
| Hardware | 2-core cloud VM, Python 3.13, a single thread for the pipeline |

## Headline numbers (test split)

| | Detection P / R / F1 | MOTA | HOTA | IDF1 | IDSW | Frag | Velocity MAE |
|---|---|---|---|---|---|---|---|
| **All annotated objects** | 0.737 / 0.735 / 0.736 | 0.470 | 0.472 | 0.633 | 178 | 231 | 0.60 m/s |
| **Moving objects** | 0.741 / 0.632 / 0.682 | 0.428 | 0.461 | 0.603 | 122 | 176 | 0.67 m/s |

More detail (all objects unless stated otherwise):

- **Localisation:** MOTP is 0.50 m. Mean 3D IoU of matched detections is 0.49, and 79 % of
  matches have 3D IoU ≥ 0.25. Range MAE is 0.27 m.
- **Doppler:** the ego-compensated radial-velocity error per detection is 0.24 m/s. Track
  speed MAE is 0.37 m/s.
- **Static/dynamic classification:** 90.4 % from Doppler on a single detection, 93.5 % at
  track level, where Doppler is combined with the Kalman velocity. Tracking fixes most
  tangential movers, which have near-zero Doppler.
- **Ego velocity:** estimated from Doppler with RANSAC gated by odometry. Mean error is
  0.118 m/s and p95 is 0.39 m/s.
- **Classes:** 93.6 % of matched detections get the right class. The cluster classifier
  reaches 0.865 accuracy over all 12,419 test clusters, including background.
- **Mostly tracked / mostly lost:** 116 / 137 of 385 GT tracks.

### Per scene

| Scene | Det F1 | MOTA | HOTA | IDF1 | IDSW | Ego-velocity error |
|---|---|---|---|---|---|---|
| Highway | 0.571 | 0.285 | 0.424 | 0.520 | 24 | 0.172 m/s |
| Urban | 0.780 | 0.501 | 0.511 | 0.708 | 43 | 0.060 m/s |
| Intersection | 0.814 | 0.586 | 0.461 | 0.631 | 111 | 0.121 m/s |

Highway is the hardest scene for detection: targets are long and far away, and returns from
the guard-rails line up with the vehicles. Intersection has the most identity switches:
crossing traffic is perpendicular to the line of sight, so Doppler gives almost no velocity
information there.

![BEV snapshot](results/figures/fig_bev_snapshot.png)

## Ablations (moving-object benchmark)

![Ablations](results/figures/fig_ablations.png)

| Variant | MOTA | HOTA | IDF1 | IDSW | Vel. MAE | Main effect |
|---|---|---|---|---|---|---|
| **Full pipeline** | **0.428** | **0.461** | **0.603** | 122 | 0.67 | |
| DBSCAN on x,y,z (no Doppler) | 0.408 | 0.402 | 0.550 | 198 | 0.88 | Adjacent objects merge, so IDSW rises 62 % |
| No ego-motion compensation | −0.280 | 0.115 | 0.181 | 542 | 6.28 | The whole static world looks dynamic |
| Ego velocity from odometry only | 0.438 | 0.462 | 0.607 | 122 | 0.64 | Equal to Doppler+odometry here (see note) |
| Ego velocity from Doppler only | 0.283 | 0.379 | 0.492 | 194 | 1.38 | RANSAC locks onto traffic on the highway |
| Kalman filter without Doppler measurement | 0.318 | 0.401 | 0.539 | 215 | 1.69 | Velocity converges slowly, so association fails |
| Kalman filter + heading box re-fit | 0.428 | 0.468 | 0.602 | 118 | 0.69 | Small HOTA gain on test; hurt on val, so left off |
| No classifier / no background rejection | 0.265 | 0.274 | 0.529 | 146 | 0.73 | Guard-rail and clutter tracks: many false positives |
| `min_hits = 1` | 0.405 | 0.460 | 0.598 | 169 | 0.81 | More false-positive tracks and more IDSW |

Findings:

1. **Doppler is used three times and pays off each time.**
   - In clustering it gives +5.9 HOTA points and −38 % identity switches.
   - In the Kalman update it gives +11 MOTA points and 2.5× lower velocity error.
   - In ego-motion compensation, without which nothing works.
2. **Doppler-only ego-motion is fragile in dense traffic.** On the highway most returns come
   from vehicles moving with the ego vehicle. The largest RANSAC consensus set is then that
   traffic, and the median error reaches 22.8 m/s. Rejecting hypotheses more than 1.5 m/s
   from odometry fixes it. In this simulator the odometry is already good (1 % scale noise),
   so the Doppler refinement does not beat odometry alone. Its value would show with biased
   or slipping odometry, which is not simulated yet.
3. **Background rejection matters as much as the tracker.** A 17-feature random forest
   trained on clusters labelled from the point-level annotations removes most guard-rail,
   facade and ghost clusters.

![Ego velocity](results/figures/fig_ego_velocity.png)

## Range dependence

| Range | Detection recall | Track recall | GT boxes |
|---|---|---|---|
| 0–25 m | 0.847 | 0.817 | 6,430 |
| 25–50 m | 0.669 | 0.599 | 2,581 |
| 50–75 m | 0.439 | 0.350 | 1,095 |
| 75–100 m | 0.238 | 0.095 | 454 |

Beyond 75 m most objects return 2–3 points, which is too few for a confirmed track.

![Range](results/figures/fig_range_recall.png)

## Classification

![Confusion](results/figures/fig_confusion.png)

- Cars (0.95 recall), pedestrians (0.96) and bicycles (0.88) are reliable.
- Trucks and buses are confused with each other: the RCS and extent of a partly visible
  12 m bus look like those of an 8.5 m truck.
- Motorcycles are often called cars (0.44).
- The most important features are mean RCS, mean |compensated Doppler| and min/max RCS.

## Latency (single thread)

| Stage | Mean | p95 |
|---|---|---|
| Preprocessing | 0.19 ms | 0.26 ms |
| Ego-motion (RANSAC) | 1.44 ms | 1.79 ms |
| DBSCAN | 1.36 ms | 1.79 ms |
| Objects + classifier | 8.12 ms | 10.56 ms |
| Tracking | 1.58 ms | 3.00 ms |
| **End-to-end** | **12.7 ms** | **16.7 ms** |

- Throughput is **78.6 FPS** on one core (CPU use 99 % of one core), against a target of
  > 20 FPS. Peak RSS is 318 MB.
- The end-to-end budget is < 50 ms. The worst single frame took 130 ms, a one-off warm-up of
  the forest. Every other frame stayed inside the budget (p95 16.7 ms).
- The forest takes most of the time: about 100 trees through scikit-learn per frame. A C++ or
  ONNX port, or a smaller model, is the obvious next speed-up.
- These timings come from the Python library, not through ROS 2.

![Latency](results/figures/fig_latency.png)

## Known limitations

- **Simulated data only.** The real-sensor gaps are not modelled: Doppler ambiguity and
  aliasing, angular resolution limits that merge neighbouring targets, elevation multipath
  from the road and weather.
- **Fragmentation:** 470 predicted track IDs versus 385 GT tracks. Long vehicles split into
  several clusters, and births near existing tracks are only partly suppressed.
- **Constant-velocity model:** turning vehicles at the intersection lose track. An IMM or CTRV
  model is the next step.
- **ROS 2 package not run:** `ros2/` was written but not built or run, because no ROS 2 was
  available.
- **No fusion:** the radar–camera fusion prototype (Phase 6) has not started.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/generate_dataset.py      # ~40 s, writes data/dataset (deterministic seeds)
python scripts/run_experiments.py       # ~5 min, writes results/*.json
python scripts/make_figures.py          # results/figures/*.png
python -m pytest -q tests               # 10 tests
```
