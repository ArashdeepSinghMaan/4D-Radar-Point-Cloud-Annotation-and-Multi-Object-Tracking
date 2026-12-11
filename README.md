# 4D Radar Point-Cloud Annotation and Multi-Object Tracking

This project builds a radar-first perception pipeline. It takes raw 4D radar points
(x, y, z, Doppler, RCS, SNR) and turns them into annotated datasets, Doppler-aware object
detections, ego-motion-compensated static/dynamic labels and persistent multi-object tracks.
It also includes the evaluation and benchmarking around them.

**Headline result (simulated test split, 1,350 frames):**

| Objects | MOTA | HOTA | IDF1 | Detection F1 |
|---|---|---|---|---|
| All annotated objects | 0.470 | 0.472 | 0.633 | 0.736 |
| Moving objects | 0.428 | 0.461 | 0.603 | 0.682 |

- Static/dynamic accuracy is 93.5 % at track level.
- Ego velocity from Doppler has a mean error of 0.12 m/s.
- The pipeline runs at **12.7 ms/frame (79 FPS) on one CPU core**.

See **[RESULTS.md](RESULTS.md)** for the protocol, ablations, figures and limitations. The data
is produced by the included radar simulator, because no real recordings were available to
this build.

![BEV snapshot](results/figures/fig_bev_snapshot.png)

## Pipeline

```text
radar points ─► gating + outlier removal ─► ego velocity (odometry-gated Doppler RANSAC)
            ─► Doppler compensation ─► DBSCAN on [x, y, w_z·z, w_v·v_r,comp]
            ─► cluster features ─► random-forest class + background rejection
            ─► visible-surface box completion ─► Kalman filter [x, y, vx, vy] with Doppler update
            ─► Hungarian association (Mahalanobis + Doppler + RCS cost) ─► track lifecycle
```

| Spec section | Where it is |
|---|---|
| §3–5 measurement model, coordinates | `radar4d/types.py` (`POINT_DTYPE`, `SensorPose`), `radar4d/geometry.py` |
| §6, §17 Doppler and ego-motion | `radar4d/ego_motion.py`: RANSAC ego velocity, `v_r,comp = v_r + u·v_s` |
| §8–11, §24 annotation and dataset | `radar4d/dataset.py` (YAML per frame, point labels, calibration, metadata); `tools/annotator/annotator.html` |
| §12 preprocessing | `radar4d/preprocessing.py` |
| §13–14 DBSCAN with Doppler | `radar4d/clustering.py` |
| §15–16 objects, static/dynamic | `radar4d/objects.py` (features, classifier, L-shape box fit), `RadarObject` in `types.py` |
| §18–21 tracking | `radar4d/tracker.py`: KF with z = [x, y, v_r], H built from the line of sight; NEW → TENTATIVE → CONFIRMED → LOST → DELETED |
| §22–23 ROS 2 | `ros2/radar4d_msgs`, `ros2/radar4d_ros` (playback, preprocessor, clusterer, tracker nodes, launch file) |
| §25–26 evaluation and benchmarks | `radar4d/evaluation.py` (P/R/F1, 3D IoU, MOTA/MOTP/IDF1/HOTA/IDSW/Frag, range/velocity/radial-velocity MAE), `scripts/run_experiments.py` |

## Quick start

```bash
pip install -r requirements.txt
python scripts/generate_dataset.py     # 21 sequences: train / val / test, ~40 s
python scripts/run_experiments.py      # trains classifier, evaluates, runs ablations and latency (~5 min)
python scripts/make_figures.py
python -m pytest -q tests
```

Use as a library:

```python
from radar4d.config import load_config
from radar4d.dataset import load_sequence
from radar4d.objects import ObjectClassifier
from radar4d.pipeline import RadarPipeline

cfg = load_config()                                  # config/default.yaml
pipe = RadarPipeline(cfg, ObjectClassifier.load("results/classifier.pkl"))
for frame in load_sequence("data/dataset/sequences/sequence_011"):
    out = pipe.process(frame)                        # out.tracks, out.detections, out.timings_ms
```

## Annotation tool

`tools/annotator/annotator.html` is a single-file browser tool with no install. Open it and
load a sequence JSON (`radar4d.dataset.export_for_annotator`). The copy
`annotator_with_sample.html` has 60 frames of an urban test sequence built in.

- BEV and orbitable 3D views; points coloured by raw or ego-compensated Doppler, RCS or label.
- Click to select a box, drag to move it, `Q`/`E` to rotate, and edit every field.
- `N` + drag creates a box. It is fitted to the points with PCA heading, class-sized extents
  and velocity from Doppler.
- Per-box radar statistics: point count, RCS, raw and compensated Doppler, SNR.
- Point-level label assignment.
- `P` propagates boxes to the next frame with their IDs (temporal annotation).
- Export uses the project's object schema, with point labels per frame.

## Dataset format

```text
data/dataset/
├── sequences/sequence_001/{radar/000000.npy, annotations/000000.yaml, annotations/000000_points.npy, timestamps.txt}
├── calibration/radar.yaml
└── metadata/scenes.json
```

- Each `annotations/*.yaml` file holds a frame block (timestamp, sensor pose, ego state,
  object count, weather, scene type) and a list of objects in the spec's format: id, class,
  position, dimensions, yaw, velocity, and a radar block with mean_rcs,
  mean_radial_velocity and point_count.
- `data/sample_dataset/` ships one test sequence (urban) in this format. The full dataset is
  regenerated deterministically by `scripts/generate_dataset.py`.
- Point labels give the object id, `-1` for real but un-annotated background, or `-2` for
  clutter and multipath ghosts.

## ROS 2

```bash
colcon build --packages-select radar4d_msgs radar4d_ros
ros2 launch radar4d_ros radar_pipeline.launch.py dataset:=$PWD/data/dataset sequence:=sequence_011 \
    classifier:=$PWD/results/classifier.pkl
```

- Topics: `/radar/points → /radar/filtered_points → /radar/clusters, /radar/objects →
  /radar/tracked_objects, /radar/markers`, plus `/tf`, `/tf_static` and `/odom`.
- The nodes are thin wrappers around the tested `radar4d` library.
- They were **written but not built or run**: the development environment had no ROS 2.
  Expect small fixes on first build (Humble or Jazzy).

## Definition of Done status

| Item | Status |
|---|---|
| Radar point-cloud visualisation | done (annotator, figures) |
| Custom annotation tool | done |
| Structured radar dataset | done (simulated) |
| 3D object annotations | done |
| Doppler-aware clustering | done |
| Static/dynamic classification | done |
| Multi-object tracking | done |
| Persistent track IDs | done |
| Velocity estimation | done |
| Ego-motion compensation | done |
| Quantitative evaluation | done |
| Benchmarking | done |
| ROS 2 integration | code written, not run |
| Radar–camera fusion prototype | not started |

## Next steps

1. Add a loader for View-of-Delft or nuScenes radar and re-run the same evaluation on real
   data.
2. Replace the constant-velocity model with IMM or CTRV for turning traffic.
3. Merge cluster fragments of long vehicles using track-conditioned clustering.
4. Port the classifier to ONNX or C++.
5. Build and test the ROS 2 nodes; then start radar–camera fusion.
