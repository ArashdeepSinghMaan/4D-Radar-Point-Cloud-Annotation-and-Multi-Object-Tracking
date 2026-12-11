#!/usr/bin/env python3
"""Simulate the train / val / test sequences and write them in the project dataset format."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from radar4d.config import load_config  # noqa: E402
from radar4d.dataset import (export_for_annotator, export_sequence, write_calibration,  # noqa: E402
                             write_metadata)
from radar4d.simulator import simulate_sequence  # noqa: E402

SPLITS = {"train": [1, 2, 3], "val": [11], "test": [21, 22, 23]}
SCENES = ["highway", "urban", "intersection"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/dataset")
    ap.add_argument("--duration", type=float, default=15.0)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = Path(args.out)
    scenes = []
    k = 0
    t0 = time.time()
    for split, seeds in SPLITS.items():
        for seed in seeds:
            for scene in SCENES:
                k += 1
                name = f"sequence_{k:03d}"
                frames = simulate_sequence(scene, seed, cfg["sensor"], args.duration)
                export_sequence(frames, root, name, scene)
                n_pts = sum(len(f.points) for f in frames)
                ids = {o.id for f in frames for o in f.objects if o.num_points > 0}
                scenes.append({"sequence": name, "split": split, "scene_type": scene, "seed": seed,
                               "frames": len(frames), "duration_s": args.duration, "points": n_pts,
                               "annotated_tracks": len(ids), "weather": "clear"})
                if split == "test" and scene == "urban" and seed == SPLITS["test"][0]:
                    export_for_annotator(frames, root.parent / "annotator_sample_urban.json", stride=1, max_frames=60)
                print(f"{name} {split:5s} {scene:12s} seed={seed:3d} frames={len(frames)} points={n_pts}")
    write_calibration(root, cfg["sensor"])
    write_metadata(root, scenes)
    print(f"done in {time.time() - t0:.1f}s -> {root}")


if __name__ == "__main__":
    main()
