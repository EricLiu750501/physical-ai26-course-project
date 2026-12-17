"""Consolidate robust-collection batches into an exact-size LeRobot dataset, read it back, check every episode's
last frame against the official in-box ranges, and verify coverage with my_specs (object pose + lighting)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("baseline_finalize", "/mnt/d/IsaacSim/Task3/collection100/finalize.py")
base = importlib.util.module_from_spec(_spec)  # readback, build
_spec.loader.exec_module(base)

ROOT = base.ROOT
DATASETS = base.DATASETS
PROJECT = Path("/home/user/physical_final/physical-ai26-course-project")
SPECS = [PROJECT / "my_specs/object_pose.ttl", PROJECT / "my_specs/image_augmentation.ttl"]
# eval/toy_blocks_collection_eval.py success term, in the storage box frame (box at (3.0, 0.8, 0.36348), yaw +90 deg)
BOX = np.array([3.0, 0.8, 0.36348])
RANGES = ((-0.1425, 0.1332), (-0.0959, 0.0932), (0.0, 0.11))


def official_in_box(root: Path) -> dict:
    """Approximation of the official success term on each episode's last frame. The dataset does not record the box
    pose, so the box is assumed to stay at its initial pose. It does not: the 0.1 kg box is pushed and turned during
    placement, so episodes flagged here can still pass the official term (all 11 flagged robust100_v1 episodes show
    every block inside the box on the last front-camera frame). Since state machine v6 the exact term, with the actual
    box pose, gates saving; this check is informational only."""
    columns = ["episode_index", "frame_index", *(f"object_position.{o}" for o in base.OBJECTS)]
    table = pq.read_table(sorted((root / "data").rglob("*.parquet")), columns=columns).to_pandas()
    last = table.sort_values("frame_index").groupby("episode_index").tail(1).sort_values("episode_index")
    passed, failed = 0, []
    for _, row in last.iterrows():
        ok = True
        for name in base.OBJECTS:
            d = np.asarray(row[f"object_position.{name}"]) - BOX
            local = (d[1], -d[0], d[2])  # world -> box frame for a +90 deg yaw
            ok &= all(low < v < high for v, (low, high) in zip(local, RANGES))
        passed += int(ok)
        if not ok:
            failed.append(int(row["episode_index"]))
    lengths = table.groupby("episode_index").size()
    return {"episodes": int(len(last)), "note": "box assumed at its initial pose (not recorded); informational",
            "official_in_box_last_frame": passed, "failed_episodes": failed,
            "frames_per_episode": {"min": int(lengths.min()), "median": float(lengths.median()), "max": int(lengths.max())}}


def verify(dataset: Path, report: Path) -> None:
    stores = report / "stores"
    if not (stores / dataset.name).exists():
        subprocess.run([sys.executable, "scripts/store.py", "ingest", "--dataset", str(dataset), "--stores", str(stores),
                        "--task", "HCIS-ToyBlocksCollection-SingleArm-v0"], check=True, cwd=PROJECT)
    with (report / "verify_my_specs.log").open("w", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, "scripts/store.py", "verify", "--store", str(stores / dataset.name),
                                 "--spec", *map(str, SPECS), "--format", "text"], stdout=log, stderr=subprocess.STDOUT, cwd=PROJECT)
    if result.returncode not in (0, 1):
        raise RuntimeError("Coverage verification failed to run.")
    for spec in SPECS:
        (report / spec.name).write_bytes(spec.read_bytes())
    print((report / "verify_my_specs.log").read_text(encoding="utf-8"), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--target", type=int, required=True)
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(2)
    manifest = json.loads((ROOT / "collection_robust" / args.name / "manifest.json").read_text(encoding="utf-8-sig"))
    manifest["target"] = args.target
    output = DATASETS / args.name
    report = ROOT / "verification" / args.name
    if output.exists():
        verification = base.readback(output, output.name, args.target)
    else:
        with tempfile.TemporaryDirectory(prefix=".task3-merge-", dir=output.parent) as temp:
            stage = base.build(manifest, output, Path(temp))
            verification = base.readback(stage, output.name, args.target)
            stage.rename(output)
    report.mkdir(parents=True, exist_ok=True)
    verification["official_check"] = official_in_box(output)
    verification["sources"] = manifest["source_datasets"]
    (report / "dataset_readback.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps(verification["official_check"]), flush=True)
    verify(output, report)
    print(f"[Ready] {verification['episodes']} episodes, {verification['frames']} frames in {output}", flush=True)


if __name__ == "__main__":
    main()
