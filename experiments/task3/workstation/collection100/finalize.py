"""Consolidate verified Task 3 recording batches into an exact-size LeRobot dataset."""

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
from lerobot.datasets.aggregate import aggregate_datasets
from lerobot.datasets.dataset_tools import delete_episodes
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ROOT = Path("/mnt/d/IsaacSim/Task3")
DATASETS = ROOT / "datasets" / "local"
CAMERAS = ("observation.images.front", "observation.images.wrist")
OBJECTS = ("green_block", "blue_block", "red_block")
COUNTS = {"action": 8, "observation.state": 9, **{f"object_position.{name}": 3 for name in OBJECTS}}


def readback(root: Path, name: str, target: int) -> dict:
    data = pq.read_table(sorted((root / "data").rglob("*.parquet")), columns=["index", "episode_index", "frame_index", *COUNTS])
    episodes = pq.read_table(
        sorted((root / "meta" / "episodes").rglob("*.parquet")),
        columns=["episode_index", "length", "dataset_from_index", "dataset_to_index"],
    ).to_pylist()
    episodes.sort(key=lambda episode: episode["episode_index"])
    dataset = LeRobotDataset(repo_id=f"local/{name}", root=root, video_backend="pyav")
    if dataset.meta.total_episodes != target or len(episodes) != target or len(dataset) != len(data):
        raise ValueError("Episode or frame totals are inconsistent.")
    if dataset.fps != 60 or data["index"].to_pylist() != list(range(len(data))):
        raise ValueError("Unexpected sampling rate or non-contiguous global frame index.")
    for key, width in COUNTS.items():
        values = np.asarray(data[key].to_pylist())
        if values.shape != (len(data), width) or not np.isfinite(values).all():
            raise ValueError(f"Invalid frame data for {key}.")

    previous_end = 0
    checked = []
    for episode_id, episode in enumerate(episodes):
        start, end = episode["dataset_from_index"], episode["dataset_to_index"]
        indices = data["episode_index"].slice(start, end - start).to_numpy()
        if (
            episode["episode_index"] != episode_id or start != previous_end
            or end - start != episode["length"] or not 3 <= end - start <= len(data)
            or end > len(data) or not (indices == episode_id).all()
            or data["frame_index"][start].as_py() != 0
            or data["frame_index"][end - 1].as_py() != end - start - 1
        ):
            raise ValueError(f"Invalid episode metadata for {episode_id}.")
        samples = [dataset[index] for index in (start, (start + end) // 2, end - 1)]
        for key in CAMERAS:
            for sample in samples:
                video = sample[key]
                if tuple(video.shape) != (3, 480, 640) or not torch.isfinite(video).all() or video.std().item() < 0.01:
                    raise ValueError(f"Invalid video frame for episode {episode_id}, {key}.")
            if (samples[0][key] - samples[1][key]).abs().mean().item() <= 0.0001:
                raise ValueError(f"Static video for episode {episode_id}, {key}.")
        checked.append({"episode_index": episode_id, "frames": end - start})
        previous_end = end
        if (episode_id + 1) % 10 == 0 or episode_id + 1 == target:
            print(f"[Readback] {episode_id + 1}/{target} episodes checked", flush=True)
    if previous_end != len(dataset):
        raise ValueError("Episode metadata does not span all data.")
    return {"episodes": target, "frames": len(dataset), "fps": dataset.fps, "cameras": list(CAMERAS), "samples_per_camera_episode": 3, "readback": checked}


def build(manifest: dict, output: Path, temporary: Path) -> Path:
    remaining = manifest["target"]
    ids, sources = [], []
    for source in manifest["source_datasets"]:
        if remaining <= 0:
            break
        name, count = source["name"], source["successful"]
        if count <= 0 or Path(name).name != name:
            raise ValueError(f"Invalid source {source}.")
        root = DATASETS / name
        repo_id = f"local/{name}"
        if count > remaining:
            dataset = LeRobotDataset(repo_id=repo_id, root=root, video_backend="pyav")
            root = temporary / "trimmed-last-batch"
            repo_id = "local/task3_baseline100_last_batch"
            delete_episodes(dataset, list(range(remaining, count)), root, repo_id)
        ids.append(repo_id)
        sources.append(root)
        remaining -= min(count, remaining)
    if remaining:
        raise ValueError(f"Still missing {remaining} successful episodes.")
    stage = temporary / output.name
    aggregate_datasets(repo_ids=ids, aggr_repo_id=f"local/{output.name}", roots=sources, aggr_root=stage)
    return stage


def verify_coverage(dataset: Path, report: Path) -> None:
    spec = ROOT / "verification/task3_baseline_seed456_v1/object_pose_id_default_diagnostic.ttl"
    ingest = [
        sys.executable, "scripts/store.py", "ingest", "--dataset", str(dataset),
        "--stores", str(report / "stores"), "--task", "HCIS-ToyBlocksCollection-SingleArm-v0",
    ]
    subprocess.run(ingest, check=True)
    args = [
        sys.executable, "scripts/store.py", "verify",
        "--store", str(report / "stores" / dataset.name), "--spec", str(spec),
        "--json", str(report / "object_pose_report.json"), "--format", "text",
    ]
    with (report / "object_pose_report.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(args, stdout=log)
    if result.returncode not in (0, 1) or not (report / "object_pose_report.json").is_file():
        raise RuntimeError("Coverage verification did not generate a report.")
    print((report / "object_pose_report.log").read_text(encoding="utf-8"), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("manifest.json"))
    parser.add_argument("--output", type=Path, default=DATASETS / "task3_baseline100_v1")
    parser.add_argument("--report", type=Path, default=ROOT / "verification/task3_baseline100_v1")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    torch.set_num_threads(2)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    if args.output.exists():
        verification = readback(args.output, args.output.name, manifest["target"])
    else:
        with tempfile.TemporaryDirectory(prefix=".task3-merge-", dir=args.output.parent) as temp:
            stage = build(manifest, args.output, Path(temp))
            verification = readback(stage, args.output.name, manifest["target"])
            stage.rename(args.output)

    args.report.mkdir(parents=True, exist_ok=True)
    (args.report / "dataset_readback.json").write_text(json.dumps(verification, indent=2) + "\n")
    verify_coverage(args.output, args.report)
    print(f"[Ready] {verification['episodes']} episodes, {verification['frames']} frames in {args.output}", flush=True)


if __name__ == "__main__":
    main()
