"""Merge finished datasets (e.g. iteration-1 robust data + wide-layout additions) into one LeRobot dataset, read it
back, check the official in-box condition on every episode, and verify coverage with my_specs.
Usage: merge.py --name <output> --sources <dataset> <dataset> ..."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import tempfile
from pathlib import Path

import torch
from lerobot.datasets.aggregate import aggregate_datasets

_spec = importlib.util.spec_from_file_location("robust_finalize", "/mnt/d/IsaacSim/Task3/collection_robust/finalize.py")
fin = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fin)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--sources", nargs="+", required=True)
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(2)
    output = fin.DATASETS / args.name
    sources = []
    for name in args.sources:
        info = json.loads((fin.DATASETS / name / "meta" / "info.json").read_text())
        sources.append({"name": name, "successful": info["total_episodes"], "frames": info["total_frames"]})
    target = sum(s["successful"] for s in sources)
    if output.exists():
        verification = fin.base.readback(output, output.name, target)
    else:
        with tempfile.TemporaryDirectory(prefix=".task3-merge-", dir=output.parent) as temp:
            stage = Path(temp) / output.name
            aggregate_datasets(repo_ids=[f"local/{s['name']}" for s in sources], aggr_repo_id=f"local/{output.name}",
                               roots=[fin.DATASETS / s["name"] for s in sources], aggr_root=stage)
            verification = fin.base.readback(stage, output.name, target)
            stage.rename(output)
    report = fin.ROOT / "verification" / args.name
    report.mkdir(parents=True, exist_ok=True)
    verification["official_check"] = fin.official_in_box(output)
    verification["sources"] = sources
    (report / "dataset_readback.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps(verification["official_check"]), flush=True)
    fin.verify(output, report)
    print(f"[Ready] {verification['episodes']} episodes, {verification['frames']} frames in {output}", flush=True)


if __name__ == "__main__":
    main()
