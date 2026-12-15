"""Check a local V8 release against its SHA256SUMS and probe both cameras with LeRobot."""

import argparse
import hashlib
import json
from pathlib import Path


def verify_manifest(root):
    entries = {}
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, rel = line.split("  ", 1)
        path = root / rel
        if not path.resolve().is_relative_to(root.resolve()) or rel in entries:
            raise ValueError(f"Unsafe or duplicate path: {rel}")
        with path.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != digest:
                raise ValueError(f"File differs from the release: {rel}")
        entries[rel] = digest
    required = {"meta/info.json", "meta/stats.json", "meta/tasks.parquet"}
    if not required.issubset(entries):
        raise ValueError("Incomplete manifest")
    return len(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--role", choices=["train", "val"], default="train")
    parser.add_argument(
        "--hash", action="store_true", help="Read and check every file before decoding"
    )
    args = parser.parse_args()
    root = args.root.resolve()
    expected = {"train": (1004, 3076975), "val": (106, 322883)}[args.role]
    info = json.loads((root / "meta/info.json").read_text())
    if (info["total_episodes"], info["total_frames"]) != expected or info["fps"] != 60:
        raise ValueError(
            "Unexpected dataset or split. Do not use the validation set for training."
        )
    if args.hash:
        print("Files verified:", verify_manifest(root), flush=True)

    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(
        f"local/task3_v8_team_{args.role}", root=root, video_backend="pyav"
    )
    if len(ds) != expected[1] or ds.num_episodes != expected[0]:
        raise ValueError("Episode/frame mismatch")
    for i in (0, len(ds) // 2, len(ds) - 1):
        sample = ds[i]
        for key, shape in {
            "action": (8,),
            "observation.state": (9,),
            "observation.images.front": (3, 480, 640),
            "observation.images.wrist": (3, 480, 640),
        }.items():
            if (
                tuple(sample[key].shape) != shape
                or not torch.isfinite(sample[key]).all()
            ):
                raise ValueError(f"Invalid {key} at {i}")
        if not sample["task"].strip():
            raise ValueError(f"Missing task at {i}")
    print(f"OK {args.role} {ds.num_episodes} episodes / {len(ds)} frames / {ds.fps} Hz")


if __name__ == "__main__":
    main()
