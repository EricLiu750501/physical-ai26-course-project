"""Check a local V8 release against its SHA256SUMS and probe both cameras with LeRobot."""

import argparse
import hashlib
import json
from pathlib import Path


# Hash of each release's SHA256SUMS, also shared by the offline ZIP.
RELEASES = {
    "train": (189, "1baae2ec8434d6b8d6a83d573e55163adcf0383bf61f2a5d6072e86f1522331a"),
    "val": (22, "c01f406e3050b55edf8e1a9f77f4f35d70d2a2e8aeccbb56124fee3cab740eec"),
}


def verify_manifest(root, role="train"):
    root = root.resolve()
    locations = (
        root / "SHA256SUMS",
        root.parent / "verification/SHA256SUMS",
        root.parent.parent.parent / "verification" / root.name / "SHA256SUMS",
    )
    manifest = next((p for p in locations if p.is_file()), None)
    if manifest is None:
        raise FileNotFoundError(
            "Missing SHA256SUMS. Keep the ZIP's verification folder next to the dataset or complete the Hub download."
        )
    contents = manifest.read_bytes()
    count, fingerprint = RELEASES[role]
    if hashlib.sha256(contents).hexdigest() != fingerprint:
        raise ValueError(
            f"Unexpected V8 {role} manifest. Check role and download path."
        )
    print(f"Checking {count} {role} files against the V8 release...", flush=True)
    entries = {}
    for line in contents.decode("utf-8").splitlines():
        digest, rel = line.split("  ", 1)
        path = root / rel
        if not path.resolve().is_relative_to(root.resolve()) or rel in entries:
            raise ValueError(f"Unsafe or duplicate path: {rel}")
        with path.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != digest:
                raise ValueError(f"File differs from the release: {rel}")
        entries[rel] = digest
    required = {"meta/info.json", "meta/stats.json", "meta/tasks.parquet"}
    actual = {
        p.relative_to(root).as_posix()
        for sub in ("data", "videos", "meta")
        for p in (root / sub).rglob("*")
        if p.is_file() and p.suffix in {".parquet", ".json", ".mp4"}
    }
    if (
        actual != set(entries)
        or len(entries) != count
        or not required.issubset(entries)
    ):
        raise ValueError(
            "Unexpected or missing release files. Use a separate folder for each split."
        )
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
        print("Files verified:", verify_manifest(root, args.role), flush=True)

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
