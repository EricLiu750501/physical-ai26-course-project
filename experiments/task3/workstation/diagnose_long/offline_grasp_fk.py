"""Offline precision of the policy near each grasp, in centimetres of hand target position.

For demonstration frames before each gripper-close onset, predict the 50-step action chunk and map
predicted and recorded joint targets through Franka FK: the difference is how far the commanded hand
target is from the demonstration's (env frame, cm). A mean far from 0 is a bias; RMS is the spread.
Runs on CPU so it does not compete with a simulator on the GPU.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/mnt/d/IsaacSim/Task3/diagnose_act")
sys.path.insert(0, "/mnt/d/IsaacSim/Task3/diagnose_long")
from offline_chunk_check import CAMS, HELDOUT_DS, TRAIN_DS, decode_frames, load_checkpoint, load_table, predict  # noqa: E402
from grasp_pose_check import fk  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata  # noqa: E402

OBJECTS = ("green_block", "blue_block", "red_block")
OFFSETS = (-100, -75, -50, -25, 0)  # frames relative to the close onset
CHUNK = 50


def collect(root, episodes, label):
    meta = LeRobotDatasetMetadata("local/" + root.name, root=root)
    table = load_table(root)
    samples = []
    for ep in episodes:
        actions, states = table[ep]
        n = len(actions)
        g = actions[:, 7]
        onsets = [i for i in range(1, n) if g[i] < 0 <= g[i - 1]][:3]
        pts = [(c + o, k, o, c) for k, c in enumerate(onsets) for o in OFFSETS]
        frames = {key: decode_frames(meta, root, ep, key, [p[0] for p in pts])[0] for key in CAMS}
        for f, k, o, c in pts:
            idx = np.minimum(np.arange(f, f + CHUNK), n - 1)
            samples.append({"split": label, "episode": ep, "object": OBJECTS[k], "offset": o, "close": c,
                            "frame": f, "state": states[f], "chunk": actions[idx],
                            "images": {key: frames[key][f] for key in CAMS}})
        print(f"[{label}] episode {ep}: onsets {onsets}", flush=True)
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/mnt/d/IsaacSim/Task3/evaluation/task3_act_baseline100_long_v1/checkpoint")
    ap.add_argument("--train_episodes", default="0,11,22,33,44,55,66,77,88,99")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(8)
    train = collect(TRAIN_DS, [int(x) for x in args.train_episodes.split(",")], "train")
    held_meta = LeRobotDatasetMetadata("local/" + HELDOUT_DS.name, root=HELDOUT_DS)
    held = collect(HELDOUT_DS, list(range(held_meta.total_episodes)), "heldout")
    policy, pre, post = load_checkpoint(args.ckpt, "cpu")
    report = {"ckpt": args.ckpt, "device": "cpu", "rows": []}
    for samples in (train, held):
        pred = predict(policy, pre, post, samples, batch_size=8)
        for s, p in zip(samples, pred):
            rec = s["chunk"]
            row = {k: s[k] for k in ("split", "episode", "object", "offset", "close", "frame")}
            for k in (0, 24):
                dp = (fk(p[k, :7])[0] - fk(rec[k, :7])[0]) * 100
                row[f"k{k}_cm"] = [float(x) for x in dp]
            # where the predicted chunk first closes vs the recording (steps from this frame)
            pc = np.where(p[:, 7] < 0)[0]
            rc = np.where(rec[:, 7] < 0)[0]
            row["pred_close_k"] = int(pc[0]) if len(pc) else None
            row["rec_close_k"] = int(rc[0]) if len(rc) else None
            report["rows"].append(row)
    rows = report["rows"]
    summary = {}
    print("hand-target error, predicted - demonstration (cm), mean (bias) / RMS, frames close-50..close:")
    for split in ("train", "heldout"):
        for obj in OBJECTS:
            for k in (0, 24):
                sel = [r for r in rows if r["split"] == split and r["object"] == obj and r["offset"] >= -50]
                d = np.array([r[f"k{k}_cm"] for r in sel])
                if not len(d):
                    continue
                mean, rms = d.mean(0), np.sqrt((d ** 2).mean(0))
                summary[f"{split}/{obj}/k{k}"] = {"n": len(d), "mean_xyz_cm": mean.tolist(), "rms_xyz_cm": rms.tolist()}
                print(f"  {split:7s} {obj:11s} k{k:<2d} n={len(d):2d} bias x {mean[0]:+.2f} y {mean[1]:+.2f} z {mean[2]:+.2f}"
                      f" | rms x {rms[0]:.2f} y {rms[1]:.2f} z {rms[2]:.2f}")
    print("predicted vs recorded first close step within the chunk (offset -25 and -50):")
    for obj in OBJECTS:
        for off in (-50, -25):
            sel = [r for r in rows if r["object"] == obj and r["offset"] == off]
            pairs = [(r["pred_close_k"], r["rec_close_k"]) for r in sel]
            print(f"  {obj:11s} offset {off}: (pred, rec) {pairs}")
    report["summary"] = summary
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
