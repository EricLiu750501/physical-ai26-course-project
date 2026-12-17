"""Hand xy offset from the green block as a function of hand height, demonstrations vs rollouts.

Shows where on the way down the rollout path leaves the demonstration path: already at hover height
(perception / early bias) or only near the grasp (closed-loop drift during the descent).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import sys
sys.path.insert(0, "/mnt/d/IsaacSim/Task3/diagnose_long")
from grasp_pose_check import fk  # noqa: E402

LEVELS_CM = (30, 25, 20, 16, 13, 11)  # hand height above the block root


def at_levels(dz_cm, dxy_cm, steps):
    """First time (going down) the hand passes each level: (dx, dy, step)."""
    out = {}
    for lv in LEVELS_CM:
        idx = np.where(dz_cm <= lv)[0]
        if len(idx):
            i = idx[0]
            out[lv] = (float(dxy_cm[i, 0]), float(dxy_cm[i, 1]), int(steps[i]))
    return out


def demo(dataset, until_frame=345):
    files = sorted(Path(dataset, "data").rglob("*.parquet"))
    t = pq.read_table(files, columns=["episode_index", "frame_index", "observation.state", "object_position.green_block"])
    ep = t["episode_index"].to_numpy()
    fr = t["frame_index"].to_numpy()
    st = np.stack(t["observation.state"].to_numpy(zero_copy_only=False)).astype(float)
    ob = np.stack(t["object_position.green_block"].to_numpy(zero_copy_only=False)).astype(float)
    res = []
    for e in np.unique(ep):
        sel = np.where(ep == e)[0]
        sel = sel[np.argsort(fr[sel])][100:until_frame + 1]
        hand = np.array([fk(q)[0] for q in st[sel, :7]])
        d = (hand - ob[sel]) * 100
        res.append(at_levels(d[:, 2], d[:, :2], fr[sel]))
    return res


def rollout(trace):
    lines = []
    with open(trace, encoding="utf-8") as f:
        for line in f:
            try:
                lines.append(json.loads(line))
            except json.JSONDecodeError:
                break
    n_env = next(l for l in lines if l["type"] == "header")["num_envs"]
    rounds = {}
    for l in lines:
        if l["type"] == "sample":
            rounds.setdefault(l["round"], []).append(l)
    res = []
    for r, rows in rounds.items():
        for e in range(n_env):
            v = [s for s in rows if not s["done"][e] and 60 <= s["step"]]
            # until the first close command
            cut = next((i for i, s in enumerate(v) if s["gripper_action"][e] < 0), len(v))
            v = v[:cut + 1]
            hand = np.array([s["hand_env"][e] for s in v])
            obj = np.array([s["object_env"][e][0] for s in v])
            d = (hand - obj) * 100
            lv = at_levels(d[:, 2], d[:, :2], np.array([s["step"] for s in v]))
            res.append({"round": r, "env": e, "levels": lv,
                        "grasped": None})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="/mnt/d/IsaacSim/Task3/datasets/local/task3_baseline100_v1")
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    report = {"levels_cm": LEVELS_CM, "demo": {}, "rollout": {}}
    d = demo(args.dataset)
    print("hand xy minus green block (cm) when the hand first descends to each height above the block root")
    print("demo (100 episodes): median dx, dy [p05..p95 of dy], median frame")
    for lv in LEVELS_CM:
        rows = [x[lv] for x in d if lv in x]
        a = np.array(rows)
        report["demo"][lv] = {"dx_median": float(np.median(a[:, 0])), "dy_median": float(np.median(a[:, 1])),
                              "dy_p05": float(np.percentile(a[:, 1], 5)), "dy_p95": float(np.percentile(a[:, 1], 95)),
                              "frame_median": float(np.median(a[:, 2])), "n": len(a)}
        r = report["demo"][lv]
        print(f"  {lv:2d} cm: dx {r['dx_median']:+.2f} dy {r['dy_median']:+.2f} [{r['dy_p05']:+.2f}..{r['dy_p95']:+.2f}] frame {r['frame_median']:.0f}")
    for trace in args.traces:
        case = Path(trace).name.split(".")[0]
        rows = rollout(trace)
        report["rollout"][case] = rows
        print(f"rollout {case}: median over episodes (dx, dy, step)")
        for lv in LEVELS_CM:
            a = np.array([x["levels"][lv] for x in rows if lv in x["levels"]])
            if len(a):
                print(f"  {lv:2d} cm: dx {np.median(a[:, 0]):+.2f} dy {np.median(a[:, 1]):+.2f} [{np.percentile(a[:, 1], 5):+.2f}..{np.percentile(a[:, 1], 95):+.2f}] step {np.median(a[:, 2]):.0f} n={len(a)}")
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
