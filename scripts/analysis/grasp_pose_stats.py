"""Where is the hand, in the block's frame, when the gripper closes on a block?

Compares rollout traces (outputs/rollout/<stamp>.trace/) with state-machine grasps (outputs/sm_check/*.jsonl).
Prints aggregates only.

Usage: python scripts/analysis/grasp_pose_stats.py --block green_block --trace <dir> [--trace <dir> ...] [--smcheck <jsonl>]
"""
import argparse
import json
from pathlib import Path

import numpy as np


def quat_inv_apply(q, v):
    # q: (4,) wxyz, v: (3,) -> rotate v by inverse of q
    w, x, y, z = q
    qv = np.array([-x, -y, -z])
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def yaw(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def stats(name, arr):
    arr = np.asarray(arr)
    if len(arr) == 0:
        return f"{name}: n=0"
    m = arr.mean(0)
    s = arr.std(0)
    return f"{name}: n={len(arr)} mean [{', '.join(f'{v:+.1f}' for v in np.atleast_1d(m))}] std [{', '.join(f'{v:.1f}' for v in np.atleast_1d(s))}]"


def trace_grasps(tdir, bi, open_w=0.075, near_xy=0.06, settle_s=0.5):
    meta = json.loads((tdir / "meta.json").read_text())
    out = {"closed": [], "none": 0, "width_after": [], "lifted": [], "yaw_drift": [], "t_close": []}
    for f in sorted(tdir.glob("ep*.npz")):
        d = np.load(f)
        t, ee, w, pos, quat = d["t"], d["ee"], d["width"], d["obj_pos"][:, bi], d["obj_quat"][:, bi]
        near = np.linalg.norm(ee[:, :2] - pos[:, :2], axis=1) < near_xy
        idx = np.where(near & (w < open_w))[0]
        if len(idx) == 0:
            out["none"] += 1
            continue
        i0 = idx[0]
        i1 = min(len(t) - 1, i0 + int(round(settle_s / meta["sample_period_s"])))
        rel = quat_inv_apply(quat[i1], ee[i1] - pos[i1]) * 100.0
        lifted = (pos[i1:, 2].max() - pos[0, 2]) > 0.03
        out["closed"].append((rel, lifted))
        out["width_after"].append(w[i1] * 100)
        out["yaw_drift"].append(abs(np.angle(np.exp(1j * (yaw(quat[i1]) - yaw(quat[0]))))))
        out["t_close"].append(t[i0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", default="green_block")
    ap.add_argument("--trace", action="append", type=Path, default=[])
    ap.add_argument("--smcheck", type=Path)
    a = ap.parse_args()
    for tdir in a.trace:
        meta = json.loads((tdir / "meta.json").read_text())
        bi = meta["objects"].index(a.block)
        o = trace_grasps(tdir, bi)
        rel_ok = [r for r, l in o["closed"] if l]
        rel_bad = [r for r, l in o["closed"] if not l]
        wa = np.array(o["width_after"])
        lifted = np.array([l for _, l in o["closed"]], bool)
        print(f"== {tdir.name} {a.block}: closed near block {len(o['closed'])}, never closed near it {o['none']}, lifted >3cm {lifted.sum()}")
        if len(o["t_close"]):
            print(f"   first close at t mean {np.mean(o['t_close']):.1f} s (min {np.min(o['t_close']):.1f}, max {np.max(o['t_close']):.1f})")
        print("   " + stats("hand in block frame cm, lifted", rel_ok))
        print("   " + stats("hand in block frame cm, not lifted", rel_bad))
        if len(wa):
            print(f"   finger width 0.5 s after close cm: lifted {np.round(wa[lifted], 1).tolist()[:8]}  not lifted median {np.median(wa[~lifted]) if (~lifted).any() else float('nan'):.1f} (<1 = closed on nothing: {(wa[~lifted] < 1).sum()})")
            print(f"   block yaw change by then rad: median {np.median(o['yaw_drift']):.2f}, >0.2 in {(np.array(o['yaw_drift']) > 0.2).sum()}")
    if a.smcheck:
        rel, wid = [], []
        for line in a.smcheck.read_text().splitlines():
            r = json.loads(line)
            b = r["blocks"].get(a.block)
            if b and b.get("grasp") and b.get("verdict") == "ok":
                rel.append(b["grasp"]["hand_in_obj_cm"])
                wid.append(b["grasp"]["finger_width_cm"])
        print(f"== state machine ({a.smcheck.name}) successful {a.block} grasps")
        print("   " + stats("hand in block frame cm", rel) + f"  finger width cm median {np.median(wid) if wid else float('nan'):.2f}")


if __name__ == "__main__":
    main()
