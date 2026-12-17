"""Compare the hand pose at gripper close: demonstrations (FK from recorded joints) vs rollout traces.

Franka Panda forward kinematics (modified DH, Franka documentation) gives the panda_hand origin
(= flange, 0.107 m past joint 7) and yaw. The robot base sits at env (3.3, 0.35, 0.28) with yaw +90 deg.
The FK is validated against the simulator's panda_hand position stored in the traces.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DH = [  # a, d, alpha  (modified DH, theta = q_i)
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -math.pi / 2),
    (0.0, 0.316, math.pi / 2),
    (0.0825, 0.0, math.pi / 2),
    (-0.0825, 0.384, -math.pi / 2),
    (0.0, 0.0, math.pi / 2),
    (0.088, 0.0, math.pi / 2),
]
FLANGE_D = 0.107
BASE_POS = np.array([3.3, 0.35, 0.28])
BASE_YAW = math.pi / 2
OBJECTS = ("green_block", "blue_block", "red_block")
GRASP_XY_OFFSET = {"green_block": (-0.005, -0.01), "blue_block": (-0.04, 0.015), "red_block": (0.0, 0.0)}


def mdh(a, d, alpha, theta):
    ca, sa, ct, st = math.cos(alpha), math.sin(alpha), math.cos(theta), math.sin(theta)
    return np.array([
        [ct, -st, 0, a],
        [st * ca, ct * ca, -sa, -d * sa],
        [st * sa, ct * sa, ca, d * ca],
        [0, 0, 0, 1],
    ])


def fk(q):
    """panda_hand origin (env frame) and hand rotation matrix (env frame) for 7 joint angles."""
    T = np.eye(4)
    for (a, d, alpha), theta in zip(DH, q):
        T = T @ mdh(a, d, alpha, theta)
    T = T @ mdh(0.0, FLANGE_D, 0.0, 0.0)
    c, s = math.cos(BASE_YAW), math.sin(BASE_YAW)
    Rb = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    pos = BASE_POS + Rb @ T[:3, 3]
    R = Rb @ T[:3, :3]
    return pos, R


def finger_axis_yaw(R):
    """Yaw (env frame) of the axis the fingers open along (flange y rotated by the -45 deg hand mount)."""
    c, s = math.cos(-math.pi / 4), math.sin(-math.pi / 4)
    y_hand = R @ np.array([-s, c, 0.0])
    return math.atan2(y_hand[1], y_hand[0])


def wrap_pi_half(x):
    """Finger axis is symmetric under 180 deg: wrap to [-90, 90) deg."""
    return (x + math.pi / 2) % math.pi - math.pi / 2


def demo_grasps(dataset):
    files = sorted(Path(dataset, "data").rglob("*.parquet"))
    cols = ["episode_index", "frame_index", "observation.state", "action"] + [f"object_position.{o}" for o in OBJECTS]
    t = pq.read_table(files, columns=cols)
    ep = t["episode_index"].to_numpy()
    fr = t["frame_index"].to_numpy()
    st = np.stack(t["observation.state"].to_numpy(zero_copy_only=False)).astype(float)
    ac = np.stack(t["action"].to_numpy(zero_copy_only=False)).astype(float)
    ob = {o: np.stack(t[f"object_position.{o}"].to_numpy(zero_copy_only=False)).astype(float) for o in OBJECTS}
    out = []
    for e in np.unique(ep):
        sel = np.where(ep == e)[0]
        sel = sel[np.argsort(fr[sel])]
        g = ac[sel, 7]
        onsets = [i for i in range(1, len(sel)) if g[i] < 0 <= g[i - 1]]
        for k, i in enumerate(onsets[:3]):
            name = OBJECTS[k]
            pos, R = fk(st[sel[i], :7])
            prev, _ = fk(st[sel[max(i - 30, 0)], :7])
            o = ob[name][sel[i]]
            after = min(i + 30, len(sel) - 1)
            out.append({
                "episode": int(e), "object": name, "frame": int(i),
                "moved_prev_30_cm": 100 * float(np.linalg.norm(pos - prev)),
                "dx": pos[0] - o[0], "dy": pos[1] - o[1], "dz": pos[2] - o[2],
                "finger_yaw_deg": math.degrees(wrap_pi_half(finger_axis_yaw(R))),
                "fingers_after_30": float(st[sel[after], 7] + st[sel[after], 8]),
            })
    return out


def rollout_grasps(trace):
    lines = []
    with open(trace, encoding="utf-8") as f:
        for line in f:
            try:
                lines.append(json.loads(line))
            except json.JSONDecodeError:
                break
    samples = [l for l in lines if l["type"] == "sample"]
    n_env = next(l for l in lines if l["type"] == "header")["num_envs"]
    fk_err = []
    for s in samples[::50]:
        if s["step"] < 6:  # body poses are not refreshed yet right after a reset
            continue
        for e in range(n_env):
            if s["done"][e]:
                continue
            pos, _ = fk(np.array(s["arm_joint_pos"][e]))
            fk_err.append(np.linalg.norm(pos - np.array(s["hand_env"][e])))
    out = []
    by_round = {}
    for s in samples:
        by_round.setdefault(s["round"], []).append(s)
    for r, rows in by_round.items():
        for e in range(n_env):
            valid = [s for s in rows if not s["done"][e]]
            for t in range(1, len(valid)):
                if valid[t]["gripper_action"][e] < 0 <= valid[t - 1]["gripper_action"][e]:
                    s = valid[t]
                    hand = np.array(s["hand_env"][e])
                    objs = np.array(s["object_env"][e])
                    free = [j for j in range(3) if not s["in_box"][e][j]]
                    j = min(free, key=lambda j: np.linalg.norm(hand[:2] - objs[j, :2]))
                    _, R = fk(np.array(s["arm_joint_pos"][e]))
                    after = valid[min(t + 5, len(valid) - 1)]  # 5 samples = 30 steps
                    prev = np.array(valid[max(t - 5, 0)]["hand_env"][e])
                    out.append({
                        "round": r, "env": e, "step": s["step"], "object": OBJECTS[j],
                        "moved_prev_30_cm": 100 * float(np.linalg.norm(hand - prev)),
                        "dx": hand[0] - objs[j, 0], "dy": hand[1] - objs[j, 1], "dz": hand[2] - objs[j, 2],
                        "finger_yaw_deg": math.degrees(wrap_pi_half(finger_axis_yaw(R))),
                        "fingers_after_30": after["finger_opening_m"][e],
                    })
    return out, float(np.max(fk_err)), float(np.median(fk_err))


def stats(rows, key):
    v = np.array([r[key] for r in rows])
    return {"median": float(np.median(v)), "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)), "n": len(v)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="/mnt/d/IsaacSim/Task3/datasets/local/task3_baseline100_v1")
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    demo = demo_grasps(args.dataset)
    report = {"demo": {}, "rollout": {}}
    keys = ("dx", "dy", "dz", "finger_yaw_deg", "fingers_after_30", "moved_prev_30_cm", "frame")
    for name in OBJECTS:
        rows = [r for r in demo if r["object"] == name]
        report["demo"][name] = {k: stats(rows, k) for k in keys}
    for trace in args.traces:
        rows, err_max, err_med = rollout_grasps(trace)
        case = Path(trace).name.split(".")[0]
        report["rollout"][case] = {"fk_check_m": {"max": err_max, "median": err_med}, "closes": rows}
        print(f"[{case}] FK vs simulator panda_hand: median {100*err_med:.2f} cm, max {100*err_max:.2f} cm")
    print("demo grasp at close onset (hand - object), cm / deg / finger opening after 30 steps (m):")
    for name in OBJECTS:
        d = report["demo"][name]
        print(f"  {name:11s} dx {100*d['dx']['median']:+.1f} [{100*d['dx']['p05']:+.1f},{100*d['dx']['p95']:+.1f}]"
              f"  dy {100*d['dy']['median']:+.1f} [{100*d['dy']['p05']:+.1f},{100*d['dy']['p95']:+.1f}]"
              f"  dz {100*d['dz']['median']:+.1f} [{100*d['dz']['p05']:+.1f},{100*d['dz']['p95']:+.1f}]"
              f"  yaw {d['finger_yaw_deg']['median']:+.0f} [{d['finger_yaw_deg']['p05']:+.0f},{d['finger_yaw_deg']['p95']:+.0f}]"
              f"  fingers {d['fingers_after_30']['median']:.3f} [{d['fingers_after_30']['p05']:.3f},{d['fingers_after_30']['p95']:.3f}]"
              f"  moved30 {d['moved_prev_30_cm']['median']:.1f}cm [{d['moved_prev_30_cm']['p05']:.1f},{d['moved_prev_30_cm']['p95']:.1f}]"
              f"  frame {d['frame']['median']:.0f}")
    for case, v in report["rollout"].items():
        print(f"rollout {case}:")
        for r in v["closes"]:
            print(f"  r{r['round']} e{r['env']} step {r['step']:4d} {r['object']:11s} dx {100*r['dx']:+.1f} dy {100*r['dy']:+.1f} dz {100*r['dz']:+.1f}"
                  f" yaw {r['finger_yaw_deg']:+.0f} fingers {r['fingers_after_30']:.3f} moved30 {r['moved_prev_30_cm']:.1f}cm")
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
