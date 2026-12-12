"""Per-episode failure analysis of run_task3_diagnostic_v2.py traces.

For each case: <case>.trace.jsonl + <case>_episodes.jsonl in the diagnostics directory.
Episode index = round * num_envs + env (rollout.py rounds run num_envs episodes in lockstep).
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

LIFT_M = 0.03       # object counts as lifted when 3 cm above its rest height
LANDED_M = 0.01     # back within 1 cm of rest height
STALL_STEPS = 120   # 2 s window
STALL_MOVE_M = 0.01


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def analyze_case(trace_path, episodes_path):
    lines = load(trace_path)
    header = next(l for l in lines if l["type"] == "header")
    objects = header["objects"]
    n_env = header["num_envs"]
    period = header["sample_every_steps"]
    status = {l["episode"]: l["status"] for l in load(episodes_path) if l.get("type") == "episode"}
    done = {(l["round"], l["env"]): l for l in lines if l["type"] == "done"}
    samples = {}
    for l in lines:
        if l["type"] == "sample":
            samples.setdefault(l["round"], []).append(l)

    episodes = []
    for r, rows in sorted(samples.items()):
        for e in range(n_env):
            idx = r * n_env + e
            if idx not in status:
                continue
            valid = [s for s in rows if not s["done"][e]]
            steps = np.array([s["step"] for s in valid])
            obj = np.array([s["object_env"][e] for s in valid])          # T x 3 x 3
            inbox = np.array([s["in_box"][e] for s in valid], dtype=bool)  # T x 3
            hand = np.array([s["hand_env"][e] for s in valid])            # T x 3
            grip = np.array([s["gripper_action"][e] for s in valid])
            q = np.array([s["arm_joint_pos"][e] for s in valid])
            a = np.array([s["arm_action"][e] for s in valid])
            early = (steps >= 30) & (steps <= 90)
            rest_z = np.median(obj[early, :, 2], axis=0)
            # blocks spawn at z=0.45 and fall onto the table during the first steps: ignore that
            lifted = (obj[:, :, 2] > rest_z + LIFT_M) & (steps >= 60)[:, None]

            per_obj = {}
            for j, name in enumerate(objects):
                lift_idx = np.where(lifted[:, j])[0]
                info = {"lifted": bool(len(lift_idx)), "in_box_end": bool(inbox[-1, j]),
                        "first_lift_step": int(steps[lift_idx[0]]) if len(lift_idx) else None,
                        "drops_outside_box": 0}
                # each lifted -> landed transition: where did it land
                was = False
                for t in range(len(steps)):
                    if lifted[t, j]:
                        was = True
                    elif was and obj[t, j, 2] < rest_z[j] + LANDED_M + 0.06 and not inbox[t, j] and obj[t, j, 2] < rest_z[j] + LANDED_M:
                        info["drops_outside_box"] += 1
                        was = False
                    elif was and inbox[t, j]:
                        was = False
                per_obj[name] = info

            # gripper close events
            closes = []
            for t in range(1, len(grip)):
                if grip[t] < 0 <= grip[t - 1]:
                    free = [j for j in range(len(objects)) if not inbox[t, j]]
                    dist = [float(np.linalg.norm(hand[t, :2] - obj[t, j, :2])) for j in free]
                    near = free[int(np.argmin(dist))] if free else None
                    window = (steps > steps[t]) & (steps <= steps[t] + 150)
                    got = bool(near is not None and lifted[window, near].any())
                    closes.append({"step": int(steps[t]), "nearest": objects[near] if near is not None else None,
                                   "xy_cm": round(100 * min(dist), 1) if dist else None, "lifted_after": got,
                                   "hand_z_above_obj_cm": round(100 * float(hand[t, 2] - obj[t, near, 2]), 1) if near is not None else None})

            # stalls: hand moves < 1 cm in 2 s and gripper command unchanged
            stall_steps = 0
            w = STALL_STEPS // period
            for t in range(w, len(steps)):
                if np.linalg.norm(hand[t] - hand[t - w]) < STALL_MOVE_M and np.sign(grip[t]) == np.sign(grip[t - w]):
                    stall_steps += period
            n_box = int(inbox[-1].sum())
            d = done.get((r, e))
            ep = {
                "episode": idx, "status": status[idx], "end_step": int(d["step"]) if d else None,
                "blocks_in_box_end": n_box if status[idx] != "succeeded" else 3,
                "objects": per_obj, "close_events": closes,
                "stall_seconds": round(stall_steps / 60, 1),
                "track_err_l2_median": float(np.median(np.linalg.norm(a - q, axis=1))),
            }
            # failure stage of the first block not in the box at the end
            if status[idx] == "succeeded":
                ep["stage"] = "success"
            else:
                pending = [n for n in objects if not per_obj[n]["in_box_end"]]
                lifted_pending = [n for n in pending if per_obj[n]["lifted"]]
                if not any(c["lifted_after"] for c in closes) and not any(per_obj[n]["lifted"] for n in objects):
                    ep["stage"] = "never_lifted_any"
                elif lifted_pending:
                    ep["stage"] = "lifted_but_not_placed"
                else:
                    ep["stage"] = "next_block_not_lifted"
            episodes.append(ep)
    return header, episodes


def summarize(name, header, episodes):
    n = len(episodes)
    succ = sum(e["status"] == "succeeded" for e in episodes)
    boxes = Counter(e["blocks_in_box_end"] for e in episodes)
    stages = Counter(e["stage"] for e in episodes)
    closes = [c for e in episodes for c in e["close_events"]]
    near = [c for c in closes if c["xy_cm"] is not None and c["xy_cm"] <= 2.0]
    lift_rate = {o: sum(e["objects"][o]["lifted"] for e in episodes) for o in header["objects"]}
    box_rate = {o: sum(e["objects"][o]["in_box_end"] or e["status"] == "succeeded" for e in episodes) for o in header["objects"]}
    drops = sum(e["objects"][o]["drops_outside_box"] for e in episodes for o in header["objects"])
    xy = [c["xy_cm"] for c in closes if c["xy_cm"] is not None]
    return {
        "case": name, "lighting": header["lighting"], "damping": header["damping"],
        "success": f"{succ}/{n}",
        "blocks_in_box_at_end": {str(k): boxes.get(k, 0) for k in range(4)},
        "failure_stage": dict(stages),
        "objects_lifted_episodes": lift_rate,
        "objects_in_box_episodes": box_rate,
        "drops_outside_box": drops,
        "close_events": len(closes),
        "close_events_within_2cm": len(near),
        "close_events_lifting_object": sum(c["lifted_after"] for c in closes),
        "close_xy_cm_median": float(np.median(xy)) if xy else None,
        "stall_seconds_median": float(np.median([e["stall_seconds"] for e in episodes])),
        "track_err_l2_median": float(np.median([e["track_err_l2_median"] for e in episodes])),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="/mnt/d/IsaacSim/Task3/evaluation/task3_act_baseline100_long_v1/diagnostics")
    p.add_argument("--cases", default="original,damping,light")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    report = {"cases": [], "episodes": {}}
    for name in args.cases.split(","):
        trace = Path(args.dir, f"{name}.trace.jsonl")
        eps = Path(args.dir, f"{name}_episodes.jsonl")
        if not (trace.is_file() and eps.is_file()):
            print(f"[skip] {name}: missing files")
            continue
        header, episodes = analyze_case(trace, eps)
        s = summarize(name, header, episodes)
        report["cases"].append(s)
        report["episodes"][name] = episodes
        print(json.dumps(s, ensure_ascii=False))
        for e in episodes:
            objs = " ".join(f"{o[0]}:{'B' if v['in_box_end'] or e['status'] == 'succeeded' else ('L' if v['lifted'] else '-')}" for o, v in e["objects"].items())
            cl = "; ".join(f"{c['step']}@{c['nearest'][0] if c['nearest'] else '?'}{c['xy_cm']}cm{'+' if c['lifted_after'] else ''}" for c in e["close_events"][:6])
            print(f"  ep{e['episode']:02d} {e['status'][:4]} end={e['end_step']} box={e['blocks_in_box_end']} {objs} stall={e['stall_seconds']}s trk={e['track_err_l2_median']:.3f} | {e['stage']} | closes: {cl}")
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
