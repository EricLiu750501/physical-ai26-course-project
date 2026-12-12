"""How much of each demonstration phase the arm stands still, from the recorded joint states.

Phases follow the state machine's fixed durations (hover 250, approach 100, grasp 30, lift 100,
move 250, lower 50, release 30 per object); recorded frame = state-machine step - 5.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

PHASES = ("hover", "approach", "grasp", "lift", "move", "lower", "release")
DURATIONS = (250, 100, 30, 100, 250, 50, 30)
OFFSET = 5
STILL = 2e-4  # rad per frame (0.012 rad/s at 60 fps), L2 over 7 arm joints


def phase_of(frames: np.ndarray) -> np.ndarray:
    bounds = np.cumsum(DURATIONS * 3)
    step = frames + OFFSET
    idx = np.searchsorted(bounds, step, side="right")
    return np.minimum(idx, len(bounds) - 1)


def runs(mask: np.ndarray) -> list[int]:
    out, n = [], 0
    for m in mask:
        if m:
            n += 1
        elif n:
            out.append(n)
            n = 0
    if n:
        out.append(n)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="/mnt/d/IsaacSim/Task3/datasets/local/task3_baseline100_v1")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    files = sorted(Path(args.dataset, "data").rglob("*.parquet"))
    table = pq.read_table(files, columns=["episode_index", "frame_index", "observation.state", "action"])
    ep = table["episode_index"].to_numpy()
    fr = table["frame_index"].to_numpy()
    state = np.stack(table["observation.state"].to_numpy(zero_copy_only=False)).astype(np.float64)
    action = np.stack(table["action"].to_numpy(zero_copy_only=False)).astype(np.float64)

    per_phase = {name: {"frames": 0, "still": 0, "lead_rad": []} for name in PHASES}
    longest = {name: [] for name in PHASES}
    whole_runs = []
    for e in np.unique(ep):
        sel = np.where(ep == e)[0]
        sel = sel[np.argsort(fr[sel])]
        q = state[sel, :7]
        a = action[sel, :7]
        speed = np.linalg.norm(np.diff(q, axis=0), axis=1)
        frames = fr[sel][:-1]
        ph = phase_of(frames) % 7
        lead = np.linalg.norm(a[:-1] - q[:-1], axis=1)
        still = speed < STILL
        whole_runs += runs(still)
        for k, name in enumerate(PHASES):
            m = ph == k
            per_phase[name]["frames"] += int(m.sum())
            per_phase[name]["still"] += int((still & m).sum())
            per_phase[name]["lead_rad"].append(lead[m])
            # longest still run inside each occurrence of this phase (3 objects)
            idx = np.where(m)[0]
            if len(idx):
                splits = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
                for block in splits:
                    r = runs(still[block])
                    longest[name].append(max(r) if r else 0)

    result = {"still_threshold_rad_per_frame": STILL, "phases": {}}
    for name in PHASES:
        lead = np.concatenate(per_phase[name]["lead_rad"])
        result["phases"][name] = {
            "frames": per_phase[name]["frames"],
            "still_fraction": per_phase[name]["still"] / max(per_phase[name]["frames"], 1),
            "longest_still_run_frames_median": float(np.median(longest[name])),
            "longest_still_run_frames_p90": float(np.percentile(longest[name], 90)),
            "action_minus_state_l2_median_rad": float(np.median(lead)),
        }
    whole = np.array(whole_runs)
    result["still_runs_over_25_frames"] = int((whole > 25).sum())
    result["still_runs_over_50_frames"] = int((whole > 50).sum())
    result["still_frames_total_fraction"] = float(sum(p["still"] for p in per_phase.values()) / sum(p["frames"] for p in per_phase.values()))
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, v in result["phases"].items():
        print(f"{name:9s} still {v['still_fraction']:.2f}  longest-still median {v['longest_still_run_frames_median']:.0f} p90 {v['longest_still_run_frames_p90']:.0f}  |a-q| median {v['action_minus_state_l2_median_rad']:.4f}")
    print("runs >25 frames:", result["still_runs_over_25_frames"], " >50:", result["still_runs_over_50_frames"], " total still fraction:", round(result["still_frames_total_fraction"], 3))


if __name__ == "__main__":
    main()
