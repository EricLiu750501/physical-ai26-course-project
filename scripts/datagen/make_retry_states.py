"""Make the start states for retry demos: the moment after a grasp closed on nothing, for each of the three blocks.

A state is put together from real ones, so that it looks like a miss in the middle of an episode:

* Arm: the joint angles of a recorded demo at a random step between the lift and the moment the hand leaves the box
  again. While the demo holds the block, the state has the fingers closed on nothing. After the release it keeps the
  open fingers of the demo.
* Missed block: still at the place where that demo started, in half of the states pushed and turned a little, as missed
  blocks are in the rollouts.
* Earlier blocks: in the box, with poses copied from a successful rollout.
* Later blocks: where that demo started.

The recording config reads the file with ``start_from_missed_grasp_states``. CPU only, run it in ``.venv``:

    python scripts/datagen/make_retry_states.py --dataset datasets/<user>/<name> [...] \
        --rollout outputs/rollout/<stamp>.jsonl [...] --out <file>.json
"""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

BLOCKS = ("green_block", "blue_block", "red_block")
JOINTS = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
STEPS_PER_BLOCK = 810  # hover 250, approach 100, close 30, lift 100, move 250, lower 50, release 30
FIRST_STEP, RELEASE_STEP = 435, 785  # from a hand about 8 cm above the block to the end of the block's turn
SETTLED_STEP = 20  # the blocks fall onto the table during the first 14 steps
AREA = {"green_block": (3.20, 3.58, 0.65, 1.00), "blue_block": (3.22, 3.58, 0.65, 1.00), "red_block": (3.20, 3.58, 0.65, 1.00)}
MIN_DISTANCE = 0.08
PUSHED_SHARE, PUSH_SIGMA, PUSH_MAX = 0.5, 0.025, 0.06  # share of the states, then metres per axis
TURN_MAX = {"green_block": math.radians(45), "blue_block": math.radians(20), "red_block": math.radians(25)}


def turn(quat: list[float], yaw: float) -> list[float]:
    """Rotate a (w, x, y, z) quaternion about the world's vertical axis."""
    c, s = math.cos(yaw / 2), math.sin(yaw / 2)
    w, x, y, z = quat
    return [c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w]


def load_demos(roots: list[Path]) -> list[dict]:
    demos = []
    for root in roots:
        columns = ["episode_index", "frame_index", "observation.state", *(f"object_position.{b}" for b in BLOCKS)]
        data = pd.concat([pd.read_parquet(p, columns=columns) for p in sorted((root / "data").rglob("*.parquet"))])
        for episode, rows in data.groupby("episode_index"):
            rows = rows.sort_values("frame_index")
            if len(rows) != STEPS_PER_BLOCK * len(BLOCKS):
                continue  # a retry demo or another recording style
            demos.append({
                "name": f"{root.name}/{episode}",
                "joints": np.stack(rows["observation.state"].to_numpy()).astype(float),
                "start": {b: np.asarray(rows[f"object_position.{b}"].iloc[SETTLED_STEP], float) for b in BLOCKS},
            })
    return demos


def load_box_states(logs: list[Path]) -> tuple[dict[int, list], dict[str, list[float]]]:
    """Poses of the first n blocks at rest in the box, and the orientation of each block on the table."""
    in_box = {1: [], 2: []}
    upright = {b: [] for b in BLOCKS}
    for log in logs:
        ok = {e["episode"] for e in map(json.loads, filter(str.strip, log.read_text().splitlines()))
              if e["type"] == "episode" and e["status"] == "succeeded"}
        for path in sorted(log.with_suffix(".trace").glob("ep*.npz")):
            if int(path.stem[2:]) not in ok:
                continue
            z = np.load(path)
            pos, quat, inside = z["obj_pos"], z["obj_quat"], z["in_box"]
            end = min(len(pos), int(np.searchsorted(z["t"], float(z["end_t"]) + 1e-6)))
            for i, b in enumerate(BLOCKS):
                upright[b].append(quat[10, i])
            for n in (1, 2):
                rest = [i for i in range(10, end) if inside[i, :n].all() and not inside[i, n:].any()
                        and np.abs(pos[i, :n] - pos[i - 5, :n]).max() < 1e-3]
                if rest:
                    in_box[n].append([[*pos[rest[-1], k].tolist(), *quat[rest[-1], k].tolist()] for k in range(n)])
    return in_box, {b: np.median(np.array(q), axis=0).tolist() for b, q in upright.items()}


def make_state(demo: dict, missed: int, in_box: dict[int, list], upright: dict, rng: random.Random) -> dict | None:
    step = rng.randrange(FIRST_STEP, STEPS_PER_BLOCK)
    joints = demo["joints"][missed * STEPS_PER_BLOCK + step].copy()
    if step < RELEASE_STEP:
        joints[7:] = 0.0
    name = BLOCKS[missed]
    place, yaw = demo["start"][name].copy(), 0.0
    if rng.random() < PUSHED_SHARE:
        place[:2] += [max(-PUSH_MAX, min(PUSH_MAX, rng.gauss(0.0, PUSH_SIGMA))) for _ in range(2)]
        yaw = rng.uniform(-TURN_MAX[name], TURN_MAX[name])
    x0, x1, y0, y1 = AREA[name]
    others = [demo["start"][b][:2] for b in BLOCKS[missed + 1:]]
    if not (x0 <= place[0] <= x1 and y0 <= place[1] <= y1) or any(np.hypot(*(place[:2] - o)) < MIN_DISTANCE for o in others):
        return None
    poses = list(rng.choice(in_box[missed])) if missed else []
    poses.append([*place.tolist(), *turn(upright[name], yaw)])
    poses += [[*demo["start"][b].tolist(), *upright[b]] for b in BLOCKS[missed + 1:]]
    return {
        "demo": demo["name"],
        "step": step,
        "joint_pos": [round(float(v), 4) for v in joints],
        "block_pose": [[round(float(v), 4) for v in pose] for pose in poses],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, nargs="+", required=True, help="LeRobot dataset folders (round 5 style)")
    parser.add_argument("--rollout", type=Path, nargs="+", required=True, help="rollout logs with traces")
    parser.add_argument("--per_block", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    demos = load_demos(args.dataset)
    in_box, upright = load_box_states(args.rollout)
    print(f"{len(demos)} demos, {len(in_box[1])} and {len(in_box[2])} box states with one and two blocks")
    lists = []
    for missed, name in enumerate(BLOCKS):
        found: list[dict] = []
        order: list[dict] = []
        while len(found) < args.per_block:
            if not order:  # every demo once before any demo a second time
                order = rng.sample(demos, len(demos))
            state = make_state(order.pop(), missed, in_box, upright, rng)
            if state is not None:
                found.append(state)
        lists.append(found)
        turned = sum(s["block_pose"][missed][3:] != [round(v, 4) for v in upright[name]] for s in found)
        print(f"{name}: {len(found)} states from {len({s['demo'] for s in found})} demos, {turned} with the block pushed")
    args.out.write_text(json.dumps({
        "about": "Start states for retry demos, one list per missed block. Made by scripts/datagen/make_retry_states.py. "
                 "Positions in metres in the env frame, block_pose is x y z qw qx qy qz.",
        "made_from": [p.name for p in args.dataset] + [p.stem for p in args.rollout],
        "seed": args.seed,
        "joints": JOINTS,
        "blocks": list(BLOCKS),
        "states": lists,
    }, separators=(",", ":")) + "\n")
    print(f"{args.out}: {args.out.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
