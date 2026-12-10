"""Diagnose the Toy Blocks state machine block by block. Records nothing.

Runs ToyBlocksCollectionStateMachine on a task configuration (default: the
evaluation file) and, for every episode and block, logs:

- the start position (env frame);
- how far the hand is from its grasp target when the approach phase ends;
- the random grasp-yaw offset the state machine drew for the block;
- how high the block was lifted when the lift phase ends (above its resting height);
- whether the block is in the box right after its release, and at the end.

"In the box" is the task's own success test (the ``success`` termination of
the configuration, in the box frame). The state machine's own verdict
(``success_mask``, a world-frame +-12 cm test) is logged next to it, because
generate.py uses that one to decide which episodes to save.

Usage, in the simulator shell from the repository root:

    python scripts/datagen/sm_check.py --num_episodes 20 --num_envs 2 \
        --device cuda --enable_cameras --headless

    # the recording configuration instead of the evaluation file:
    python scripts/datagen/sm_check.py --task HCIS-ToyBlocksCollection-SingleArm-v0 ...

One JSON line per episode goes to --out (default outputs/sm_check/), and a
summary per block is printed at the end.
"""

import multiprocessing

if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import argparse
import json
import math
import os
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Per-block diagnosis of the Toy Blocks state machine.")
parser.add_argument(
    "--task",
    type=str,
    default="eval/toy_blocks_collection_eval.py",
    help="Gym id, evaluation .py file, or module:Class reference (as in rollout.py).",
)
parser.add_argument("--num_envs", type=int, default=1, help="Environments simulated in parallel.")
parser.add_argument("--num_episodes", type=int, default=10, help="Episodes over all envs, rounded up to whole rounds.")
parser.add_argument("--seed", type=int, default=None, help="Environment seed (default: current time).")
parser.add_argument("--out", type=str, default=None, help="JSON-lines output file.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import simulator.tasks  # noqa: E402,F401
import torch  # noqa: E402
from isaaclab.utils.math import quat_apply_inverse  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

from simulator.datagen.state_machine import toy_blocks_collection as tb  # noqa: E402
from simulator.tasks.external import resolve_task  # noqa: E402

BLOCKS = tb._OBJECT_NAMES
BOX = tb._STORAGE_BOX_NAME
PHASES = tb._PHASES_PER_OBJECT
LIFTED_MIN_DZ = 0.05  # a block counts as lifted when it is this much (m) above its start
FALL_Z = 0.0  # same threshold as generate.py


def _cm(t: torch.Tensor) -> list:
    return [round(v * 100.0, 1) for v in t.tolist()]


def main() -> None:
    task_id = resolve_task(args_cli.task)
    env_cfg = parse_env_cfg(task_id, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.use_teleop_device("keyboard")  # same action space as generate.py
    seed = args_cli.seed if args_cli.seed is not None else int(time.time())
    env_cfg.seed = seed

    success_params = env_cfg.terminations.success.params
    box_ranges = (success_params["x_range"], success_params["y_range"], success_params["z_range"])
    # Like generate.py without --record: no time-out or success reset; the state machine ends the episode.
    env_cfg.terminations.time_out = None
    env_cfg.terminations.success = None
    env_cfg.recorders = None

    env = gym.make(task_id, cfg=env_cfg).unwrapped
    n = env.num_envs
    robot = env.scene["robot"]

    def pos_env(name: str) -> torch.Tensor:
        return env.scene[name].data.root_pos_w - env.scene.env_origins

    def in_box(name: str) -> tuple[torch.Tensor, torch.Tensor]:
        box = env.scene[BOX]
        offset = quat_apply_inverse(box.data.root_quat_w, env.scene[name].data.root_pos_w - box.data.root_pos_w)
        ok = torch.ones(n, dtype=torch.bool, device=env.device)
        for axis, (low, high) in enumerate(box_ranges):
            ok &= (offset[:, axis] > low) & (offset[:, axis] < high)
        return ok, offset

    def approach_error(name: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Hand minus grasp target (as the state machine computes it), xy distance and dz, in m."""
        obj_w = env.scene[name].data.root_pos_w
        target = tb._retreat_xy_toward(obj_w, robot.data.root_pos_w, tb._GRASP_RETREAT_PER_OBJECT.get(name, 0.0))
        dx, dy = tb._GRASP_XY_OFFSET_PER_OBJECT.get(name, (0.0, 0.0))
        target[:, 0] += dx
        target[:, 1] += dy
        target[:, 2] += tb._GRASP_Z_OFFSET
        ee = robot.data.body_pos_w[:, sm._ee_body_idx]
        return torch.linalg.norm(ee[:, :2] - target[:, :2], dim=-1), ee[:, 2] - target[:, 2]

    out_path = Path(
        args_cli.out
        or f"outputs/sm_check/{Path(args_cli.task).stem.replace(':', '_')}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[sm_check] task={task_id} seed={seed} num_envs={n} -> {out_path}", flush=True)

    sm = tb.ToyBlocksCollectionStateMachine()
    sm.setup(env)
    env.reset()
    sm.reset()

    rounds = math.ceil(args_cli.num_episodes / n)
    records: list[dict] = []
    t_start = time.time()
    with torch.inference_mode(), open(out_path, "w") as out:
        for rnd in range(rounds):
            start = {b: pos_env(b).clone() for b in BLOCKS}  # xy at reset (blocks spawn above the table)
            rest_z = None  # z after the blocks settle on the table: taken when the first phase ends
            approach_xy = {b: None for b in BLOCKS}
            approach_dz = {b: None for b in BLOCKS}
            yaw_jitter = {b: None for b in BLOCKS}  # random grasp-yaw offset the state machine drew (rad)
            lift_dz = {b: None for b in BLOCKS}
            after_release = {b: None for b in BLOCKS}
            fell = torch.zeros(n, dtype=torch.bool, device=env.device)
            prev_event = sm._event

            while not sm.is_episode_done and simulation_app.is_running():
                env.step(sm.get_action(env))
                sm.advance()
                if sm._event != prev_event:  # phase prev_event just ended
                    k, phase = divmod(prev_event, PHASES)
                    b = BLOCKS[k]
                    if prev_event == 0:
                        rest_z = {name: pos_env(name)[:, 2].clone() for name in BLOCKS}
                    if phase == 1:
                        approach_xy[b], approach_dz[b] = approach_error(b)
                        yaw_jitter[b] = sm._gripper_down_yaw_offset_w.clone()
                    elif phase == 3:
                        lift_dz[b] = pos_env(b)[:, 2] - rest_z[b]
                    elif phase == PHASES - 1:
                        after_release[b] = in_box(b)[0]
                    prev_event = sm._event
                for name in BLOCKS + (BOX,):
                    fell |= env.scene[name].data.root_pos_w[:, 2] < FALL_Z
                if fell.any():
                    sm._episode_done = True  # generate.py aborts the episode the same way

            final = {b: in_box(b) for b in BLOCKS}
            success_task = torch.stack([final[b][0] for b in BLOCKS]).all(dim=0)
            success_sm = sm.success_mask(env).bool()

            for i in range(n):
                rec = {
                    "round": rnd,
                    "env": i,
                    "seed": seed,
                    "task": task_id,
                    "fell": bool(fell[i]),
                    "success_task": bool(success_task[i]),
                    "success_sm": bool(success_sm[i]),
                    "blocks": {},
                }
                for b in BLOCKS:
                    lifted = lift_dz[b] is not None and float(lift_dz[b][i]) > LIFTED_MIN_DZ
                    released_in = after_release[b] is not None and bool(after_release[b][i])
                    final_in = bool(final[b][0][i])
                    if final_in:
                        verdict = "ok"
                    elif lift_dz[b] is None:
                        verdict = "not_reached"  # episode aborted before this block's lift ended
                    elif not lifted:
                        verdict = "not_lifted"
                    elif not released_in:
                        verdict = "missed_box"
                    else:
                        verdict = "knocked_out"  # in the box after release, out of it at the end
                    rec["blocks"][b] = {
                        "start_xy_m": [round(v, 4) for v in start[b][i, :2].tolist()],
                        "approach_xy_err_cm": None if approach_xy[b] is None else round(float(approach_xy[b][i]) * 100, 1),
                        "approach_dz_cm": None if approach_dz[b] is None else round(float(approach_dz[b][i]) * 100, 1),
                        "yaw_jitter_rad": None if yaw_jitter[b] is None else round(float(yaw_jitter[b][i]), 3),
                        "lift_dz_cm": None if lift_dz[b] is None else round(float(lift_dz[b][i]) * 100, 1),
                        "in_box_after_release": released_in,
                        "in_box_final": final_in,
                        "final_offset_box_frame_cm": _cm(final[b][1][i]),
                        "verdict": verdict,
                    }
                records.append(rec)
                out.write(json.dumps(rec) + "\n")
                out.flush()
                print(
                    f"[sm_check] episode {len(records)}: task={'OK' if rec['success_task'] else 'FAIL'} "
                    f"sm={'OK' if rec['success_sm'] else 'FAIL'} "
                    + " ".join(f"{b}={rec['blocks'][b]['verdict']}" for b in BLOCKS),
                    flush=True,
                )

            if not simulation_app.is_running():
                break
            env.reset()
            sm.reset()

    total = len(records)
    if total:
        elapsed = time.time() - t_start
        print(f"\n[sm_check] {total} episodes in {elapsed:.0f} s, task={task_id}, seed={seed}")
        print(f"  success (task check):          {sum(r['success_task'] for r in records)}/{total}")
        print(f"  success (state machine check): {sum(r['success_sm'] for r in records)}/{total}")
        disagree = sum(r["success_task"] != r["success_sm"] for r in records)
        print(f"  the two checks disagree on:    {disagree}/{total}")
        print(f"  {'block':<12}" + "".join(f"{v:>13}" for v in ("ok", "not_lifted", "missed_box", "knocked_out", "not_reached")))
        for b in BLOCKS:
            counts = [sum(r["blocks"][b]["verdict"] == v for r in records)
                      for v in ("ok", "not_lifted", "missed_box", "knocked_out", "not_reached")]
            print(f"  {b:<12}" + "".join(f"{c:>13}" for c in counts))
        print(f"  log: {out_path}")

    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
