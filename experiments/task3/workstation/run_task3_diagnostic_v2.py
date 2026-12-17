"""Trace Task 3 rollouts per episode without changing score rules (v2 of run_task3_diagnostic.py).

Writes one JSON line per sample (every PERIOD steps) with the state of every env, plus
"reset" lines at each round start and "done" lines when an env first terminates or times out.
Samples taken after an env's first done belong to its auto-reset and must be ignored.

Environment variables:
  TASK3_TRACE_OUTPUT   trace .jsonl path (must not exist)
  TASK3_TRACE_LIGHTING original | training  (training = demonstration light ranges)
  TASK3_TRACE_DAMPING  original | training  (training = write joint damping 10 each step, as the state machine does)
  TASK3_TRACE_FRAMES_DIR  optional: save front/wrist camera PNGs of round 0 every FRAME_EVERY steps (report screenshots)
"""

import json
import os
import runpy
from pathlib import Path
from types import SimpleNamespace

import run_task3_rollout

OBJECTS = ("green_block", "blue_block", "red_block")
PERIOD = 6
FRAME_EVERY = 240


def run_with_trace(path, run_name):
    runtime = runpy.run_path(path, run_name="task3_diagnostic_rollout")
    main = runtime["main"]
    scope = main.__globals__
    torch = scope["torch"]
    from isaaclab.utils.math import quat_apply_inverse

    output = Path(os.environ["TASK3_TRACE_OUTPUT"])
    lighting = os.environ.get("TASK3_TRACE_LIGHTING", "original")
    match_damping = os.environ.get("TASK3_TRACE_DAMPING", "original") == "training"
    if lighting not in ("original", "training"):
        raise ValueError(f"TASK3_TRACE_LIGHTING={lighting!r}")
    frames_dir = os.environ.get("TASK3_TRACE_FRAMES_DIR")
    if frames_dir:
        frames_dir = Path(frames_dir)
        frames_dir.mkdir(parents=True, exist_ok=True)
        try:
            from PIL import Image
        except ImportError:
            Image = None
    make = scope["gym"].make

    def save_frames(obs, round_id, step_id):
        policy = obs["policy"]
        for cam in ("front", "wrist"):
            images = policy[cam].cpu().numpy().astype("uint8")
            for e in range(images.shape[0]):
                stem = frames_dir / f"r{round_id}_e{e}_s{step_id:04d}_{cam}"
                if Image is not None:
                    Image.fromarray(images[e]).save(stem.with_suffix(".png"))
                else:
                    import numpy
                    numpy.save(stem.with_suffix(".npy"), images[e])

    def write(record):
        with output.open("a", encoding="utf-8") as trace:
            trace.write(json.dumps(record) + "\n")

    def traced_make(*args, **kwargs):
        wrapped = make(*args, **kwargs)
        env = wrapped.unwrapped
        scene = env.scene
        robot = scene["robot"]
        box = scene["storage_box"]
        hand_idx = robot.find_bodies("panda_hand")[0][0]
        step = env.step
        reset = env.reset
        parameters = env.cfg.terminations.success.params
        limits = [parameters[f"{axis}_range"] for axis in "xyz"]
        state = {"round": -1, "step": 0, "done": None}
        write({
            "type": "header", "lighting": lighting, "damping": "training(10)" if match_damping else "original",
            "default_joint_damping": robot.root_physx_view.get_dof_dampings()[0].cpu().tolist(),
            "sample_every_steps": PERIOD, "objects": list(OBJECTS), "num_envs": env.num_envs,
            "success_ranges_box_frame": limits,
        })

        def traced_reset(*a, **k):
            result = reset(*a, **k)
            state["round"] += 1
            state["step"] = 0
            state["done"] = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            origins = scene.env_origins
            start = torch.stack([scene[name].data.root_pos_w for name in OBJECTS], dim=1) - origins[:, None]
            write({"type": "reset", "round": state["round"], "object_start_env": start.tolist()})
            return result

        def traced_step(actions):
            if match_damping:
                robot.write_joint_damping_to_sim(damping=10.0)
            s = state["step"]
            if s % PERIOD == 0:
                origins = scene.env_origins
                positions = torch.stack([scene[name].data.root_pos_w for name in OBJECTS], dim=1)
                offsets = positions - box.data.root_pos_w[:, None]
                quat = box.data.root_quat_w[:, None].expand(-1, len(OBJECTS), -1)
                local = quat_apply_inverse(quat.reshape(-1, 4), offsets.reshape(-1, 3)).reshape(-1, len(OBJECTS), 3)
                inside = torch.ones(local.shape[:2], dtype=torch.bool, device=local.device)
                for k, (low, high) in enumerate(limits):
                    inside &= (local[..., k] > low) & (local[..., k] < high)
                hand = robot.data.body_pos_w[:, hand_idx] - origins
                write({
                    "type": "sample", "round": state["round"], "step": s,
                    "done": state["done"].tolist(),
                    "object_env": (positions - origins[:, None]).tolist(),
                    "in_box": inside.tolist(),
                    "hand_env": hand.tolist(),
                    "gripper_action": actions[:, -1].tolist(),
                    "finger_opening_m": robot.data.joint_pos[:, -2:].sum(dim=-1).tolist(),
                    "arm_joint_pos": robot.data.joint_pos[:, :7].tolist(),
                    "arm_action": actions[:, :7].tolist(),
                })
            result = step(actions)
            if frames_dir and state["round"] == 0 and (s + 1) % FRAME_EVERY == 0:
                save_frames(result[0], state["round"], s + 1)
            terminated, truncated = result[2], result[3]
            newly = (terminated | truncated) & ~state["done"]
            if bool(newly.any()):
                for e in newly.nonzero().flatten().tolist():
                    write({"type": "done", "round": state["round"], "env": e, "step": s,
                           "success": bool(terminated[e]), "time_out": bool(truncated[e])})
                state["done"] |= newly
            state["step"] = s + 1
            return result

        env.step = traced_step
        env.reset = traced_reset
        return wrapped

    if lighting == "training":
        load_config = scope["parse_env_cfg"]

        def match_training_light(*args, **kwargs):
            cfg = load_config(*args, **kwargs)
            light = cfg.events.domain_randomize_1
            assert "intensity_range" in light.params and "color_temperature_range" in light.params, light.params
            light.params = {
                **light.params,
                "intensity_range": (4500.0, 5500.0),
                "color_temperature_range": (5300.0, 5900.0),
            }
            return cfg

        scope["parse_env_cfg"] = match_training_light

    scope["gym"] = SimpleNamespace(make=traced_make)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8"):
        pass
    main()


if __name__ == "__main__":
    run_task3_rollout.main(run_script=run_with_trace)
