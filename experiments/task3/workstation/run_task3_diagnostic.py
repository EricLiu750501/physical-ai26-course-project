"""Record short Task 3 trajectory traces from the course rollout without changing score rules."""

import json
import os
import runpy
from pathlib import Path
from types import SimpleNamespace

import run_task3_rollout

OBJECTS = ("green_block", "blue_block", "red_block")
PERIOD = 6


def run_with_trace(path, run_name):
    runtime = runpy.run_path(path, run_name="task3_diagnostic_rollout")
    main = runtime["main"]
    scope = main.__globals__
    torch = scope["torch"]
    from isaaclab.utils.math import quat_apply_inverse

    output = Path(os.environ["TASK3_TRACE_OUTPUT"])
    lighting = os.environ.get("TASK3_TRACE_LIGHTING", "original")
    match_damping = os.environ.get("TASK3_TRACE_DAMPING") == "training"
    summary = None
    summary_path = output.with_name(output.stem + "_summary.json")

    def write_summary():
        if summary is None:
            raise RuntimeError("The simulator never created a traced scene.")
        temp = summary_path.with_suffix(".tmp")
        temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        temp.replace(summary_path)
    make = scope["gym"].make

    def traced_make(*args, **kwargs):
        nonlocal summary
        wrapped = make(*args, **kwargs)
        env = wrapped.unwrapped
        scene = env.scene
        robot = scene["robot"]
        box = scene["storage_box"]
        hand_idx = robot.find_bodies("panda_hand")[0][0]
        step = env.step
        close = env.close
        step_id = 0
        initial_damping = robot.root_physx_view.get_dof_dampings()[0].cpu().tolist()
        summary = {
            "lighting": lighting,
            "sample_every_steps": PERIOD,
            "default_joint_damping": initial_damping,
            "applied_damping": 10.0 if match_damping else initial_damping,
            "envs": [
                {
                    "peak_z_m": dict.fromkeys(OBJECTS, 0.0),
                    "objects_ever_inside": dict.fromkeys(OBJECTS, False),
                    "most_inside_at_once": 0,
                    "first_gripper_close": None,
                }
                for _ in range(env.num_envs)
            ],
        }
        parameters = env.cfg.terminations.success.params
        limits = [parameters[f"{axis}_range"] for axis in "xyz"]

        def traced_step(actions):
            nonlocal step_id
            if match_damping:
                robot.write_joint_damping_to_sim(damping=10.0)
            if step_id % PERIOD == 0:
                positions = torch.stack([scene[name].data.root_pos_w for name in OBJECTS], dim=1)
                offsets = positions - box.data.root_pos_w[:, None]
                quat = box.data.root_quat_w[:, None].expand(-1, len(OBJECTS), -1)
                local = quat_apply_inverse(quat.reshape(-1, 4), offsets.reshape(-1, 3)).reshape(-1, len(OBJECTS), 3)
                inside = torch.ones(local.shape[:2], dtype=torch.bool, device=local.device)
                for k, (low, high) in enumerate(limits):
                    inside &= (local[..., k] > low) & (local[..., k] < high)
                hand_xy = robot.data.body_pos_w[:, hand_idx, :2]
                distance = (hand_xy[:, None] - positions[:, :, :2]).norm(dim=-1)
                z = (positions[..., 2] - scene.env_origins[:, None, 2]).tolist()
                held = inside.tolist()
                distance_cm = (100 * distance).tolist()
                commands = actions[:, -1].tolist()
                opening = robot.data.joint_pos[:, -2:].sum(dim=-1).tolist()
                with output.open("a", encoding="utf-8") as trace:
                    trace.write(json.dumps({
                        "step": step_id, "object_z_m": z, "in_box": held,
                        "hand_xy_distance_cm": distance_cm, "gripper_action": commands,
                        "finger_opening_m": opening,
                    }) + "\n")
                for e, record in enumerate(summary["envs"]):
                    for j, name in enumerate(OBJECTS):
                        record["peak_z_m"][name] = max(record["peak_z_m"][name], z[e][j])
                        record["objects_ever_inside"][name] |= held[e][j]
                    record["most_inside_at_once"] = max(record["most_inside_at_once"], sum(held[e]))
                    if commands[e] < 0 and record["first_gripper_close"] is None:
                        record["first_gripper_close"] = {
                            "step": step_id, "hand_xy_distance_cm": dict(zip(OBJECTS, distance_cm[e])),
                            "gripper_opening_at_command_m": opening[e],
                        }
            step_id += 1
            return step(actions)

        def traced_close(*args, **kwargs):
            write_summary()
            return close(*args, **kwargs)

        env.step = traced_step
        env.close = traced_close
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
    if not summary_path.is_file():
        write_summary()


if __name__ == "__main__":
    run_task3_rollout.main(run_script=run_with_trace)
