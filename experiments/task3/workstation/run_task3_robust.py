"""Collection launcher for the robust state machine (task3_robust_sm.py), same recorder path as run_task3.py.

Environment variables:
  TASK3_COLLECT_LAYOUT  recording (default): the course recording config's positions and lighting.
                        wide: object positions over the my_specs/object_pose.ttl areas and lighting over the
                        evaluation ranges (my_specs/image_augmentation.ttl).
  TASK3_SM_*            robust state machine settings (task3_robust_sm.RobustConfig).
  TASK3_IMAGE_WRITER_THREADS  background image writer threads (as in run_task3.py).
The official success check, recorder, action space and dataset format are unchanged.
"""

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import run_task3  # noqa: E402

# my_specs/object_pose.ttl areas (env frame, metres)
WIDE_AREAS = {
    "green_block": ((3.20, 3.50), (0.78, 1.00)),
    "blue_block": ((3.30, 3.45), (0.75, 0.85)),
    "red_block": ((3.35, 3.55), (0.67, 0.97)),
}
WIDE_LIGHT = {"intensity_range": (2500.0, 8000.0), "color_temperature_range": (3000.0, 6500.0)}


def configure(cfg, layout: str):
    if layout == "recording":
        return cfg
    if layout != "wide":
        raise ValueError(f"TASK3_COLLECT_LAYOUT={layout!r}")
    events = {name: getattr(cfg.events, name) for name in vars(cfg.events) if name.startswith("domain_randomize_")}
    apart = [t for t in events.values() if t is not None and "pose_ranges" in t.params]
    light = [t for t in events.values() if t is not None and "intensity_range" in t.params]
    assert len(apart) == 1 and len(light) == 1, list(events)
    ranges = {}
    for name, ((x0, x1), (y0, y1)) in WIDE_AREAS.items():
        px, py, _ = getattr(cfg.scene, name).init_state.pos
        ranges[name] = {"x": (x0 - px, x1 - px), "y": (y0 - py, y1 - py), "z": (0.0, 0.0)}
    apart[0].params = {**apart[0].params, "pose_ranges": ranges, "max_retries": 50}
    light[0].params = {**light[0].params, **WIDE_LIGHT}
    print(f"[Task 3 robust] wide layout: {ranges}; light {WIDE_LIGHT}", flush=True)
    return cfg


def main() -> None:
    sys.path[:0] = [
        str(ROOT / "python-deps"),
        str(run_task3.PROJECT / "packages" / "simulator" / "src"),
        *(str(run_task3.LAB / name) for name in ("isaaclab", "isaaclab_assets", "isaaclab_tasks", "isaaclab_rl", "isaaclab_mimic", "isaaclab_contrib")),
        str(run_task3.LEISAAC / "source" / "leisaac"),
    ]
    os.environ.setdefault("LEISAAC_ASSETS_ROOT", str(run_task3.LEISAAC / "assets"))
    os.environ.setdefault("HF_LEROBOT_HOME", str(run_task3.DATASETS))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA", "1")
    os.chdir(run_task3.PROJECT)
    source = run_task3.PROJECT / "scripts" / "datagen" / "generate.py"
    arguments = [
        "--task", "HCIS-ToyBlocksCollection-SingleArm-v0",
        "--num_demos", "1", "--num_envs", "1", "--seed", "42",
        "--device", "cuda:0", "--enable_cameras",
        "--record", "--use_lerobot_recorder",
        "--lerobot_dataset_repo_id", "local/task3_robust_unnamed",
        "--dataset_file", str(run_task3.DATASETS / "placeholder.hdf5"),
        "--kit_args", "--/app/vulkan=false --/renderer/active=d3d12 --/telemetry/enableAnonymousData=false",
        "--headless",
        *sys.argv[1:],
    ]
    print(f"[Task 3 robust] recorder command: {arguments}", flush=True)
    sys.argv = [str(source), *arguments]
    runtime = runpy.run_path(str(source), run_name="task3_course_datagen")
    generate = runtime["main"]
    scope = generate.__globals__

    from task3_robust_sm import RobustToyBlocksStateMachine

    scope["TASK_REGISTRY"]["HCIS-ToyBlocksCollection-SingleArm-v0"] = (RobustToyBlocksStateMachine, "keyboard")
    layout = os.environ.get("TASK3_COLLECT_LAYOUT", "recording")
    parse_env_cfg = scope["parse_env_cfg"]
    scope["parse_env_cfg"] = lambda *a, **k: configure(parse_env_cfg(*a, **k), layout)

    writer_threads = int(os.environ.get("TASK3_IMAGE_WRITER_THREADS", "0"))
    if writer_threads > 0:
        from task3_background_images import configure_image_writer

        install_recorder = scope["_replace_recorder_manager"]

        def install_recording(env, env_cfg, args_cli):
            install_recorder(env, env_cfg, args_cli)
            configure_image_writer(env.recorder_manager, writer_threads)

        scope["_replace_recorder_manager"] = install_recording

    try:
        generate()
    except Exception:
        import traceback

        traceback.print_exc()
        os._exit(1)


if __name__ == "__main__":
    main()
