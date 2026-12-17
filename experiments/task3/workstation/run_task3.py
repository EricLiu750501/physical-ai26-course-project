from pathlib import Path
import os
import runpy
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "course"
LAB = ROOT / "dependencies" / "IsaacLab" / "source"
LEISAAC = ROOT / "dependencies" / "LeIsaac"
DATASETS = ROOT / "datasets"

def main() -> None:
    sys.path[:0] = [
        str(ROOT / "python-deps"),
        str(PROJECT / "packages" / "simulator" / "src"),
        *(str(LAB / name) for name in ("isaaclab", "isaaclab_assets", "isaaclab_tasks", "isaaclab_rl", "isaaclab_mimic", "isaaclab_contrib")),
        str(LEISAAC / "source" / "leisaac"),
    ]
    os.environ.setdefault("LEISAAC_ASSETS_ROOT", str(LEISAAC / "assets"))
    os.environ.setdefault("HF_LEROBOT_HOME", str(DATASETS))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA", "1")
    DATASETS.mkdir(exist_ok=True)
    os.chdir(PROJECT)
    source = PROJECT / "scripts" / "datagen" / "generate.py"
    run_id = "local/task3_pilot_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    extra_arguments = sys.argv[1:]
    show_window = "--gui" in extra_arguments
    if show_window:
        # Import the recorder's HDF5 bindings before Kit loads its sensor DLLs.
        import h5py

    arguments = [
        "--task", "HCIS-ToyBlocksCollection-SingleArm-v0",
        "--num_demos", "1", "--num_envs", "1", "--seed", "42",
        "--device", "cuda:0", "--enable_cameras",
        "--record", "--use_lerobot_recorder",
        "--lerobot_dataset_repo_id", run_id,
        "--dataset_file", str(DATASETS / "placeholder.hdf5"),
        "--kit_args", "--/app/vulkan=false --/renderer/active=d3d12 --/telemetry/enableAnonymousData=false",
    ]
    if not show_window:
        arguments.append("--headless")
    arguments.extend(argument for argument in extra_arguments if argument != "--gui")
    print(f"[Task 3] Official recorder command: {arguments}", flush=True)
    print(f"[Task 3] Local dataset root: {os.environ['HF_LEROBOT_HOME']}", flush=True)
    sys.argv = [str(source), *arguments]
    writer_threads = int(os.environ.get("TASK3_IMAGE_WRITER_THREADS", "0"))
    if not show_window and writer_threads == 0:
        runpy.run_path(str(source), run_name="__main__")
        return

    runtime = runpy.run_path(str(source), run_name="task3_course_datagen")
    generate = runtime["main"]
    runtime_globals = generate.__globals__

    if show_window:
        parse_env_cfg = runtime_globals["parse_env_cfg"]

        def configure_viewport(*args, **kwargs):
            cfg = parse_env_cfg(*args, **kwargs)
            cfg.viewer.eye = (4.02, 1.66, 1.33)
            cfg.viewer.lookat = (3.30, 0.78, 0.49)
            return cfg

        runtime_globals["parse_env_cfg"] = configure_viewport

    if writer_threads > 0:
        from task3_background_images import configure_image_writer

        install_recorder = runtime_globals["_replace_recorder_manager"]

        def install_recording(env, env_cfg, args_cli):
            install_recorder(env, env_cfg, args_cli)
            configure_image_writer(env.recorder_manager, writer_threads)

        runtime_globals["_replace_recorder_manager"] = install_recording

    try:
        generate()
    except Exception:
        import traceback

        traceback.print_exc()
        os._exit(1)

if __name__ == "__main__":
    main()
