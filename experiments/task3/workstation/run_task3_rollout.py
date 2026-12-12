"""Run the course Task 3 ACT evaluation with the installed Windows Isaac Sim."""

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COURSE = ROOT / "course"
LAB = ROOT / "dependencies" / "IsaacLab" / "source"
LEISAAC = ROOT / "dependencies" / "LeIsaac"


def main(run_script=runpy.run_path) -> None:
    sys.path[:0] = [
        str(ROOT / "rollout-deps"),
        str(ROOT / "python-deps"),
        str(COURSE),
        str(COURSE / "packages" / "simulator" / "src"),
        *(str(LAB / name) for name in ("isaaclab", "isaaclab_assets", "isaaclab_tasks", "isaaclab_rl", "isaaclab_mimic", "isaaclab_contrib")),
        str(LEISAAC / "source" / "leisaac"),
    ]
    os.environ.setdefault("LEISAAC_ASSETS_ROOT", str(LEISAAC / "assets"))
    os.environ.setdefault("TORCH_HOME", str(ROOT / "rollout-cache"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA", "1")

    os.chdir(COURSE)
    rollout = COURSE / "scripts" / "rollout.py"
    sys.argv = [
        str(rollout),
        "--policy_type", "lerobot-act",
        "--headless", "--enable_cameras", "--device", "cuda:0",
        "--kit_args", "--/app/vulkan=false --/renderer/active=d3d12 --/telemetry/enableAnonymousData=false",
        *sys.argv[1:],
    ]
    run_script(str(rollout), run_name="__main__")


if __name__ == "__main__":
    main()
