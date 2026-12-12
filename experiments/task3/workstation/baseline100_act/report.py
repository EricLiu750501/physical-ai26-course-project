"""Generate the Task 3 baseline evaluation summary and coverage comparisons."""

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path("/mnt/d/IsaacSim/Task3")
RUN = "task3_act_baseline100_v1"
DATASET = "task3_baseline100_v1"
OUTPUT = ROOT / "evaluation" / RUN
VERIFICATION = ROOT / "verification" / DATASET
SPECS = ROOT / "verification/task3_baseline_seed456_v1"
SPEC_BY_GROUP = {
    "id": SPECS / "object_pose_id_default_diagnostic.ttl",
    "public": SPECS / "object_pose_public_diagnostic.ttl",
}


def check_rollout(path: Path, expected: int, seed: int) -> tuple[int, int]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    metadata = rows[0]
    episodes = [row for row in rows[1:] if row["type"] == "episode"]
    if metadata.get("seed") != seed or metadata.get("episode_length_s") != 60:
        raise ValueError(f"Unexpected seed or episode time limit in {path}.")
    if len(episodes) != expected or [row["episode"] for row in episodes] != list(range(expected)):
        raise ValueError(f"Unexpected episode indexes in {path}.")
    if any(row["status"] not in ("succeeded", "failed") for row in episodes):
        raise ValueError(f"Non-final episode in {path}.")
    return sum(row["status"] == "succeeded" for row in episodes), len(episodes)


def compare(group: str, rollout: Path) -> Path:
    text_output = OUTPUT / f"coverage_{group}.log"
    json_output = OUTPUT / f"coverage_{group}.json"
    arguments = [
        sys.executable, "scripts/store.py", "compare",
        "--store", str(VERIFICATION / "stores" / DATASET),
        "--spec", str(SPEC_BY_GROUP[group]), "--rollout-log", str(rollout),
        "--no-save", "--no-figures", "--format", "text", "--json", str(json_output),
    ]
    with text_output.open("w", encoding="utf-8") as log:
        process = subprocess.run(arguments, stdout=log)
    if process.returncode not in (0, 1) or not json_output.is_file():
        raise RuntimeError(f"Coverage comparison did not complete for {group}.")
    json.loads(json_output.read_text(encoding="utf-8"))
    return text_output


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    status = json.loads((ROOT / "baseline100_act/status.json").read_text(encoding="utf-8-sig"))
    result = {
        "dataset": DATASET,
        "training_episodes": status["training_episodes"],
        "training_steps": status["training_steps"],
        "checkpoint_sha256": status["model_hash"],
        "evaluation_seed": status["evaluation_seed"],
        "groups": {},
    }
    for group in SPEC_BY_GROUP:
        rollout = OUTPUT / f"{group}.jsonl"
        successes, trials = check_rollout(
            rollout, status["evaluation_rounds_per_group"], status["evaluation_seed"]
        )
        coverage = compare(group, rollout)
        result["groups"][group] = {
            "successes": successes,
            "episodes": trials,
            "success_rate": successes / trials,
            "rollout": rollout.name,
            "coverage_report": coverage.name,
        }
        print(f"{group}: {successes}/{trials} successful ({successes / trials:.1%})", flush=True)
    report_path = OUTPUT / "results.json"
    temporary = report_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(report_path)


if __name__ == "__main__":
    main()
