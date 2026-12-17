"""Replay short held-out observation sequences through an exported, trusted V8 ZIP."""

import json
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def validate(archive: Path, root: Path, episodes: int, frames: int):
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    if not (1 <= episodes <= 106 and 1 <= frames <= 100):
        raise ValueError("Use 1..106 episodes and 1..100 frames per episode.")
    rng = random.Random(1000)
    torch.manual_seed(1000)
    # Do not unpack arbitrary paths or load pickle checkpoints.
    with TemporaryDirectory() as folder, ZipFile(archive) as z:
        model = Path(folder) / "pretrained_model"
        model.mkdir()
        for name in z.namelist():
            if name == "summary.json":
                continue
            leaf = Path(name).name
            if name != "pretrained_model/" + leaf or not leaf.endswith(
                (".json", ".safetensors")
            ):
                raise ValueError(f"Unexpected ZIP member: {name}")
            with z.open(name) as source, (model / leaf).open("xb") as dest:
                shutil.copyfileobj(source, dest)
        config = json.loads((model / "config.json").read_text())
        kind = config["type"]
        if kind not in ("act", "diffusion", "smolvla"):
            raise ValueError("Unsupported model type")
        policy = (
            get_policy_class(kind).from_pretrained(model, local_files_only=True).eval()
        )
        pre, post = make_pre_post_processors(policy.config, pretrained_path=str(model))
        data = LeRobotDataset(
            "local/task3_v8_team_val", root=root, video_backend="pyav"
        )
        errors = []
        windows = []
        with torch.inference_mode():
            for ep in rng.sample(range(data.num_episodes), data.num_episodes)[
                :episodes
            ]:
                row = data.meta.episodes[ep]
                start = int(row["dataset_from_index"])
                length = int(row["dataset_to_index"]) - start
                offset = rng.randrange(length // 10, 8 * length // 10 - frames)
                windows.append([ep, offset])
                policy.reset()
                pre.reset()
                post.reset()
                for idx in range(start + offset, start + offset + frames):
                    example = data[idx]
                    obs = {
                        k: example[k].unsqueeze(0)
                        for k in (
                            "observation.images.front",
                            "observation.images.wrist",
                            "observation.state",
                        )
                    }
                    obs["task"] = [example["task"]]
                    action = post(policy.select_action(pre(obs))).detach().cpu()
                    if action.shape != (1, 8) or not torch.isfinite(action).all():
                        raise ValueError("Invalid action from exported model")
                    errors.append((action[0] - example["action"]).abs())
                print(f"Validated {len(windows)}/{episodes} sequences")
    result = {
        "policy": kind,
        "seed": 1000,
        "episode_offsets": windows,
        "frames_per_sequence": frames,
        "act_temporal_ensemble_coeff": config.get("temporal_ensemble_coeff"),
        "action_mae_by_axis": torch.stack(errors).mean(0).tolist(),
        "metric": "Offline absolute error against held-out actions, not rollout success.",
    }
    report = archive.with_suffix(f".val-{episodes}x{frames}.json")
    report.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"Offline action MAE by axis: {result['action_mae_by_axis']}\nReport: {report}"
    )
