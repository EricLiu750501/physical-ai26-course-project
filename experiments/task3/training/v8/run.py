"""Single-GPU runner for the Task 3 V8 release. See README.md for examples."""

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
RUNS = PROJECT / "outputs/train"
POLICIES = ("act", "diffusion", "smolvla")
BATCH = {"act": 4, "diffusion": 4, "smolvla": 2}
DEFAULT_STEPS = 100_000


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def doctor():
    from importlib.metadata import version
    import av
    import torch
    import torchvision

    print(
        f"Python {sys.version.split()[0]}, LeRobot {version('lerobot')}, "
        f"PyTorch {torch.__version__}, torchvision {torchvision.__version__}, PyAV {av.__version__}"
    )
    require(version("lerobot") == "0.4.4", "Run run.sh setup to install LeRobot 0.4.4.")
    require(shutil.which("lerobot-train"), "Missing lerobot-train. Run run.sh setup.")
    require(
        torch.cuda.is_available(),
        "CUDA unavailable. Check nvidia-smi in Linux/WSL2 and the host NVIDIA driver.",
    )
    free, total = torch.cuda.mem_get_info()
    print(
        f"{torch.cuda.get_device_name(0)}, CUDA {torch.version.cuda}, "
        f"free/total VRAM {free / 2**30:.1f}/{total / 2**30:.1f} GiB"
    )
    x = torch.ones((32, 32), device="cuda")
    require((x @ x)[0, 0].item() == 32, "CUDA computation failed")
    print(
        f"GPU OK. Free space at project: {shutil.disk_usage(PROJECT).free / 2**30:.1f} GiB"
    )


def data_path(role):
    var = "DATASET_ROOT" if role == "train" else "VAL_ROOT"
    return (
        Path(os.environ.get(var) or PROJECT / "datasets" / f"task3_v8_team_{role}")
        .expanduser()
        .resolve()
    )


def download(role, repo, root):
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import (
        HfHubHTTPError,
        LocalTokenNotFoundError,
        validate_repo_id,
    )

    require(
        repo and repo.count("/") == 1,
        f"Set {role.upper()}_ID to the supplied owner/name, or use a local extracted folder.",
    )
    validate_repo_id(repo)
    require(
        root != data_path("val" if role == "train" else "train"),
        "Use separate paths for train and val.",
    )
    if root.exists() and any(root.iterdir()):
        require(
            (root / ".cache/huggingface").is_dir(),
            f"{root} already contains local files. Use check instead or choose an empty download folder.",
        )
        info = root / "meta/info.json"
        if info.exists():
            require(
                json.loads(info.read_text())["total_episodes"]
                == (1004 if role == "train" else 106),
                "Wrong split in destination. Choose an empty directory.",
            )
    try:
        snapshot_download(
            repo_id=repo,
            repo_type="dataset",
            revision="v3.0",
            token=True,
            allow_patterns=["SHA256SUMS", "data/*", "meta/*", "videos/*"],
            local_dir=root,
            max_workers=3,
        )
    except (HfHubHTTPError, LocalTokenNotFoundError) as exc:
        code = getattr(getattr(exc, "response", None), "status_code", None)
        raise SystemExit(
            f"Hub access failed ({code or type(exc).__name__}). Check the ID, v3.0 tag and read access. "
            "Run run.sh login with your own account, or use the offline ZIP."
        ) from None


def check(role, root):
    require(
        (root / "meta/info.json").is_file(),
        f"Missing {root}/meta/info.json. Run download {role} or point {'DATASET_ROOT' if role == 'train' else 'VAL_ROOT'} at the extracted dataset.",
    )
    subprocess.run(
        [
            sys.executable,
            str(HERE / "check_data.py"),
            str(root),
            "--role",
            role,
            "--hash",
        ],
        check=True,
    )


def checkpoint(run, step=None):
    directory = run / "checkpoints"
    if step is None:
        path = directory / "last"
    else:
        matches = [
            p
            for p in directory.glob("[0-9]*")
            if p.name.isdigit() and int(p.name) == step
        ]
        require(len(matches) == 1, f"No unique checkpoint at step {step}")
        path = matches[0]
    path = path.resolve()
    require(
        path.parent == directory and path.name.isdigit(),
        f"Missing or invalid checkpoint in {directory}",
    )
    state = path / "training_state"
    model = path / "pretrained_model"
    require((state / "training_step.json").is_file(), "Missing training step.")
    saved = json.loads((state / "training_step.json").read_text())["step"]
    require(saved == int(path.name), "Checkpoint step mismatch.")
    for name in (
        "model.safetensors",
        "config.json",
        "train_config.json",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
    ):
        require(
            (model / name).is_file() and not (model / name).is_symlink(),
            f"Missing or invalid {name}",
        )
    cfg = json.loads((model / "train_config.json").read_text())
    require(cfg["policy"]["type"] in POLICIES, "Unsupported policy")
    return model, saved, cfg


def pack(run, step=None, raw=False):
    """Export an inference bundle only. Keep the resumable checkpoint untouched."""
    model, saved, cfg = checkpoint(run, step)
    config = json.loads((model / "config.json").read_text())
    policy = config["type"]
    require(policy == cfg["policy"]["type"], "Mismatched model configuration")
    config["pretrained_path"] = None
    te = policy == "act" and not raw
    if te:
        config.update(n_action_steps=1, temporal_ensemble_coeff=0.01)
    names = {
        "model.safetensors",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
    }
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        for obj in json.loads((model / name).read_text())["steps"]:
            f = obj.get("state_file")
            if f:
                require(
                    Path(f).name == f
                    and f.startswith("policy_")
                    and f.endswith(".safetensors"),
                    "Unexpected processor state path",
                )
                names.add(f)
    for f in names:
        require(
            (model / f).is_file() and not (model / f).is_symlink(),
            f"Missing processor or weights: {f}",
        )
    summary = {k: cfg[k] for k in ("seed", "batch_size", "num_workers")}
    summary.update(
        policy=policy,
        step=saved,
        act_temporal_ensemble=te,
        dataset="Task 3 V8 train",
        lerobot="0.4.4",
    )
    target = run / f"{run.name}_{policy}_{saved}{'_te' if te else ''}.zip"
    temp = target.with_suffix(".zip.part")
    require(not target.exists(), f"Already exported: {target}")
    with ZipFile(temp, "x", allowZip64=True) as z:
        for f in sorted(names):
            z.write(model / f, "pretrained_model/" + f)
        z.writestr("pretrained_model/config.json", json.dumps(config, indent=2))
        z.writestr("summary.json", json.dumps(summary, indent=2))
    with ZipFile(temp) as z:
        require(z.testzip() is None, "Export checksum error")
    temp.rename(target)
    print(f"Send this ZIP privately: {target}")


def train_command(args, run, root):
    smoke = args.cmd == "smoke"
    steps = 2 if smoke else args.steps
    batch = (
        args.batch if args.batch is not None else (2 if smoke else BATCH[args.policy])
    )
    workers = args.workers if args.workers is not None else (0 if smoke else 2)
    require(
        min(steps, batch, args.save_freq) > 0 and workers >= 0 and args.seed >= 0,
        "Check steps, batch, workers, seed and save frequency.",
    )
    overrides = dict(
        DATASET_ROOT=root,
        OUTPUT=run,
        STEPS=steps,
        BATCH=batch,
        WORKERS=workers,
        SEED=args.seed,
        SAVE_FREQ=args.save_freq,
        LOG_FREQ=1 if smoke else min(100, steps),
    )
    cmd = ["bash", str(HERE / "train.sh"), args.policy]
    return cmd, {k: str(v) for k, v in overrides.items()}, steps


def resume_command(run, steps):
    model, saved, cfg = checkpoint(run)
    require(
        Path(cfg["output_dir"]).resolve() == run,
        "Use the original output path to resume.",
    )
    require(
        not cfg["policy"]["push_to_hub"] and not cfg["wandb"]["enable"],
        "Only resume local runs with uploads disabled.",
    )
    total = steps if steps is not None else cfg["steps"]
    require(
        total > saved,
        f"Already at step {saved}. Use --steps with a larger total to continue.",
    )
    root = Path(cfg["dataset"]["root"]).resolve()
    print(f"Resume {cfg['policy']['type']} from {saved} to {total}")
    cmd = [
        "lerobot-train",
        f"--config_path={model / 'train_config.json'}",
        "--resume=true",
        f"--steps={total}",
    ]
    return cmd, root, total


def fit(args):
    overrides = {}
    if args.cmd == "resume":
        run = args.run.expanduser().resolve()
        require(run.is_dir(), f"Missing run: {run}")
    else:
        root = data_path("train")
        name = f"v8_{args.cmd}_{args.policy}_{datetime.now():%Y%m%d_%H%M%S}"
        run = (args.output or RUNS / name).expanduser().resolve()
        require(not run.exists(), f"Choose a new --output. Already exists: {run}")
        cmd, overrides, steps = train_command(args, run, root)
        if args.dry_run:
            subprocess.run(
                cmd + ["--dry-run"], env={**os.environ, **overrides}, check=True
            )
            return
    if args.cmd != "resume":
        require(
            not run.is_relative_to(root), "Choose a run directory outside the dataset."
        )
    run.parent.mkdir(parents=True, exist_ok=True)
    log = run.with_name(run.name + ".log")
    print(f"Run: {run}\nLog: {log}")
    with log.open("a", encoding="utf-8") as out:
        try:
            fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This run is already active.") from None
        if args.cmd == "resume":
            cmd, root, steps = resume_command(run, args.steps)
        else:
            require(not run.exists(), "Run directory was created by another process.")
        # Probe in separate processes to free GPU and decoder memory before fitting.
        subprocess.run([sys.executable, str(HERE / "run.py"), "doctor"], check=True)
        if (
            args.cmd != "resume"
            and os.getenv("TRAIN_ID")
            and (
                not (root / "meta/info.json").exists()
                or (root / ".cache/huggingface").is_dir()
                and not (root / "SHA256SUMS").exists()
            )
        ):
            download("train", os.environ["TRAIN_ID"], root)
        check("train", root)
        if args.cmd == "train" and args.smoke_first:
            print("Testing two updates in an independent temporary run...")
            from tempfile import TemporaryDirectory

            with TemporaryDirectory(dir=run.parent, prefix=".v8-smoke-") as tmp:
                probe = Path(tmp) / "smoke"
                trial = {
                    **overrides,
                    "STEPS": "2",
                    "LOG_FREQ": "1",
                    "OUTPUT": str(probe),
                }
                subprocess.run(cmd, env={**os.environ, **trial}, check=True)
                require(checkpoint(probe)[1] == 2, "Smoke checkpoint missing")
            print("Smoke OK. Starting training from step 0.")
        print(
            f"\n{datetime.now().isoformat()} {args.cmd} target={steps}",
            file=out,
            flush=True,
        )
        with subprocess.Popen(
            cmd,
            env={**os.environ, **overrides},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        ) as job:
            for line in job.stdout:
                print(line, end="")
                out.write(line)
                out.flush()
            code = job.wait()
        require(
            code == 0,
            f"Training exited with code {code}. See {log}. If CUDA ran out of memory, lower --batch.",
        )
        _, saved, _ = checkpoint(run)
        require(saved == steps, f"Expected step {steps}, got {saved}.")
        print(f"Checkpoint OK: {run}/checkpoints/last")
        if args.cmd != "smoke":
            pack(run)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="Check the selected GPU")
    for name in ("check", "download"):
        p = sub.add_parser(
            name,
            help="Check a local split"
            if name == "check"
            else "Download a Hub split and check it",
        )
        p.add_argument("role", choices=("train", "val"))
    for name in ("smoke", "train"):
        p = sub.add_parser(
            name,
            help="Two updates and a checkpoint"
            if name == "smoke"
            else "Train and export a ZIP",
        )
        p.add_argument("policy", choices=POLICIES)
        p.add_argument("--output", type=Path)
        p.add_argument("--batch", type=int)
        p.add_argument("--workers", type=int)
        p.add_argument("--seed", type=int, default=1000)
        p.add_argument(
            "--dry-run",
            action="store_true",
            help="Print the command for existing local data",
        )
        p.add_argument("--save-freq", type=int, default=10000)
        if name == "train":
            p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
            p.add_argument(
                "--smoke-first",
                action="store_true",
                help="First test two steps in a temporary folder",
            )
    p = sub.add_parser(
        "validate", help="Replay held-out observations through an exported model ZIP"
    )
    p.add_argument("archive", type=Path)
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--frames", type=int, default=8)
    p = sub.add_parser(
        "resume", help="Continue from the last complete local checkpoint"
    )
    p.add_argument("run", type=Path)
    p.add_argument("--steps", type=int, help="New total, not additional steps")
    p = sub.add_parser("pack", help="Make a private handoff ZIP from a local run")
    p.add_argument("run", type=Path)
    p.add_argument("--step", type=int)
    p.add_argument(
        "--raw", action="store_true", help="Keep ACT's original inference settings"
    )
    args = cli.parse_args()
    if args.cmd == "doctor":
        doctor()
    elif args.cmd in {"check", "download"}:
        root = data_path(args.role)
        if args.cmd == "download":
            download(args.role, os.getenv(args.role.upper() + "_ID"), root)
        check(args.role, root)
    elif args.cmd == "validate":
        from validate import validate

        require(args.archive.is_file(), "Choose an exported V8 ZIP.")
        root = data_path("val")
        check("val", root)
        validate(args.archive, root, args.episodes, args.frames)
    elif args.cmd == "pack":
        pack(args.run.expanduser().resolve(), args.step, args.raw)
    else:
        fit(args)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode or 1)
    except KeyboardInterrupt:
        sys.exit("Interrupted. Resume from checkpoints/last if a checkpoint was saved.")
