"""Fast isolated checks: run using Python 3.11 in the training environment."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import check_data
import run


class RunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "local data"
        self.run_dir = self.base / "sample"
        for name in ("meta", "videos", "data"):
            (self.root / name).mkdir(parents=True)
        self.info = self.root / "meta/info.json"
        self.info.write_text(
            json.dumps({"total_episodes": 1004, "total_frames": 3076975, "fps": 60})
        )
        for f in ("meta/stats.json", "meta/tasks.parquet"):
            (self.root / f).touch()

    def make_checkpoint(self):
        path = self.run_dir / "checkpoints/000002"
        (path / "training_state").mkdir(parents=True)
        (path / "training_state/training_step.json").write_text('{"step":2}')
        (path.parent / "last").symlink_to(path.name)
        model = path / "pretrained_model"
        model.mkdir()
        cfg = {
            "type": "act",
            "n_action_steps": 25,
            "temporal_ensemble_coeff": None,
            "push_to_hub": False,
        }
        job = {
            "policy": cfg,
            "steps": 10,
            "seed": 1000,
            "batch_size": 4,
            "num_workers": 0,
            "wandb": {"enable": False},
            "dataset": {"root": str(self.root)},
            "output_dir": str(self.run_dir),
        }
        (model / "config.json").write_text(json.dumps(cfg))
        (model / "train_config.json").write_text(json.dumps(job))
        (model / "model.safetensors").write_bytes(b"dummy")
        for label in ("pre", "post"):
            state = f"policy_{label}processor_step_0.safetensors"
            (model / f"policy_{label}processor.json").write_text(
                json.dumps({"steps": [{"state_file": state}]})
            )
            (model / state).write_bytes(b"state")
        (model / "unrelated.txt").write_text("never export")
        return model

    def test_cli_and_split_guard(self):
        env = {
            **os.environ,
            "DATASET_ROOT": str(self.root),
            "OUTPUT": str(self.run_dir),
        }
        for policy in run.POLICIES:
            cmd = ["bash", str(run.HERE / "train.sh"), policy, "--dry-run"]
            result = subprocess.check_output(cmd, env=env, text=True)
            self.assertIn("--policy.push_to_hub=false", result)
            self.assertIn("--wandb.enable=false", result)
            self.assertIn("--policy.type=" + policy, result)
        self.info.write_text('{"total_episodes":106,"total_frames":322883,"fps":60}')
        rejected = subprocess.run(cmd, env=env, text=True, capture_output=True)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("do not train on val", rejected.stderr.lower())

    def test_checked_manifest(self):
        (self.root / "SHA256SUMS").write_text("corrupt")
        with self.assertRaisesRegex(ValueError, "manifest"):
            check_data.verify_manifest(self.root)

    def test_download_scope(self):
        with patch("huggingface_hub.snapshot_download") as get:
            run.download("train", "example/v8", self.base / "new")
            self.assertEqual(get.call_args.kwargs["revision"], "v3.0")
            self.assertEqual(
                get.call_args.kwargs["allow_patterns"],
                ["SHA256SUMS", "data/*", "meta/*", "videos/*"],
            )
            self.assertTrue(get.call_args.kwargs["token"])
            with self.assertRaises(SystemExit):
                run.download("train", "example/v8", self.root)
            get.assert_called_once()

    def test_export_and_resume(self):
        model = self.make_checkpoint()
        before = (model / "config.json").read_bytes()
        run.pack(self.run_dir)
        with ZipFile(next(self.run_dir.glob("*.zip"))) as z:
            self.assertNotIn("pretrained_model/train_config.json", z.namelist())
            self.assertNotIn("pretrained_model/unrelated.txt", z.namelist())
            self.assertIn(
                "pretrained_model/policy_preprocessor_step_0.safetensors", z.namelist()
            )
            cfg = json.loads(z.read("pretrained_model/config.json"))
            self.assertEqual(
                (cfg["temporal_ensemble_coeff"], cfg["n_action_steps"]), (0.01, 1)
            )
        self.assertEqual((model / "config.json").read_bytes(), before)
        cmd, root, total = run.resume_command(self.run_dir, None)
        self.assertEqual(root, self.root)
        self.assertEqual(total, 10)
        self.assertIn("--resume=true", cmd)
        with self.assertRaises(SystemExit):
            run.resume_command(self.run_dir, 2)
        with self.assertRaises(SystemExit):
            run.pack(self.run_dir)

    def test_invalid_batch(self):
        args = argparse.Namespace(
            cmd="smoke", batch=0, policy="act", workers=0, save_freq=1, seed=1
        )
        with self.assertRaises(SystemExit):
            run.train_command(args, self.run_dir, self.root)


if __name__ == "__main__":
    unittest.main()
