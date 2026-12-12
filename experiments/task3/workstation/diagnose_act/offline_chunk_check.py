"""Offline action-chunk check for Task 3 ACT checkpoints (no simulator).

For sampled frames, compare each checkpoint's predicted 50-step action chunk
with the recorded actions, against a copy-current-state baseline (the state
machine's action is the current joint position plus a small IK step).
Runs on training episodes and on held-out pilot episodes that are not part of
the training set.

Usage (WSL, repo .venv):
  HF_HUB_OFFLINE=1 python -I offline_chunk_check.py --out result.json
"""

import argparse
import json
import time
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.datasets.video_utils import decode_video_frames
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

ROOT = Path("/mnt/d/IsaacSim/Task3")
TRAIN_DS = ROOT / "datasets/local/task3_baseline100_v1"
HELDOUT_DS = ROOT / "datasets/local/task3_pilot_seed123_v1"
CKPT_DIR = ROOT / "training/task3_act_baseline100_v1/checkpoints"
CKPTS = ("005000", "010000", "015000", "020000")

FPS = 60
CHUNK = 50
KS = (0, 4, 24, 49)
CAMS = ("observation.images.front", "observation.images.wrist")
# Per-object phases of the state machine (steps); 3 objects x 810 = 2430 steps.
PHASES = (("hover", 250), ("approach", 100), ("grasp", 30), ("lift", 100),
          ("move", 250), ("lower", 50), ("release", 30))
CYCLE = sum(d for _, d in PHASES)
SKIP = 5  # 2430 state-machine steps vs 2425 recorded frames per episode (approximate alignment)


def phase_points(n_frames):
    """(frame, phase, object) at 1/3 and 2/3 of every phase of every object."""
    pts = []
    for obj in range(3):
        start = obj * CYCLE
        for name, dur in PHASES:
            for frac in (1 / 3, 2 / 3):
                f = max(0, min(n_frames - 1, start + int(dur * frac) - SKIP))
                pts.append((f, name, obj))
            start += dur
    return pts


def load_table(root):
    files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    t = pa.concat_tables([pq.read_table(f, columns=["action", "observation.state", "episode_index", "frame_index"]) for f in files])
    ep = t.column("episode_index").to_numpy()
    fi = t.column("frame_index").to_numpy()
    act = np.stack(t.column("action").to_numpy(zero_copy_only=False)).astype(np.float32)
    st = np.stack(t.column("observation.state").to_numpy(zero_copy_only=False)).astype(np.float32)
    episodes = {}
    for e in np.unique(ep):
        rows = np.where(ep == e)[0]
        rows = rows[np.argsort(fi[rows])]
        episodes[int(e)] = (act[rows], st[rows])
    return episodes


def decode_frames(meta, root, ep, key, frame_ids):
    """RGB uint8 HWC frames of one episode at the given frame indices (single sequential pass)."""
    from_ts = float(meta.episodes[ep][f"videos/{key}/from_timestamp"])
    path = root / meta.get_video_file_path(ep, key)
    want = set(frame_ids)
    last = max(frame_ids)
    out = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        container.seek(int(from_ts / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            rel = (float(frame.pts * stream.time_base) - from_ts) * FPS
            idx = round(rel)
            if idx < 0:
                continue
            if idx in want:
                assert abs(rel - idx) < 0.1, (ep, key, rel)
                out[idx] = frame.to_ndarray(format="rgb24")
            if idx >= last:
                break
    missing = want - out.keys()
    assert not missing, (ep, key, sorted(missing)[:5])
    return out, path, from_ts


def collect(root, episode_ids, label):
    meta = LeRobotDatasetMetadata("local/" + root.name, root=root)
    table = load_table(root)
    samples = []
    t0 = time.time()
    for ep in episode_ids:
        actions, states = table[ep]
        n = len(actions)
        pts = phase_points(n)
        frames = {}
        for key in CAMS:
            frames[key], path, from_ts = decode_frames(meta, root, ep, key, [p[0] for p in pts])
        for f, phase, obj in pts:
            idx = np.arange(f, f + CHUNK)
            valid = idx < n
            chunk = actions[np.minimum(idx, n - 1)]
            samples.append({
                "split": label, "episode": ep, "frame": f, "phase": phase, "object": obj,
                "state": states[f], "chunk": chunk, "valid": valid,
                "images": {k: frames[k][f] for k in CAMS},
            })
        print(f"[{label}] episode {ep}: {len(pts)} samples, {time.time() - t0:.0f}s", flush=True)
    return samples, meta


def check_decoder_matches_lerobot(meta, root, ep, frame):
    """Compare our PyAV frame with LeRobot's own decoder for one frame."""
    key = CAMS[0]
    ours, path, from_ts = decode_frames(meta, root, ep, key, [frame])
    ref = decode_video_frames(path, [from_ts + frame / FPS], 1e-4, "pyav")[0]  # CHW float [0,1]
    ref = (ref.permute(1, 2, 0).numpy() * 255).round().astype(np.int16)
    diff = np.abs(ref - ours[frame].astype(np.int16)).max()
    print(f"[decoder] max |ours - lerobot| on ep {ep} frame {frame}: {diff}", flush=True)
    return int(diff)


def load_checkpoint(path, device):
    policy = ACTPolicy.from_pretrained(str(path), local_files_only=True).to(device).eval()
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=str(path),
        preprocessor_overrides={"device_processor": {"device": device},
                                "rename_observations_processor": {"rename_map": {}}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    return policy, pre, post


def predict(policy, pre, post, samples, batch_size=16):
    out = []
    for i in range(0, len(samples), batch_size):
        part = samples[i:i + batch_size]
        obs = {"observation.state": torch.from_numpy(np.stack([s["state"] for s in part]))}
        for key in CAMS:
            img = torch.from_numpy(np.stack([s["images"][key] for s in part]))
            obs[key] = img.permute(0, 3, 1, 2).float() / 255.0
        batch = pre(obs)
        with torch.inference_mode():
            chunk = policy.predict_action_chunk(batch)
        out.append(post(chunk).float().numpy())
    return np.concatenate(out)


def metrics(pred, samples):
    act = np.stack([s["chunk"] for s in samples])
    valid = np.stack([s["valid"] for s in samples])
    state = np.stack([s["state"] for s in samples])
    arm_p, arm_a, s0 = pred[..., :7], act[..., :7], state[:, None, :7]
    em = np.abs(arm_p - arm_a).mean(-1)
    ec = np.abs(s0 - arm_a).mean(-1)
    res = {"samples": len(samples)}
    for k in KS:
        m = valid[:, k]
        res[f"k{k}_model_mae_rad"] = float(em[m, k].mean())
        res[f"k{k}_copy_state_mae_rad"] = float(ec[m, k].mean())
        res[f"k{k}_model_better_frac"] = float((em[m, k] < ec[m, k]).mean())
        dp = arm_p[m, k] - s0[m, 0]
        da = arm_a[m, k] - s0[m, 0]
        cos = (dp * da).sum(-1) / (np.linalg.norm(dp, axis=-1) * np.linalg.norm(da, axis=-1) + 1e-9)
        res[f"k{k}_direction_cos"] = float(cos.mean())
    res["gripper_sign_agree"] = float(((pred[..., 7] < 0) == (act[..., 7] < 0))[valid].mean())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--train_episodes", default="0,11,22,33,44,55,66,77,88,99")
    ap.add_argument("--ckpt_dir", default=str(CKPT_DIR))
    ap.add_argument("--ckpts", default=",".join(CKPTS), help="comma-separated checkpoint folder names")
    args = ap.parse_args()
    ckpt_dir = Path(args.ckpt_dir)
    ckpts = tuple(args.ckpts.split(","))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_eps = [int(x) for x in args.train_episodes.split(",")]
    train, train_meta = collect(TRAIN_DS, train_eps, "train")
    held_meta = LeRobotDatasetMetadata("local/" + HELDOUT_DS.name, root=HELDOUT_DS)
    heldout, _ = collect(HELDOUT_DS, list(range(held_meta.total_episodes)), "heldout")
    decoder_diff = check_decoder_matches_lerobot(train_meta, TRAIN_DS, train_eps[1], 400)

    # Manual unnormalization check of the postprocessor, with the dataset's action stats.
    stats = json.loads((TRAIN_DS / "meta/stats.json").read_text())
    a_mean, a_std = np.array(stats["action"]["mean"]), np.array(stats["action"]["std"])

    result = {"device": device, "decoder_max_abs_diff_vs_lerobot": decoder_diff,
              "train_episodes": train_eps, "heldout_dataset": HELDOUT_DS.name,
              "ckpt_dir": str(ckpt_dir),
              "phase_alignment_note": f"phases assume recorded frame = state-machine step - {SKIP}",
              "checkpoints": {}}
    for ck in ckpts:
        path = ckpt_dir / ck / "pretrained_model"
        policy, pre, post = load_checkpoint(path, device)
        entry = {}
        for label, samples in (("train", train), ("heldout", heldout)):
            pred = predict(policy, pre, post, samples)
            entry[label] = metrics(pred, samples)
            if ck == ckpts[-1]:
                by_phase = {}
                for name, _ in PHASES:
                    idx = [i for i, s in enumerate(samples) if s["phase"] == name]
                    by_phase[name] = metrics(pred[idx], [samples[i] for i in idx])
                entry[label + "_by_phase"] = by_phase
            if ck == ckpts[0] and label == "train":
                # sanity: unnormalized output should sit in the dataset's action range
                z = (pred - a_mean) / a_std
                entry["sanity_abs_z_mean"] = float(np.abs(z).mean())
        result["checkpoints"][ck] = entry
        r, h = entry["train"], entry["heldout"]
        print(f"[{ck}] train k0 {r['k0_model_mae_rad']:.4f} (copy {r['k0_copy_state_mae_rad']:.4f}) "
              f"k24 {r['k24_model_mae_rad']:.4f} (copy {r['k24_copy_state_mae_rad']:.4f}) cos24 {r['k24_direction_cos']:.2f} | "
              f"heldout k0 {h['k0_model_mae_rad']:.4f} (copy {h['k0_copy_state_mae_rad']:.4f}) "
              f"k24 {h['k24_model_mae_rad']:.4f} (copy {h['k24_copy_state_mae_rad']:.4f}) cos24 {h['k24_direction_cos']:.2f}",
              flush=True)
        del policy
        torch.cuda.empty_cache()

    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"written {args.out}", flush=True)


if __name__ == "__main__":
    main()
