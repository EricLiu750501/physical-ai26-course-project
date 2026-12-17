#!/usr/bin/env bash
# Same ACT configuration as baseline100_act/train.sh; only steps (20k -> 100k),
# save_freq (5k -> 10k), job name and output dir differ. Log is written as UTF-8.
set -euo pipefail

source .venv/bin/activate
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
root=/mnt/d/IsaacSim/Task3
run=task3_act_baseline100_long_v1
output="$root/training/$run"
log="$root/logs/$run.log"
mkdir -p "$root/training" "$root/logs"
exec >>"$log" 2>&1
echo "[train.sh] $(date -Iseconds) start args=$*"

if [[ "$#" -eq 1 ]]; then
    # Resume via the saved LeRobot training configuration.
    lerobot-train --config_path="$1" --resume=true
else
    lerobot-train \
        --dataset.repo_id=local/task3_baseline100_v1 \
        --dataset.root="$root/datasets/local/task3_baseline100_v1" \
        --dataset.video_backend=pyav \
        --policy.type=act --policy.device=cuda \
        --policy.chunk_size=50 --policy.n_action_steps=25 \
        --policy.dim_model=256 --policy.dim_feedforward=1024 \
        --policy.n_encoder_layers=3 --policy.n_decoder_layers=1 \
        --policy.use_amp=true --policy.push_to_hub=false \
        --seed=1000 --steps=100000 --batch_size=12 --num_workers=3 \
        --save_checkpoint=true --save_freq=10000 --eval_freq=0 --log_freq=250 \
        --wandb.enable=false --job_name="$run" --output_dir="$output"
fi
echo "[train.sh] $(date -Iseconds) exit 0"
