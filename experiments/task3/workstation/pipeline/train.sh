#!/usr/bin/env bash
# ACT training with the baseline recipe (same architecture, batch, seed, optimizer defaults as
# baseline100_act_long/train.sh). Usage: train.sh <run> <dataset_name> <steps> [train_config.json to resume]
set -euo pipefail

source .venv/bin/activate
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
root=/mnt/d/IsaacSim/Task3
run="$1"; dataset="$2"; steps="$3"
output="$root/training/$run"
log="$root/logs/$run.log"
mkdir -p "$root/training" "$root/logs"
exec >>"$log" 2>&1
echo "[train.sh] $(date -Iseconds) start run=$run dataset=$dataset steps=$steps resume=${4:-}"

if [[ "$#" -eq 4 ]]; then
    lerobot-train --config_path="$4" --resume=true
else
    lerobot-train \
        --dataset.repo_id="local/$dataset" \
        --dataset.root="$root/datasets/local/$dataset" \
        --dataset.video_backend=pyav \
        --policy.type=act --policy.device=cuda \
        --policy.chunk_size=50 --policy.n_action_steps=25 \
        --policy.dim_model=256 --policy.dim_feedforward=1024 \
        --policy.n_encoder_layers=3 --policy.n_decoder_layers=1 \
        --policy.use_amp=true --policy.push_to_hub=false \
        --seed=1000 --steps="$steps" --batch_size=12 --num_workers=3 \
        --save_checkpoint=true --save_freq=10000 --eval_freq=0 --log_freq=250 \
        --wandb.enable=false --job_name="$run" --output_dir="$output"
fi
echo "[train.sh] $(date -Iseconds) exit 0"
