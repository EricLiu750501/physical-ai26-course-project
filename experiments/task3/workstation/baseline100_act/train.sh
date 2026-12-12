#!/usr/bin/env bash
set -euo pipefail

source .venv/bin/activate
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
root=/mnt/d/IsaacSim/Task3
run=task3_act_baseline100_v1
output="$root/training/$run"
mkdir -p "$root/training"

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
        --seed=1000 --steps=20000 --batch_size=12 --num_workers=3 \
        --save_checkpoint=true --save_freq=5000 --eval_freq=0 --log_freq=250 \
        --wandb.enable=false --job_name="$run" --output_dir="$output"
fi
