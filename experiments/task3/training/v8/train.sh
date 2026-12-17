#!/usr/bin/env bash
# Low-level launcher. For setup, checks, logging and packaging use run.sh.
# Linux / WSL, Python 3.11 and LeRobot 0.4.4. Only start training on explicit invocation.
set -euo pipefail
policy="${1:-}"
case "$policy" in
  act)       extra=(--policy.use_amp=true --policy.chunk_size=50 --policy.n_action_steps=25 --policy.dim_model=256 --policy.dim_feedforward=1024 --policy.n_encoder_layers=3 --policy.n_decoder_layers=1) ;;
  diffusion) extra=() ;;
  smolvla)   extra=(--policy.load_vlm_weights=true) ;;
  *) echo 'Usage: bash train.sh act|diffusion|smolvla [--dry-run]' >&2; exit 2 ;;
esac
if [[ $# -gt 2 || ( $# -eq 2 && "$2" != --dry-run ) ]]; then
  echo 'Unexpected arguments.' >&2; exit 2
fi
here="$(cd "$(dirname "$0")" && pwd)"
root="${DATASET_ROOT:-$here/..}"
root="$(cd "$root" && pwd)"
for f in meta/info.json meta/stats.json meta/tasks.parquet data videos; do
  if [[ ! -e "$root/$f" ]]; then echo "Missing $root/$f. Set DATASET_ROOT to the downloaded training directory." >&2; exit 1; fi
done
python - "$root" <<'PY'
import json,sys
from pathlib import Path
info = json.loads((Path(sys.argv[1]) / "meta/info.json").read_text())
if (info["total_episodes"], info["total_frames"], info["fps"]) != (1004,3076975,60):
    raise SystemExit("Expected the V8 training set. Check DATASET_ROOT and do not train on val.")
PY
output="${OUTPUT:-outputs/train/task3_v8_${policy}_$(date +%Y%m%d_%H%M%S)}"
if [[ -e "$output" ]]; then echo "Output already exists: $output" >&2; exit 1; fi
args=(lerobot-train
  --dataset.repo_id=local/task3_v8_team_train "--dataset.root=$root" --dataset.video_backend=pyav
  "--policy.type=$policy" "${extra[@]}" --policy.device=cuda --policy.push_to_hub=false
  "--seed=${SEED:-1000}" "--steps=${STEPS:-100000}" "--batch_size=${BATCH:-4}"
  "--num_workers=${WORKERS:-2}" --eval_freq=0 "--save_freq=${SAVE_FREQ:-10000}" "--log_freq=${LOG_FREQ:-100}"
  --wandb.enable=false "--output_dir=$output")
if [[ "${2:-}" == --dry-run ]]; then printf '%q ' "${args[@]}"; printf '\n'; exit 0; fi
exec "${args[@]}"
