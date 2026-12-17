#!/usr/bin/env bash
# Single-GPU V8 runner for Linux and WSL2. Run from the course checkout.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
project="$(cd "$here/../../../.." && pwd)"
env_dir="${V8_ENV:-$project/outputs/task3/v8-env}"
export PATH="$HOME/.local/bin:$PATH"
if [[ ${1:-} == start ]]; then
  shift
  case "${1:-}" in
    act|diffusion|smolvla) ;;
    *) echo "Usage: bash run.sh start act|diffusion|smolvla [--batch N] [--steps N]" >&2; exit 2 ;;
  esac
  if [[ ! -x "$env_dir/bin/lerobot-train" ]]; then
    bash "$here/run.sh" setup
  fi
  # Only download when the training directory is absent or a Hub download is incomplete.
  data="${DATASET_ROOT:-$project/datasets/task3_v8_team_train}"
  if [[ ! -f "$data/meta/info.json" || ( -d "$data/.cache/huggingface" && ! -f "$data/SHA256SUMS" ) ]]; then
    if [[ -z ${TRAIN_ID:-} ]]; then
      read -rp 'Training repository ID (owner/name, not your token): ' TRAIN_ID
      export TRAIN_ID
    fi
    if ! "$env_dir/bin/python" -c 'from huggingface_hub import get_token; raise SystemExit(0 if get_token() else 1)'; then
      "$env_dir/bin/hf" auth login
    fi
  fi
  set -- train "$@" --smoke-first
fi
if [[ ${1:-} == setup ]]; then
  [[ $(uname -sm) == "Linux x86_64" ]] || { echo "Use Linux x86_64 or WSL2." >&2; exit 1; }
  command -v uv >/dev/null || { echo 'Install uv first (see README.md).' >&2; exit 1; }
  if [[ ! -x "$env_dir/bin/python" ]]; then
    uv venv --python 3.11 "$env_dir"
  fi
  py="$env_dir/bin/python"
  "$py" -c 'import sys; assert sys.version_info[:2] == (3,11), "Use Python 3.11"'
  export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-180}"
  uv pip install --python "$py" --torch-backend cu128 \
      'torch==2.7.0+cu128' 'torchvision==0.22.0+cu128'
  uv pip install --python "$py" -r "$here/requirements.txt"
  uv pip check --python "$py"
  "$py" - "$env_dir/ffmpeg-7/lib" <<'PY'
import sys, sysconfig, re
from pathlib import Path
src = Path(sysconfig.get_path("platlib")) / "av.libs"
dst = Path(sys.argv[1])
if src.is_dir():
    dst.mkdir(parents=True, exist_ok=True)
    for lib in src.glob("*.so*"):
        names = [lib.name]
        match = re.match(r"^(lib(?:av\w+|sw\w+))-[a-f0-9]+\.so\.(\d+)", lib.name)
        if match:
            names.append(f"{match[1]}.so.{match[2]}")
        for name in names:
            link = dst / name
            if not link.is_symlink() and not link.exists():
                link.symlink_to(lib)
PY
  set -- doctor
fi
if [[ ! -x "$env_dir/bin/python" ]]; then
  echo "Run: bash $here/run.sh setup" >&2
  exit 1
fi
env_dir="$(cd "$env_dir" && pwd)"
export PATH="$env_dir/bin:$PATH"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
if [[ ${1:-} == login ]]; then
  exec "$env_dir/bin/hf" auth login
fi
# PyAV decodes the videos. For builds importing TorchCodec, also expose the
# versioned FFmpeg SONAMEs supplied by the pinned PyAV wheel, only to this job.
if [[ -d "$env_dir/ffmpeg-7/lib" ]]; then
  export LD_LIBRARY_PATH="$env_dir/ffmpeg-7/lib:${LD_LIBRARY_PATH:-}"
fi
exec "$env_dir/bin/python" "$here/run.py" "$@"
