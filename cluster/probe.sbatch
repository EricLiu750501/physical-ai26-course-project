#!/bin/bash
# Read-only probe: can a shared Slurm node with an RTX A6000 run Isaac Sim 5.1 (recording and rollout)?
# It installs nothing, downloads nothing and changes nothing; it prints system facts into its own log.
# Submit from the clone root:  sbatch cluster/probe.sbatch
#SBATCH --job-name=isaac-probe
#SBATCH --output=slurm-%x-%j.out
#SBATCH --time=00:05:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
set -u
export LC_ALL=C
cd "${SLURM_SUBMIT_DIR:?}"

section() { printf '\n== %s\n' "$1"; }

section "job"
echo "job=${SLURM_JOB_ID:-?} node=$(hostname) slurm_gpu=${SLURM_JOB_GPUS:-?} cuda_visible=${CUDA_VISIBLE_DEVICES:-?}"
date -Is

section "gpu and driver (Isaac Sim 5.1 needs >= 570; 595 crashes in librtx.scenedb)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
gpu_rc=$?
head -n 1 /proc/driver/nvidia/version 2>&1

section "os and glibc (Isaac Sim pip wheels need glibc >= 2.35, Ubuntu 22.04+)"
head -n 4 /etc/os-release
getconf GNU_LIBC_VERSION 2>&1
uname -r

section "vulkan icd files"
ls -l /usr/share/vulkan/icd.d /etc/vulkan/icd.d 2>&1

section "egl vendor files (missing nvidia entry -> ERROR_INCOMPATIBLE_DRIVER)"
ls -l /usr/share/glvnd/egl_vendor.d /etc/glvnd/egl_vendor.d 2>&1

section "graphics, rtx, x and ffmpeg libraries in the linker cache"
/sbin/ldconfig -p | grep -E 'libvulkan\.so|libEGL_nvidia|libGLX_nvidia|libnvidia-glcore|libnvidia-rtcore|libnvoptix|libcuda\.so|libGLU\.so|libXt\.so|libX11\.so|libavcodec\.so|libavformat\.so' \
  || echo "(none of them found)"

section "nvidia graphics files outside the linker cache (bounded search, at most 120 s)"
hits=$(timeout 120 find /usr /etc /opt -maxdepth 6 \( -name '*nvidia*.json' -o -name 'libGLX_nvidia.so*' \
  -o -name 'libEGL_nvidia.so*' -o -name 'libnvidia-glcore.so*' -o -name 'libnvidia-rtcore.so*' -o -name 'libvulkan.so*' \) 2> /dev/null | sort)
echo "${hits:-(none found)}"

section "nvidia packages known to dpkg (tells whether the admin could add the graphics packages)"
pkgs=$(dpkg-query -W -f='${db:Status-Abbrev} ${Package} ${Version}\n' '*nvidia*' 2> /dev/null | head -n 40)
echo "${pkgs:-(no nvidia packages registered with dpkg)}"

section "vulkan devices (only if vulkaninfo is installed)"
if command -v vulkaninfo > /dev/null; then
  timeout 60 vulkaninfo --summary 2>&1 | head -n 40
else
  echo "vulkaninfo not installed"
fi

section "tools"
for t in apptainer singularity ffmpeg gcc cmake make git curl python3; do
  printf '%-12s %s\n' "$t" "$(command -v "$t" || echo missing)"
done
python3 --version 2>&1
echo "apptainer after 'module load container': $(bash -lc 'module load container > /dev/null 2>&1 && apptainer --version' 2>&1 || echo 'not loadable')"

section "environment modules"
bash -lc 'module avail 2>&1' | head -n 30

section "resources"
df -h . 2>&1
nproc
free -g | head -n 2

section "result"
if [ "$gpu_rc" -ne 0 ]; then
  echo "GPU_FAULT: nvidia-smi failed on Slurm GPU ${SLURM_JOB_GPUS:-?}"
  exit 75
fi
echo "probe done"
