# Cluster work log

One row per submitted job, newest first. GPU hours are estimates at submission, then actual from `sacct`.

| Date | Job id | Script / mode | Purpose | Depends on | GPU-h (est. / actual) | Result |
|---|---|---|---|---|---|---|
| 2026-12-13 | 3319 | `cluster/probe.sbatch` (v2, bcd0808) | Confirm 3318: search for NVIDIA graphics files beyond the linker cache, list dpkg packages, fix glibc line | none | 0.01 / 0.03 (114 s) | Completed 0:0. glibc 2.41. Driver is the compute-only `nvidia-driver-cuda` 610.57.04 (full `nvidia-driver` not installed); no GL, EGL, Vulkan or RTX libraries and no NVIDIA ICD JSON anywhere under /usr, /etc, /opt. Apptainer 1.4.1 via `module load container`. Conclusion: Isaac Sim cannot render on this node as configured (container GPU passthrough only maps host libraries); use the node for training only. |
| 2026-12-13 | 3318 | `cluster/probe.sbatch` (first version) | Read-only check: can the node run Isaac Sim 5.1? | none | 0.01 / 0.003 (9 s) | Completed 0:0. Driver 610.57.04 (open kernel module), Debian 13. No Vulkan ICD or EGL vendor JSON; no libvulkan, libGLX_nvidia, libEGL_nvidia, libnvidia-glcore or libnvidia-rtcore in the linker cache (only libcuda and libnvoptix). glibc line lost to a script bug, fixed in the next version. |
