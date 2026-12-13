# cluster/

Batch scripts for a shared Slurm cluster (RTX A6000 nodes) that one group member can use. Nothing here is
needed for the Brev workflow in `docs/`.

- Every script is submitted from the clone root with `sbatch cluster/<name>.sbatch` and uses relative paths only.
  Accounts, lab names and absolute paths never go into this repository.
- Per-user settings (cache locations, tokens) belong in `cluster.local.env` at the clone root, which Git ignores.
- Slurm logs (`slurm-*.out`) are ignored too, because they contain account names and paths.
- Compute nodes have no internet. Environments and datasets are downloaded on the login node by the member in
  person, never by a job.

| File | Purpose |
|---|---|
| `probe.sbatch` | Read-only check of whether the node can run Isaac Sim 5.1: driver, glibc, Vulkan/EGL, RTX libraries, tools. |
| `WORKLOG.md` | Every submitted job: id, purpose, dependency, GPU hours, result. |
