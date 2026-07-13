# Phase-0 execution log

## 2026-07-13 implementation session

Allocation preflight:

```text
hostname:      dt-login03.delta.ncsa.illinois.edu
SLURM_JOB_ID:  unset
nvidia-smi:    failed (no NVIDIA driver visible)
classification: Delta login node; OLMoE inference prohibited
```

Delta settings were recovered from `/etc/slurm/slurm.conf` and the prior
read-only project `/u/yxu30/moe-epmi`: historical account `bexq-delta-gpu`, partition
`gpuA100x4`, one A100, and the existing OLMoE Python environment. The requested
`olmoe_expert_probe.py` and `ondemand/` were absent from the new project root;
the prior probe was found at `/u/yxu30/olmoe_expert_probe.py` and inspected
read-only. No prior files were modified.

Completed locally:

- Complete design document read (Parts I and II).
- Modular implementation and Delta scripts created.
- 22 CPU-safe unit and production-path regression tests passed after review fixes.
- Python bytecode compilation and shell syntax checks passed.

GPU stages completed: none. No GPU allocation existed in this session, so no
model was loaded and no experimental result is claimed. A controller-side
`sbatch --test-only` check rejected `bexq-delta-gpu/gpuA100x4` as an invalid
account/partition combination. The authoritative `/sw/user/scripts/accounts`
query returned `No slurm account association found for user yxu30.` Therefore
no jobs were submitted. Job IDs will be written
to `results/olmoe_phase0_v2/manifests/submitted_jobs.txt` after submission.

Current blocker: a Delta project administrator must restore a Slurm GPU account
association for `yxu30`. The submission wrapper requires the restored account
through `DELTA_GPU_ACCOUNT` and cannot silently use the stale historical value.
The primary
reference source `allenai/OLMoE-mix-0924` also remains to be verified during the
small/reference job; if Hugging Face exposes the mixture through a dataset
configuration or data recipe rather than a directly loadable dataset, the job
will fail closed and the exact source resolution must be recorded before any
larger run.

Exact next command:

```bash
/sw/user/scripts/accounts
```

Once that command reports GPU and CPU accounts, submit with
`DELTA_GPU_ACCOUNT=<gpu-account> DELTA_CPU_ACCOUNT=<cpu-account> bash /u/yxu30/moe-post-training/ondemand/submit_phase0.sh`.
