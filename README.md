# OLMoE EPMI Phase 0

This repository implements the frozen-model observational experiment in
`OLMoE_EPMI_Phase0_Experiment_Design.md`. It measures routing entropy drop
(RED), expert activation divergence (EAD), and causally aligned residual loss
concentration (RLC) for `allenai/OLMoE-1B-7B-0924`.

Phase 0 never fine-tunes the model, changes the router, or creates experts.
Here, ECI means **Expert Creation Intervention**, which belongs to later phases.
The exploratory composite scores are not validated EPMI definitions, and no
0.4 threshold is implemented.

The model loader refuses to run unless `SLURM_JOB_ID` is set, `nvidia-smi`
succeeds, and the allocated device is an NVIDIA A100. After
`/sw/user/scripts/accounts` reports a valid GPU association, submit the gated
Delta workflow with:

```bash
DELTA_GPU_ACCOUNT=<reported-gpu-account> DELTA_CPU_ACCOUNT=<reported-cpu-account> \
  bash /u/yxu30/moe-post-training/ondemand/submit_phase0.sh
```

See `docs/IMPLEMENTATION.md` for architecture and output details and
`docs/EXECUTION_LOG.md` for the current run state.
