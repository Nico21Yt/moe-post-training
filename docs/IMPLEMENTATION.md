# Phase-0 implementation

## Scientific boundary

The implementation loads only the frozen base checkpoint
`allenai/OLMoE-1B-7B-0924` at commit
`6d84c48581ece794365f2b8e9cfb043c68ade9c5`, asserts 16 MoE layers, 64 experts, and top-8
routing, runs in evaluation/inference mode, and disables parameter gradients.
It does not contain optimizer, training, router mutation, expert creation, or
threshold-selection code. ECI is reserved for **Expert Creation Intervention**.

The installed Transformers OLMoE API returns pre-softmax `router_logits`.
They are promoted to float32, softmaxed once, checked for finite normalized
probabilities, and compared against top-k on the original logits. All online
statistics are accumulated in float64 on CPU.

## Implementation map

- `phase0/data.py`: deterministic canonical adapters and proportional,
  largest-remainder stratified sampling.
- `phase0/prompting.py`: exact plain-text formatting with semantic character
  spans.
- `phase0/tokenization.py`: offset-based, disjoint template/content/answer
  masks; content has priority for boundary-spanning BPE tokens; explicit
  answer-preserving left truncation.
- `phase0/model.py`: A100 Slurm allocation guard, frozen model loading, and
  architecture assertions.
- `phase0/accumulator.py`: normalized router shapes, online hard/soft routing
  counts, token NLL, and answer loss aligned to router position `i-1`.
- `phase0/metrics.py`: entropy/load baselines, raw and clipped RED, base-2 JSD
  EAD, Pearson/Spearman/weighted RLC, layer aggregates, and explicitly
  exploratory composites.
- `scripts/collect_reference.py`: fixed 1,024-window reference collection from
  pinned `allenai/OLMoE-mix-0924`, using heterogeneous-field extraction,
  content-hash identities, exact cached token IDs, and per-example sufficient
  statistics without decode/re-tokenize drift.
- `scripts/collect_dataset.py`: target collection, debug prompts, length-matched
  reference selection, schemas, and resumption validation.
- `scripts/aggregate_results.py`: seed stability, bootstrap intervals, layer
  profile consistency, metric correlations, and MMLU/MedMCQA subject metrics.
- `scripts/make_figures.py`: the twelve required figure families.

The soft-RLC eligibility rule is recorded in configuration as effective router
mass `>= 20 / E` (0.3125 for 64 experts). Hard RLC requires 20 assignments and
at least 10 eligible experts; invalid correlations remain missing.

## Output and resumption

The full run root is `results/olmoe_phase0_v2`; the isolated small-stage root is
`results/olmoe_phase0_v2_small`. Target outputs are separated by
dataset, seed, and answer mode. The global reference is shared and frozen;
each target condition records the exact indices used for its deterministic
nearest-length reference. Per-example sufficient statistics are compressed
NPZ files; vocabulary logits and raw full-experiment router logits are never
saved.

A collector skips an existing result only after validating immutable run and
reference identities, revisions, sample IDs, schemas, shapes, required files,
and SHA-256 content digests. The staged Slurm workflow uses
`afterok` dependencies and filesystem success gates. A smoke or invariance
failure therefore blocks reference/full jobs.

## Delta configuration

The scripts use the locally confirmed settings:

```text
GPU account: supplied via DELTA_GPU_ACCOUNT after `/sw/user/scripts/accounts`
CPU account: supplied via DELTA_CPU_ACCOUNT for aggregation
partition: gpuA100x4
GPU:       1 A100 per task
Python:    /projects/bexq/yxu30/conda/envs/olmoe/bin/python
HF cache:  /work/hdd/bexq/yxu30/hf
```

The historical account `bexq-delta-gpu` was rejected by Slurm on 2026-07-13,
so it is deliberately not hard-coded. Every GPU job prints `hostname`,
`SLURM_JOB_ID`, and full `nvidia-smi` output
before Python starts. A trap writes job ID, host, partition, account, GPU data,
runtime, and exit status under `results/olmoe_phase0_v2/manifests`. Array task
IDs are included in manifest filenames. Aggregation runs on the CPU partition.

## Tests

CPU-safe tests use the standard library runner:

```bash
cd /u/yxu30/moe-post-training
module load pytorch-conda/2.8
python -m unittest discover -s tests -v
```

The small A100 stage additionally reruns the same eight examples at batch sizes
1 and 4 and checks exact hard counts plus floating-point and per-example padding
invariance.
