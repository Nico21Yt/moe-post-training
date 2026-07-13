#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from phase0.config import load_config, results_root
from phase0 import SCHEMA_VERSION
from phase0.identity import (build_artifact_hashes, digest_json, ensure_immutable_run_metadata,
                             validate_resolved_model_commit)
from phase0.io_utils import (atomic_json, environment_manifest, environment_manifest_path,
                             write_csv, write_parquet)
from phase0.metrics import effective_experts, entropy, load_cv, load_gini, normalized_entropy, top_load
from phase0.model import load_model_and_tokenizer, load_tokenizer
from phase0.reference_data import read_reference_cache, select_reference_records, write_reference_cache
from phase0.resume import validate_reference_outputs
from phase0.runner import reference_tokenized_ids, run_tokenized, save_npz


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--count", type=int)
    args = ap.parse_args(); cfg = load_config(args.config); root = results_root(cfg)
    identity = ensure_immutable_run_metadata(root, cfg)
    count = args.count or cfg["data"]["reference"]["count"]
    expected = {"run_id": cfg["run"]["id"], "config_sha256": identity["config_sha256"],
                "model_commit": identity["model_commit"], "reference_revision": identity["reference_revision"],
                "sampling_policy": identity["reference_sampling_policy"], "count": count,
                "num_layers": cfg["routing"]["num_layers"], "num_experts": cfg["routing"]["num_experts"]}
    done = root / "reference" / "_SUCCESS.json"
    if done.exists():
        validate_reference_outputs(root / "reference", json.loads(done.read_text()), expected)
        print(f"Validated completed reference collection, skipping: {done}"); return
    ref_dir = root / "reference"; ref_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(cfg)
    cache_path = ref_dir / "selected_examples.jsonl"
    cache_meta_path = ref_dir / "selected_examples_metadata.json"
    if cache_path.exists() and cache_meta_path.exists():
        records = read_reference_cache(cache_path); selection_meta = json.loads(cache_meta_path.read_text())
        if selection_meta.get("count") != count or selection_meta.get("dataset_revision") != identity["reference_revision"]:
            raise RuntimeError("Existing selected reference cache is incompatible; use a new run ID")
        if selection_meta.get("records_sha256") != digest_json(records):
            raise RuntimeError("Selected reference cache content digest mismatch")
    else:
        records, selection_meta = select_reference_records(cfg, tokenizer, count)
        write_reference_cache(cache_path, records); atomic_json(cache_meta_path, selection_meta)
    ids = [record["sample_id"] for record in records]
    toks = reference_tokenized_ids(records, tokenizer)
    model, tokenizer, allocation, tv = load_model_and_tokenizer(cfg, tokenizer)
    validate_resolved_model_commit(cfg, allocation["resolved_model_commit"])
    total, arrays, runtime = run_tokenized(model, toks, cfg["run"]["batch_size"], tokenizer.pad_token_id,
        cfg["routing"]["num_layers"], cfg["routing"]["num_experts"], cfg["routing"]["top_k"])
    lengths = np.asarray([sum(x.prompt_content_mask) for x in toks])
    save_npz(ref_dir / "per_example_stats.npz", arrays, lengths=lengths, sample_ids=np.asarray(ids))
    layer_rows, expert_rows = [], []
    for layer in range(cfg["routing"]["num_layers"]):
        h, s = total.prompt_hard_count[layer], total.prompt_soft_mass[layer]
        layer_rows.append({"run_id": cfg["run"]["id"], "layer_index_zero_based": layer,
            "layer_index_one_based": layer + 1, "num_tokens": total.prompt_token_count,
            "hard_entropy": entropy(h), "hard_entropy_normalized": normalized_entropy(h),
            "soft_entropy": entropy(s), "soft_entropy_normalized": normalized_entropy(s),
            "effective_experts_hard": effective_experts(h), "effective_experts_soft": effective_experts(s),
            "max_load_hard": h.max()/h.sum(), "top_1_load_hard": top_load(h,1),
            "top_5_load_hard": top_load(h,5), "top_10_load_hard": top_load(h,10),
            "load_cv_hard": load_cv(h), "load_gini_hard": load_gini(h)})
        for expert in range(cfg["routing"]["num_experts"]):
            expert_rows.append({"run_id": cfg["run"]["id"], "layer": layer, "expert": expert,
                "hard_assignment_count": h[expert], "hard_load_fraction": h[expert]/h.sum(),
                "soft_mass": s[expert], "soft_load_fraction": s[expert]/s.sum()})
    write_csv(ref_dir / "global_per_layer.csv", layer_rows)
    write_parquet(ref_dir / "global_per_expert.parquet", expert_rows)
    reference_identity = digest_json({"model_commit": identity["model_commit"],
        "dataset_revision": identity["reference_revision"], "sample_ids": ids,
        "records_sha256": selection_meta["records_sha256"]})
    atomic_json(ref_dir / "reference_metadata.json", {**expected, "schema_version": SCHEMA_VERSION,
        "reference_identity": reference_identity, "sample_ids": ids,
        "sample_ids_sha256": digest_json(ids), "records_sha256": selection_meta["records_sha256"], **runtime})
    manifests = root / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    atomic_json(environment_manifest_path(root, "reference"), environment_manifest(allocation, cfg, tv))
    atomic_json(manifests / "reference_sample_indices.json", ids)
    artifacts = [ref_dir / name for name in ("per_example_stats.npz", "global_per_layer.csv",
        "global_per_expert.parquet", "reference_metadata.json", "selected_examples.jsonl",
        "selected_examples_metadata.json")]
    success = {**expected, "schema_version": SCHEMA_VERSION, "stage": "reference",
               "reference_identity": reference_identity, "sample_ids_sha256": digest_json(ids),
               "artifact_sha256": build_artifact_hashes(artifacts), **runtime}
    atomic_json(ref_dir / "_SUCCESS.json", success)


if __name__ == "__main__": main()
