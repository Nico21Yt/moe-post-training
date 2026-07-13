#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from phase0 import SCHEMA_VERSION
from phase0.config import load_config, results_root
from phase0.data import load_and_sample
from phase0.identity import (build_artifact_hashes, digest_json, ensure_immutable_run_metadata,
                             validate_resolved_model_commit)
from phase0.io_utils import (atomic_json, environment_manifest, environment_manifest_path,
                             write_csv, write_jsonl, write_parquet)
from phase0.metrics import entropy, normalized_entropy
from phase0.model import load_model_and_tokenizer, load_tokenizer
from phase0.prompting import render_example
from phase0.reporting import make_rows, stats_from_per_example
from phase0.resume import validate_reference_outputs, validate_target_outputs
from phase0.runner import run_tokenized, save_npz
from phase0.tokenization import tokenize_rendered, validate_mask_decoding


def nearest_without_replacement(target: np.ndarray, reference: np.ndarray) -> np.ndarray:
    if len(target) > len(reference):
        raise ValueError("Length-matched reference requires at least as many reference windows as target examples")
    remaining = set(range(len(reference))); selected = []
    for length in sorted(target):
        i = min(remaining, key=lambda j: (abs(int(reference[j]) - int(length)), j))
        selected.append(i); remaining.remove(i)
    return np.asarray(selected, dtype=np.int64)


def tokenize_examples(examples: list[dict], answer_mode: str, tokenizer, max_length: int):
    included_examples, rendered_items, tokenized_items, events = [], [], [], []
    for example in examples:
        rendered = render_example(example, answer_mode)
        try:
            item = tokenize_rendered(rendered, tokenizer, max_length)
            validate_mask_decoding(rendered, item, tokenizer)
        except (ValueError, AssertionError) as exc:
            diagnostic = tokenizer(rendered.text, add_special_tokens=True, truncation=False)
            diagnostic_ids = list(diagnostic["input_ids"])
            candidate_removed = diagnostic_ids[:max(0, len(diagnostic_ids) - max_length)]
            events.append({"example_id": example["example_id"], "raw_source_index": example["raw_source_index"],
                           "status": "excluded", "reason": str(exc), "max_length": max_length,
                           "rendered_character_count": len(rendered.text),
                           "original_token_count": len(diagnostic_ids),
                           "candidate_removed_prefix_token_ids": candidate_removed})
            continue
        included_examples.append(example); rendered_items.append(rendered); tokenized_items.append(item)
        events.append({"example_id": example["example_id"], "raw_source_index": example["raw_source_index"],
                       "status": "truncated" if item.truncated else "included", "reason": None,
                       "max_length": max_length, "original_token_count": item.original_token_count,
                       "final_token_count": len(item.input_ids), "removed_prefix_tokens": item.removed_prefix_tokens,
                       "removed_prefix_token_ids": item.removed_prefix_token_ids,
                       "answer_preserved": item.answer_preserved})
    if not tokenized_items:
        raise RuntimeError("No examples remain after tokenization/truncation handling")
    return included_examples, rendered_items, tokenized_items, events


def needs_truncation_sensitivity(events: list[dict], requested_count: int) -> bool:
    affected = sum(event["status"] in {"truncated", "excluded"} for event in events)
    return affected / requested_count > 0.01


def load_reference(root: Path, cfg: dict, identity: dict):
    ref_dir = root / "reference"
    done = ref_dir / "_SUCCESS.json"
    if not done.exists():
        raise FileNotFoundError(f"Reference collection must precede target collection: {done}")
    success = json.loads(done.read_text())
    expected = {"run_id": cfg["run"]["id"], "config_sha256": identity["config_sha256"],
                "model_commit": identity["model_commit"], "reference_revision": identity["reference_revision"],
                "sampling_policy": identity["reference_sampling_policy"], "count": success.get("count"),
                "num_layers": cfg["routing"]["num_layers"], "num_experts": cfg["routing"]["num_experts"]}
    validate_reference_outputs(ref_dir, success, expected)
    metadata = json.loads((ref_dir / "reference_metadata.json").read_text())
    if metadata["reference_identity"] != success["reference_identity"]:
        raise RuntimeError("Reference identity differs between metadata and success marker")
    with np.load(ref_dir / "per_example_stats.npz") as z:
        arrays = {k: z[k] for k in z.files if k not in {"lengths", "sample_ids"}}
        lengths = z["lengths"]
    return success["reference_identity"], arrays, lengths


def write_collection_outputs(out: Path, cfg: dict, dataset: str, seed: int, answer_mode: str,
                             examples: list[dict], rendered, toks, events, arrays, total,
                             reference_identity: str, ref_arrays: dict, ref_lengths: np.ndarray,
                             runtime: dict, max_length: int, write_caches: bool = True):
    out.mkdir(parents=True, exist_ok=True)
    global_ref = stats_from_per_example(ref_arrays)
    target_lengths = np.asarray([sum(x.prompt_content_mask) for x in toks])
    matched_ids = nearest_without_replacement(target_lengths, ref_lengths)
    matched_ref = stats_from_per_example(ref_arrays, matched_ids)
    nll_values = np.divide(arrays["answer_loss_sum"], arrays["answer_token_count"],
                           out=np.full(len(examples), np.nan), where=arrays["answer_token_count"] > 0)
    all_layers, expert_rows = [], None
    for mode, ref in (("global", global_ref), ("length_matched", matched_ref)):
        layers, experts = make_rows(cfg, dataset, examples[0].get("subset"), seed, answer_mode,
            len(examples), sum(x.truncated for x in toks), total, ref, mode,
            reference_identity=reference_identity, answer_nll_values=nll_values, max_length=max_length)
        all_layers.extend(layers)
        if mode == "global": expert_rows = experts
    write_csv(out / "per_layer.csv", all_layers)
    write_parquet(out / "per_expert.parquet", expert_rows)
    per_example_rows = [{"schema_version": SCHEMA_VERSION, "run_id": cfg["run"]["id"],
        "model_revision": cfg["model"]["revision"], "dataset": dataset,
        "dataset_revision": cfg["data"]["datasets"][dataset]["revision"], "seed": seed,
        "answer_mode": answer_mode, "max_length": max_length, "example_id": ex["example_id"],
        "raw_source_index": ex["raw_source_index"], "subject": ex.get("subject"), "topic": ex.get("topic"),
        "prompt_token_count": int(arrays["prompt_token_count"][i]),
        "answer_token_count": int(arrays["answer_token_count"][i]), "example_answer_nll": float(nll_values[i]),
        "truncated": toks[i].truncated, "original_token_count": toks[i].original_token_count,
        "removed_prefix_tokens": toks[i].removed_prefix_tokens} for i, ex in enumerate(examples)]
    write_parquet(out / "per_example.parquet", per_example_rows)
    save_npz(out / "per_example_stats.npz", arrays,
             subjects=np.asarray([x.get("subject") or "" for x in examples]))
    write_jsonl(out / "truncation_events.jsonl", events)
    if write_caches:
        write_jsonl(out / "normalized_examples.jsonl", examples)
        write_jsonl(out / "debug_prompts.jsonl", [{"example_id": examples[i]["example_id"],
            "text": rendered[i].text, "spans": rendered[i].spans,
            "answer_token_indices": np.flatnonzero(toks[i].answer_mask).tolist(),
            "prompt_content_token_indices": np.flatnonzero(toks[i].prompt_content_mask).tolist()}
            for i in range(min(10, len(examples)))])
    matched_rows = []
    for layer in range(cfg["routing"]["num_layers"]):
        hard, soft = matched_ref.prompt_hard_count[layer], matched_ref.prompt_soft_mass[layer]
        matched_rows.append({"schema_version": SCHEMA_VERSION, "run_id": cfg["run"]["id"],
            "dataset": dataset, "dataset_revision": cfg["data"]["datasets"][dataset]["revision"],
            "seed": seed, "answer_mode": answer_mode, "max_length": max_length,
            "reference_identity": reference_identity, "layer_index_zero_based": layer,
            "layer_index_one_based": layer + 1, "num_tokens": matched_ref.prompt_token_count,
            "hard_entropy": entropy(hard), "hard_entropy_normalized": normalized_entropy(hard),
            "soft_entropy": entropy(soft), "soft_entropy_normalized": normalized_entropy(soft)})
    return all_layers, expert_rows, per_example_rows, matched_rows, matched_ids, nll_values


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True, choices=["gsm8k", "medmcqa", "arc_challenge", "mmlu"])
    ap.add_argument("--seed", required=True, type=int); ap.add_argument("--count", type=int)
    ap.add_argument("--answer-mode", choices=["short", "full"], default="short")
    args = ap.parse_args(); cfg = load_config(args.config); root = results_root(cfg)
    identity = ensure_immutable_run_metadata(root, cfg)
    count = args.count or cfg["data"]["calibration_size"]
    if args.answer_mode == "full" and args.dataset != "gsm8k":
        raise ValueError("Full answer sensitivity is defined only for GSM8K")
    dataset_revision = cfg["data"]["datasets"][args.dataset]["revision"]
    examples, indices = load_and_sample(args.dataset, count, args.seed, cfg["data"].get("cache_dir"), dataset_revision)
    selected_ids = [f"{x['raw_source_index']}:{x['example_id']}" for x in examples]
    reference_identity, ref_arrays, ref_lengths = load_reference(root, cfg, identity)
    tokenizer = load_tokenizer(cfg)
    included, rendered, toks, events = tokenize_examples(examples, args.answer_mode, tokenizer, cfg["model"]["max_length"])
    included_ids = [f"{x['raw_source_index']}:{x['example_id']}" for x in included]
    out = root / args.dataset / f"seed_{args.seed}" / args.answer_mode
    expected = {"run_id": cfg["run"]["id"], "config_sha256": identity["config_sha256"],
        "model_commit": identity["model_commit"], "dataset_revision": dataset_revision,
        "reference_identity": reference_identity, "selected_sample_ids_sha256": digest_json(selected_ids),
        "included_sample_ids_sha256": digest_json(included_ids), "requested_examples": count,
        "num_included_examples": len(included), "answer_mode": args.answer_mode,
        "max_length": cfg["model"]["max_length"], "num_layers": cfg["routing"]["num_layers"],
        "num_experts": cfg["routing"]["num_experts"]}
    done = out / "_SUCCESS.json"
    if done.exists():
        validate_target_outputs(out, json.loads(done.read_text()), expected)
        print(f"Validated completed dataset collection, skipping: {done}"); return
    model, tokenizer, allocation, tv = load_model_and_tokenizer(cfg, tokenizer)
    validate_resolved_model_commit(cfg, allocation["resolved_model_commit"])
    total, arrays, runtime = run_tokenized(model, toks, cfg["run"]["batch_size"], tokenizer.pad_token_id,
        cfg["routing"]["num_layers"], cfg["routing"]["num_experts"], cfg["routing"]["top_k"])
    _, _, _, matched_rows, matched_ids, nll_values = write_collection_outputs(out, cfg, args.dataset,
        args.seed, args.answer_mode, included, rendered, toks, events, arrays, total,
        reference_identity, ref_arrays, ref_lengths, runtime, cfg["model"]["max_length"])
    write_csv(root / "reference" / "length_matched" /
              f"{args.dataset}_seed_{args.seed}_{args.answer_mode}.csv", matched_rows)
    write_jsonl(out / "selected_normalized_examples.jsonl", examples)
    summary = {**expected, "schema_version": SCHEMA_VERSION, "dataset": args.dataset, "seed": args.seed,
        "num_excluded_examples": count - len(included), "num_truncated_examples": sum(x.truncated for x in toks),
        "truncation_rate": sum(x.truncated for x in toks) / count,
        "exclusion_rate": (count-len(included)) / count,
        "truncation_or_exclusion_rate": (sum(x.truncated for x in toks)+count-len(included)) / count,
        "corpus_token_weighted_answer_nll": total.answer_loss_sum / total.answer_token_count,
        "mean_example_answer_nll": float(np.mean(nll_values)),
        "std_example_answer_nll": float(np.std(nll_values, ddof=1)) if len(nll_values)>1 else 0.0,
        "median_example_answer_nll": float(np.median(nll_values)), "sample_indices": indices,
        "length_matched_reference_indices": matched_ids.tolist(), **runtime}
    atomic_json(out / "summary.json", summary)
    atomic_json(environment_manifest_path(root, f"{args.dataset}_{args.seed}_{args.answer_mode}"),
                environment_manifest(allocation, cfg, tv))
    atomic_json(root / "manifests" / f"samples_{args.dataset}_{args.seed}_{args.answer_mode}.json",
                {"selected_sample_ids": selected_ids, "included_sample_ids": included_ids,
                 "length_matched_reference_indices": matched_ids.tolist()})
    # Required larger-context sensitivity whenever primary truncation exceeds 1%.
    if needs_truncation_sensitivity(events, count):
        sensitivity_max = cfg["model"]["truncation_sensitivity_max_length"]
        s_examples, s_rendered, s_toks, s_events = tokenize_examples(examples, args.answer_mode, tokenizer, sensitivity_max)
        s_total, s_arrays, s_runtime = run_tokenized(model, s_toks, cfg["run"]["batch_size"], tokenizer.pad_token_id,
            cfg["routing"]["num_layers"], cfg["routing"]["num_experts"], cfg["routing"]["top_k"])
        sensitivity_out = out / f"truncation_sensitivity_max_length_{sensitivity_max}"
        write_collection_outputs(sensitivity_out, cfg, args.dataset, args.seed, args.answer_mode,
            s_examples, s_rendered, s_toks, s_events, s_arrays, s_total, reference_identity,
            ref_arrays, ref_lengths, s_runtime, sensitivity_max, write_caches=False)
        atomic_json(sensitivity_out / "summary.json", {"schema_version": SCHEMA_VERSION,
            "max_length": sensitivity_max, "num_examples": len(s_examples),
            "num_truncated_examples": sum(x.truncated for x in s_toks), **s_runtime})
        sensitivity_artifacts = [sensitivity_out / name for name in ("per_layer.csv", "per_expert.parquet",
            "per_example.parquet", "per_example_stats.npz", "truncation_events.jsonl", "summary.json")]
        atomic_json(sensitivity_out / "_SUCCESS.json", {"schema_version": SCHEMA_VERSION,
            "run_id": cfg["run"]["id"], "model_commit": identity["model_commit"],
            "reference_identity": reference_identity, "max_length": sensitivity_max,
            "num_examples": len(s_examples), "artifact_sha256": build_artifact_hashes(sensitivity_artifacts)})
    artifacts = [out / name for name in ("per_layer.csv", "per_expert.parquet", "per_example.parquet",
        "per_example_stats.npz", "normalized_examples.jsonl", "selected_normalized_examples.jsonl",
        "debug_prompts.jsonl", "truncation_events.jsonl", "summary.json")]
    sensitivity_markers = list(out.glob("truncation_sensitivity_max_length_*/_SUCCESS.json"))
    sensitivity_hashes = {str(path.relative_to(out)): build_artifact_hashes([path])[path.name]
                          for path in sensitivity_markers}
    atomic_json(done, {**expected, "schema_version": SCHEMA_VERSION, "stage": "target",
        "artifact_sha256": build_artifact_hashes(artifacts),
        "sensitivity_success_sha256": sensitivity_hashes, **runtime})


if __name__ == "__main__": main()
