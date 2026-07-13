from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from . import SCHEMA_VERSION
from .identity import digest_json, sha256_file, validate_artifact_hashes
from .schemas import PER_EXPERT_COLUMNS, PER_LAYER_COLUMNS


NPZ_KEYS = {"prompt_hard_count", "prompt_soft_mass", "answer_hard_count", "answer_hard_loss_sum",
            "answer_soft_mass", "answer_soft_loss_sum", "answer_loss_sum", "answer_token_count",
            "prompt_token_count", "subjects"}


def _csv_header_and_rows(path: Path) -> tuple[set[str], int]:
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = sum(1 for _ in reader)
        return set(reader.fieldnames or []), rows


def _parquet_columns_and_rows(path: Path) -> tuple[set[str], int]:
    import pyarrow.parquet as pq
    metadata = pq.read_metadata(path)
    return set(metadata.schema.names), metadata.num_rows


def validate_target_outputs(out: Path, success: dict, expected: dict) -> bool:
    for key, value in expected.items():
        if success.get(key) != value:
            raise RuntimeError(f"Resume identity mismatch for {key}: {success.get(key)!r} != {value!r}")
    if success.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError("Target success marker schema version mismatch")
    required_artifacts = {"per_layer.csv", "per_expert.parquet", "per_example.parquet",
                          "per_example_stats.npz", "normalized_examples.jsonl",
                          "selected_normalized_examples.jsonl", "debug_prompts.jsonl",
                          "truncation_events.jsonl", "summary.json"}
    hashes = success.get("artifact_sha256", {})
    if not required_artifacts.issubset(hashes):
        raise RuntimeError(f"Target success marker omits required artifact hashes: {sorted(required_artifacts.difference(hashes))}")
    validate_artifact_hashes(out, hashes)
    for relative, expected_hash in success.get("sensitivity_success_sha256", {}).items():
        path = out / relative
        if not path.is_file() or sha256_file(path) != expected_hash:
            raise RuntimeError(f"Truncation-sensitivity success marker is missing or changed: {path}")
        sensitivity = json.loads(path.read_text())
        if sensitivity.get("model_commit") != success.get("model_commit") or sensitivity.get("reference_identity") != success.get("reference_identity"):
            raise RuntimeError(f"Truncation-sensitivity identity mismatch: {path}")
        sensitivity_required = {"per_layer.csv", "per_expert.parquet", "per_example.parquet",
                                "per_example_stats.npz", "truncation_events.jsonl", "summary.json"}
        sensitivity_hashes = sensitivity.get("artifact_sha256", {})
        if not sensitivity_required.issubset(sensitivity_hashes):
            raise RuntimeError(f"Sensitivity marker omits artifact hashes: {path}")
        validate_artifact_hashes(path.parent, sensitivity_hashes)
    layer_cols, layer_rows = _csv_header_and_rows(out / "per_layer.csv")
    if not set(PER_LAYER_COLUMNS).issubset(layer_cols) or layer_rows != expected["num_layers"] * 2:
        raise RuntimeError("Per-layer schema or row-count validation failed")
    expert_cols, expert_rows = _parquet_columns_and_rows(out / "per_expert.parquet")
    if not set(PER_EXPERT_COLUMNS).issubset(expert_cols) or expert_rows != expected["num_layers"] * expected["num_experts"]:
        raise RuntimeError("Per-expert schema or row-count validation failed")
    example_cols, example_rows = _parquet_columns_and_rows(out / "per_example.parquet")
    if not {"example_id", "example_answer_nll", "truncated"}.issubset(example_cols):
        raise RuntimeError("Per-example schema validation failed")
    if example_rows != expected["num_included_examples"]:
        raise RuntimeError("Per-example row-count validation failed")
    import pyarrow.parquet as pq
    example_table = pq.read_table(out / "per_example.parquet", columns=["raw_source_index", "example_id"])
    values = example_table.to_pydict()
    output_ids = [f"{raw}:{example}" for raw, example in zip(values["raw_source_index"], values["example_id"])]
    if digest_json(output_ids) != success["included_sample_ids_sha256"]:
        raise RuntimeError("Per-example output identities do not match the selected included samples")
    with np.load(out / "per_example_stats.npz") as z:
        if not NPZ_KEYS.issubset(z.files):
            raise RuntimeError(f"NPZ keys missing: {sorted(NPZ_KEYS.difference(z.files))}")
        if z["prompt_hard_count"].shape != (expected["num_included_examples"], expected["num_layers"], expected["num_experts"]):
            raise RuntimeError("Per-example sufficient-statistics shape mismatch")
        prompt_tokens = z["prompt_token_count"][:, None]
        answer_tokens = z["answer_token_count"][:, None]
        top_k = int(round(z["prompt_hard_count"].sum() / max(1, z["prompt_token_count"].sum() * expected["num_layers"])))
        if top_k <= 0 or not np.all(z["prompt_hard_count"].sum(2) == prompt_tokens * top_k):
            raise RuntimeError("Target hard prompt assignment content invariant failed")
        if not np.allclose(z["prompt_soft_mass"].sum(2), prompt_tokens, atol=1e-5):
            raise RuntimeError("Target soft prompt mass content invariant failed")
        if not np.all(z["answer_hard_count"].sum(2) == answer_tokens * top_k):
            raise RuntimeError("Target hard answer assignment content invariant failed")
        if not np.allclose(z["answer_soft_mass"].sum(2), answer_tokens, atol=1e-5):
            raise RuntimeError("Target soft answer mass content invariant failed")
    return True


def validate_reference_outputs(ref_dir: Path, success: dict, expected: dict) -> bool:
    for key, value in expected.items():
        if success.get(key) != value:
            raise RuntimeError(f"Reference resume identity mismatch for {key}")
    if success.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError("Reference schema version mismatch")
    required_artifacts = {"per_example_stats.npz", "global_per_layer.csv", "global_per_expert.parquet",
                          "reference_metadata.json", "selected_examples.jsonl", "selected_examples_metadata.json"}
    hashes = success.get("artifact_sha256", {})
    if not required_artifacts.issubset(hashes):
        raise RuntimeError(f"Reference marker omits required artifact hashes: {sorted(required_artifacts.difference(hashes))}")
    validate_artifact_hashes(ref_dir, hashes)
    cols, rows = _csv_header_and_rows(ref_dir / "global_per_layer.csv")
    if rows != expected["num_layers"] or not {"hard_entropy", "soft_entropy"}.issubset(cols):
        raise RuntimeError("Reference per-layer content validation failed")
    _, expert_rows = _parquet_columns_and_rows(ref_dir / "global_per_expert.parquet")
    if expert_rows != expected["num_layers"] * expected["num_experts"]:
        raise RuntimeError("Reference per-expert row-count validation failed")
    with np.load(ref_dir / "per_example_stats.npz") as z:
        if z["prompt_hard_count"].shape != (expected["count"], expected["num_layers"], expected["num_experts"]):
            raise RuntimeError("Reference sufficient-statistics shape mismatch")
        if success["sample_ids_sha256"] != digest_json(z["sample_ids"].tolist()):
            raise RuntimeError("Reference selected sample identity mismatch")
        prompt_tokens = z["prompt_token_count"][:, None]
        top_k = int(round(z["prompt_hard_count"].sum() / max(1, z["prompt_token_count"].sum() * expected["num_layers"])))
        if top_k <= 0 or not np.all(z["prompt_hard_count"].sum(2) == prompt_tokens * top_k):
            raise RuntimeError("Reference hard assignment content invariant failed")
        if not np.allclose(z["prompt_soft_mass"].sum(2), prompt_tokens, atol=1e-5):
            raise RuntimeError("Reference soft mass content invariant failed")
    return True
