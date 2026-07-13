from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from .identity import digest_json


TEXT_KEYS = ("text", "content", "document", "doc", "body", "raw_content", "source_text")
ID_KEYS = ("id", "doc_id", "document_id", "url", "uri", "path", "source_id")


def _walk_mapping(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            yield path, child
            yield from _walk_mapping(child, path)


def extract_reference_text(row: dict) -> tuple[str, str]:
    candidates = []
    for path, value in _walk_mapping(row):
        leaf = path.rsplit(".", 1)[-1].lower()
        if leaf in TEXT_KEYS and isinstance(value, str) and value.strip():
            candidates.append((TEXT_KEYS.index(leaf), path, value))
    if not candidates:
        raise ValueError("reference_row_has_no_supported_text_field")
    _, path, text = min(candidates, key=lambda x: (x[0], x[1]))
    return text, path


def extract_source_locator(row: dict) -> str | None:
    for path, value in _walk_mapping(row):
        if path.rsplit(".", 1)[-1].lower() in ID_KEYS and isinstance(value, (str, int)):
            return f"{path}={value}"
    return None


def _score(seed: int, sample_id: str) -> str:
    return hashlib.sha256(f"{seed}:{sample_id}".encode()).hexdigest()


def select_reference_records(cfg: dict, tokenizer, count: int) -> tuple[list[dict], dict]:
    """Deterministic bounded hash sample from a pinned, buffer-shuffled stream."""
    from datasets import load_dataset
    spec = cfg["data"]["reference"]
    revision = spec["revision"]
    if len(revision) != 40:
        raise ValueError("Reference dataset revision must be an exact commit")
    candidate_limit = max(count, int(spec["candidate_windows"]))
    stream = load_dataset(spec["name"], spec.get("config"), split=spec["split"], streaming=True,
                          revision=revision, cache_dir=cfg["data"].get("cache_dir"))
    stream = stream.shuffle(seed=spec["seed"], buffer_size=spec["shuffle_buffer"])
    window_size = cfg["model"]["max_length"] - tokenizer.num_special_tokens_to_add(pair=False)
    candidates: dict[str, dict] = {}
    skipped_fields = 0
    documents_seen = 0
    for stream_ordinal, row in enumerate(stream):
        documents_seen += 1
        try:
            text, text_field = extract_reference_text(dict(row))
        except ValueError:
            skipped_fields += 1
            continue
        full_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        locator = extract_source_locator(dict(row))
        token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        for window_index, start in enumerate(range(0, len(token_ids), window_size)):
            content_ids = [int(x) for x in token_ids[start:start + window_size]]
            if len(content_ids) < spec["min_tokens"]:
                continue
            sample_id = f"sha256:{full_hash}:window:{window_index}:start:{start}"
            candidates.setdefault(sample_id, {
                "sample_id": sample_id,
                "source_content_sha256": full_hash,
                "source_locator": locator,
                "source_stream_ordinal": stream_ordinal,
                "text_field": text_field,
                "window_index": window_index,
                "window_start_token": start,
                "content_token_ids": content_ids,
                # Debug-only; collection always consumes content_token_ids.
                "processed_text_debug": tokenizer.decode(content_ids, skip_special_tokens=True),
            })
            if len(candidates) >= candidate_limit:
                break
        if len(candidates) >= candidate_limit:
            break
    if len(candidates) < count:
        raise RuntimeError(f"Only {len(candidates)} unique reference windows found for requested {count}")
    records = sorted(candidates.values(), key=lambda r: (_score(spec["seed"], r["sample_id"]), r["sample_id"]))[:count]
    metadata = {
        "dataset": spec["name"], "dataset_revision": revision, "split": spec["split"],
        "sampling_policy": spec["sampling_policy"], "seed": spec["seed"],
        "shuffle_buffer": spec["shuffle_buffer"], "candidate_windows": candidate_limit,
        "documents_seen": documents_seen, "rows_without_supported_text": skipped_fields,
        "count": len(records), "sample_ids": [r["sample_id"] for r in records],
        "sample_ids_sha256": digest_json([r["sample_id"] for r in records]),
        "records_sha256": digest_json(records),
    }
    return records, metadata


def write_reference_cache(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def read_reference_cache(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]

