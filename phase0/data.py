from __future__ import annotations

import math
import random
import re
from collections import defaultdict
from typing import Iterable


LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def normalize_ws(value: object) -> str:
    return re.sub(r"[ \t]+", " ", str(value).replace("\r\n", "\n").replace("\r", "\n")).strip()


def _base(dataset: str, subset: str | None, source_index: int | str) -> dict:
    return {
        "dataset": dataset, "subset": subset, "example_id": str(source_index),
        "question": "", "choices": None, "correct_label": None,
        "short_answer": "", "full_answer": None, "subject": None,
        "topic": None, "raw_source_index": source_index,
    }


def adapt_gsm8k(row: dict, source_index: int) -> dict:
    answer = str(row["answer"])
    if "####" not in answer:
        raise ValueError(f"GSM8K example {source_index} has no #### delimiter")
    out = _base("gsm8k", "main", source_index)
    out.update(question=normalize_ws(row["question"]), short_answer=answer.rsplit("####", 1)[1].strip(),
               full_answer=answer, raw_answer=answer)
    return out


def adapt_medmcqa(row: dict, source_index: int) -> dict:
    cop = int(row["cop"])
    # Hugging Face exposes `cop` as ClassLabel indices 0..3 even though older
    # prose in the dataset card describes source values as 1..4.
    if cop not in range(4):
        raise ValueError(f"Invalid MedMCQA cop={cop}")
    choices = [{"label": LABELS[i], "text": normalize_ws(row[f"op{c}"])}
               for i, c in enumerate("abcd")]
    out = _base("medmcqa", None, source_index)
    label = LABELS[cop]
    out.update(example_id=str(row.get("id", source_index)), question=normalize_ws(row["question"]),
               choices=choices, correct_label=label, short_answer=label,
               full_answer=row.get("exp"), subject=row.get("subject_name"), topic=row.get("topic_name"))
    return out


def adapt_arc(row: dict, source_index: int) -> dict:
    source_labels = [str(x) for x in row["choices"]["label"]]
    texts = list(row["choices"]["text"])
    matches = [i for i, value in enumerate(source_labels) if value == str(row["answerKey"])]
    if len(matches) != 1:
        raise ValueError(f"ARC answerKey must match exactly once, got {matches}")
    choices = [{"label": LABELS[i], "text": normalize_ws(text)} for i, text in enumerate(texts)]
    label = LABELS[matches[0]]
    out = _base("arc_challenge", "ARC-Challenge", source_index)
    out.update(example_id=str(row.get("id", source_index)), question=normalize_ws(row["question"]),
               choices=choices, correct_label=label, short_answer=label)
    return out


def adapt_mmlu(row: dict, source_index: int) -> dict:
    answer = int(row["answer"])
    choices = [{"label": LABELS[i], "text": normalize_ws(text)} for i, text in enumerate(row["choices"])]
    if not 0 <= answer < len(choices):
        raise ValueError(f"Invalid MMLU answer={answer}")
    label = LABELS[answer]
    out = _base("mmlu", "all", source_index)
    out.update(question=normalize_ws(row["question"]), choices=choices,
               correct_label=label, short_answer=label, subject=row.get("subject"))
    return out


ADAPTERS = {"gsm8k": adapt_gsm8k, "medmcqa": adapt_medmcqa,
            "arc_challenge": adapt_arc, "mmlu": adapt_mmlu}


def validate_normalized(row: dict) -> None:
    required = {"dataset", "subset", "example_id", "question", "choices", "correct_label",
                "short_answer", "full_answer", "subject", "topic", "raw_source_index"}
    missing = required.difference(row)
    if missing:
        raise ValueError(f"Normalized example missing {sorted(missing)}")
    if row["choices"] is not None:
        matches = [c for c in row["choices"] if c["label"] == row["correct_label"]]
        if len(matches) != 1 or row["short_answer"] != row["correct_label"]:
            raise ValueError("Normalized MCQ answer does not match exactly one choice")


def uniform_indices(n: int, count: int, seed: int) -> list[int]:
    if count > n:
        raise ValueError(f"Cannot sample {count} without replacement from {n}")
    return sorted(random.Random(seed).sample(range(n), count))


def stratified_indices(strata: Iterable[object], count: int, seed: int) -> list[int]:
    """Deterministic proportional allocation using largest remainders."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, value in enumerate(strata):
        groups[str(value)].append(i)
    n = sum(map(len, groups.values()))
    if count > n:
        raise ValueError(f"Cannot sample {count} without replacement from {n}")
    exact = {g: count * len(v) / n for g, v in groups.items()}
    allocation = {g: min(len(groups[g]), int(math.floor(x))) for g, x in exact.items()}
    remaining = count - sum(allocation.values())
    order = sorted(groups, key=lambda g: (-(exact[g] - allocation[g]), g))
    for g in order:
        if remaining and allocation[g] < len(groups[g]):
            allocation[g] += 1
            remaining -= 1
    rng = random.Random(seed)
    chosen = []
    for g in sorted(groups):
        chosen.extend(rng.sample(groups[g], allocation[g]))
    assert len(chosen) == count and len(set(chosen)) == count
    return sorted(chosen)


DATASETS = {
    "gsm8k": {"name": "openai/gsm8k", "config": "main", "split": "train", "stratum": None},
    "medmcqa": {"name": "openlifescienceai/medmcqa", "config": None, "split": "train", "stratum": "subject_name"},
    "arc_challenge": {"name": "allenai/ai2_arc", "config": "ARC-Challenge", "split": "train", "stratum": None},
    "mmlu": {"name": "cais/mmlu", "config": "all", "split": "validation", "stratum": "subject"},
}


def load_and_sample(dataset_key: str, count: int, seed: int, cache_dir: str | None = None,
                    revision: str | None = None) -> tuple[list[dict], list[int]]:
    from datasets import load_dataset
    spec = DATASETS[dataset_key]
    if not revision:
        raise ValueError(f"An immutable dataset revision is required for {dataset_key}")
    ds = load_dataset(spec["name"], spec["config"], split=spec["split"], cache_dir=cache_dir, revision=revision)
    stratum = spec["stratum"]
    indices = (stratified_indices(ds[stratum], count, seed) if stratum else uniform_indices(len(ds), count, seed))
    examples = [ADAPTERS[dataset_key](dict(ds[i]), i) for i in indices]
    for example in examples:
        validate_normalized(example)
    return examples, indices
