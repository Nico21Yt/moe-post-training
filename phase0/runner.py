from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .accumulator import SufficientStatistics, collect_batch, normalize_router_shape
from .tokenization import TokenizedExample, collate


def _model_device(model):
    return model.get_input_embeddings().weight.device


def run_tokenized(model, tokenized: list[TokenizedExample], batch_size: int,
                  pad_token_id: int, layers: int, experts: int, top_k: int,
                  save_per_example: bool = True) -> tuple[SufficientStatistics, dict[str, np.ndarray], dict]:
    import torch
    total = SufficientStatistics.zeros(layers, experts)
    per = {name: [] for name in ("prompt_hard_count", "prompt_soft_mass", "answer_hard_count",
                                  "answer_hard_loss_sum", "answer_soft_mass", "answer_soft_loss_sum")}
    per.update(answer_loss_sum=[], answer_token_count=[], prompt_token_count=[])
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for offset in range(0, len(tokenized), batch_size):
        items = tokenized[offset:offset + batch_size]
        batch_np = collate(items, pad_token_id)
        device = _model_device(model)
        tensors = {k: torch.as_tensor(v, device=device) for k, v in batch_np.items()}
        with torch.inference_mode():
            outputs = model(input_ids=tensors["input_ids"], attention_mask=tensors["attention_mask"],
                            output_router_logits=True, use_cache=False, return_dict=True)
        routers = getattr(outputs, "router_logits", None)
        if routers is None or len(routers) != layers:
            raise AssertionError(f"Expected {layers} router tensors, got {None if routers is None else len(routers)}")
        shaped = [normalize_router_shape(x, len(items), tensors["input_ids"].shape[1], experts) for x in routers]
        batch_stats = collect_batch(outputs.logits, shaped, tensors["input_ids"], tensors["attention_mask"],
                                    tensors["prompt_content_mask"], tensors["answer_mask"], top_k, experts)
        total.add(batch_stats)
        if save_per_example:
            for i in range(len(items)):
                one = collect_batch(outputs.logits[i:i+1], [x[i:i+1] for x in shaped],
                                    tensors["input_ids"][i:i+1], tensors["attention_mask"][i:i+1],
                                    tensors["prompt_content_mask"][i:i+1], tensors["answer_mask"][i:i+1],
                                    top_k, experts)
                for key in per:
                    per[key].append(getattr(one, key))
        del outputs, routers, shaped, tensors
    arrays = {k: np.asarray(v) for k, v in per.items()}
    runtime = {"runtime_seconds": time.monotonic() - started,
               "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated())}
    return total, arrays, runtime


def reference_tokenized_ids(records: list[dict], tokenizer) -> list[TokenizedExample]:
    """Build exact reference inputs from cached token IDs without decoding."""
    output = []
    for record in records:
        content_ids = [int(x) for x in record["content_token_ids"]]
        ids = tokenizer.build_inputs_with_special_tokens(content_ids)
        special = [bool(x) for x in tokenizer.get_special_tokens_mask(content_ids, already_has_special_tokens=False)]
        if len(ids) != len(special):
            raise AssertionError("Reference special-token mask shape mismatch")
        content = [not x for x in special]
        zeros = [False] * len(ids)
        output.append(TokenizedExample(ids, [1] * len(ids), zeros, content, zeros, content, special,
                                       False, original_token_count=len(ids), removed_prefix_tokens=0,
                                       removed_prefix_token_ids=[], answer_preserved=True))
    return output


def save_npz(path: Path, arrays: dict[str, np.ndarray], **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays, **extra)
