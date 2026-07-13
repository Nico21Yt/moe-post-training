from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .prompting import RenderedPrompt


@dataclass
class TokenizedExample:
    input_ids: list[int]
    attention_mask: list[int]
    template_mask: list[bool]
    prompt_content_mask: list[bool]
    answer_mask: list[bool]
    content_mask: list[bool]
    special_token_mask: list[bool]
    truncated: bool
    original_token_count: int = 0
    removed_prefix_tokens: int = 0
    removed_prefix_token_ids: list[int] = field(default_factory=list)
    answer_preserved: bool = True


def _overlaps(offset: tuple[int, int], spans: list[tuple[int, int]]) -> bool:
    a, b = offset
    return a != b and any(a < end and b > start for start, end in spans)


def tokenize_rendered(rendered: RenderedPrompt, tokenizer, max_length: int = 512) -> TokenizedExample:
    # Tokenize without truncation first so answer-preserving left truncation is explicit.
    encoded = tokenizer(rendered.text, add_special_tokens=True, return_offsets_mapping=True,
                        return_special_tokens_mask=True, truncation=False)
    ids = list(encoded["input_ids"])
    offsets = [tuple(x) for x in encoded["offset_mapping"]]
    special = [bool(x) for x in encoded["special_tokens_mask"]]
    # Content has priority for boundary-spanning BPE tokens (for example the
    # token encoding " A" after the fixed "Answer: " prefix). Masks remain
    # disjoint while the gold token is never lost to the template mask.
    answer = [_overlaps(o, rendered.spans["answer"]) and not s for o, s in zip(offsets, special)]
    prompt = [_overlaps(o, rendered.spans["prompt_content"]) and not s and not a
              for o, s, a in zip(offsets, special, answer)]
    template = [_overlaps(o, rendered.spans["template"]) and not s and not a and not p
                for o, s, a, p in zip(offsets, special, answer, prompt)]
    masks = {"template": template, "prompt_content": prompt, "answer": answer}
    original_token_count = len(ids)
    removed_prefix_tokens = 0
    removed_prefix_token_ids: list[int] = []
    truncated = original_token_count > max_length
    if truncated:
        answer_positions = [i for i, x in enumerate(masks["answer"]) if x]
        if not answer_positions:
            raise ValueError("Answer has no token before truncation")
        answer_start = min(answer_positions)
        answer_suffix = len(ids) - answer_start
        if answer_suffix > max_length:
            raise ValueError("Complete answer exceeds max_length")
        start = len(ids) - max_length
        removed_prefix_tokens = start
        removed_prefix_token_ids = ids[:start]
        for key in masks:
            masks[key] = masks[key][start:]
        ids, special = ids[start:], special[start:]
    answer = masks["answer"]
    if not any(answer):
        raise ValueError("Truncation removed all answer tokens")
    content = [p or a for p, a in zip(masks["prompt_content"], answer)]
    attention = [1] * len(ids)
    for metric_mask in (*masks.values(), content):
        if any(x and s for x, s in zip(metric_mask, special)):
            raise AssertionError("Special token leaked into a metric mask")
    if any(a and p for a, p in zip(answer, masks["prompt_content"])) or any(
            a and t for a, t in zip(answer, masks["template"])):
        raise AssertionError("Semantic token masks are not disjoint")
    return TokenizedExample(ids, attention, masks["template"], masks["prompt_content"],
                            answer, content, special, truncated, original_token_count,
                            removed_prefix_tokens, removed_prefix_token_ids, True)


def validate_mask_decoding(rendered: RenderedPrompt, item: TokenizedExample, tokenizer) -> None:
    """Validate answer masking against the actual tokenizer's decoded tokens."""
    answer_text = rendered.text[rendered.spans["answer"][0][0]:rendered.spans["answer"][-1][1]].strip()
    decoded = tokenizer.decode([token for token, keep in zip(item.input_ids, item.answer_mask) if keep],
                               skip_special_tokens=True).strip()
    if answer_text and answer_text not in decoded and decoded not in answer_text:
        raise AssertionError(f"Decoded answer mask mismatch: expected={answer_text!r}, decoded={decoded!r}")
    if not any(item.prompt_content_mask) or not any(item.answer_mask):
        raise AssertionError("Prompt-content and answer masks must both be nonempty")


def collate(items: list[TokenizedExample], pad_token_id: int) -> dict:
    width = max(len(x.input_ids) for x in items)
    out = {key: [] for key in ("input_ids", "attention_mask", "template_mask",
                                "prompt_content_mask", "answer_mask", "content_mask",
                                "special_token_mask")}
    for item in items:
        pad = width - len(item.input_ids)
        out["input_ids"].append(item.input_ids + [pad_token_id] * pad)
        out["attention_mask"].append(item.attention_mask + [0] * pad)
        for key in ("template_mask", "prompt_content_mask", "answer_mask", "content_mask", "special_token_mask"):
            out[key].append(list(getattr(item, key)) + [False] * pad)
    return {k: np.asarray(v) for k, v in out.items()}
