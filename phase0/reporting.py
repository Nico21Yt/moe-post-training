from __future__ import annotations

import math

import numpy as np

from . import SCHEMA_VERSION
from .accumulator import SufficientStatistics
from .io_utils import safe_float
from .metrics import (effective_experts, entropy, jsd_base2, load_cv, load_gini,
                      normalized_entropy, red, rlc, top_load)
from .schemas import PER_EXPERT_COLUMNS, PER_LAYER_COLUMNS, validate_rows


def make_rows(cfg: dict, dataset: str, subset: str | None, seed: int, answer_mode: str,
              num_examples: int, num_truncated: int, target: SufficientStatistics,
              reference: SufficientStatistics, reference_mode: str,
              reference_identity: str = "", answer_nll_values: np.ndarray | None = None,
              max_length: int | None = None) -> tuple[list[dict], list[dict]]:
    layer_rows, expert_rows = [], []
    corpus_nll = target.answer_loss_sum / target.answer_token_count if target.answer_token_count else math.nan
    nll = np.asarray(answer_nll_values if answer_nll_values is not None else [], dtype=np.float64)
    nll = nll[np.isfinite(nll)]
    mean_nll = float(np.mean(nll)) if nll.size else math.nan
    std_nll = float(np.std(nll, ddof=1)) if nll.size > 1 else (0.0 if nll.size == 1 else math.nan)
    median_nll = float(np.median(nll)) if nll.size else math.nan
    dataset_revision = cfg["data"]["datasets"][dataset]["revision"]
    max_length = max_length or cfg["model"]["max_length"]
    soft_min_mass = cfg["routing"]["rlc_min_assignments"] / cfg["routing"]["num_experts"]
    for layer in range(cfg["routing"]["num_layers"]):
        th, ts = target.prompt_hard_count[layer], target.prompt_soft_mass[layer]
        rh, rs = reference.prompt_hard_count[layer], reference.prompt_soft_mass[layer]
        hth, hts, hrh, hrs = entropy(th), entropy(ts), entropy(rh), entropy(rs)
        red_h, red_h_clip = red(hth, hrh); red_s, red_s_clip = red(hts, hrs)
        hard_rlc = rlc(target.answer_hard_count[layer], target.answer_hard_loss_sum[layer],
                       cfg["routing"]["rlc_min_assignments"], cfg["routing"]["rlc_min_experts"])
        soft_rlc = rlc(target.answer_soft_mass[layer], target.answer_soft_loss_sum[layer],
                       soft_min_mass, cfg["routing"]["rlc_min_experts"], weighted=False)
        warnings = ";".join(x for x in (hard_rlc["warning"], soft_rlc["warning"]) if x)
        row = dict(schema_version=SCHEMA_VERSION, run_id=cfg["run"]["id"], model_name=cfg["model"]["name"],
                   model_revision=cfg["model"]["revision"], dataset=dataset, dataset_revision=dataset_revision,
                   subset=subset, seed=seed,
                   mask_mode="prompt_content", reference_mode=reference_mode, answer_mode=answer_mode,
                   reference_identity=reference_identity, max_length=max_length,
                   layer_index_zero_based=layer, layer_index_one_based=layer + 1, num_examples=num_examples,
                   num_prompt_tokens=target.prompt_token_count, num_answer_tokens=target.answer_token_count,
                   num_truncated_examples=num_truncated, hard_entropy_target=hth, hard_entropy_reference=hrh,
                   hard_entropy_target_normalized=normalized_entropy(th), hard_entropy_reference_normalized=normalized_entropy(rh),
                   soft_entropy_target=hts, soft_entropy_reference=hrs,
                   effective_experts_hard=effective_experts(th), effective_experts_soft=effective_experts(ts),
                   red_hard_raw=red_h, red_hard_clipped=red_h_clip, red_soft_raw=red_s, red_soft_clipped=red_s_clip,
                   ead_hard=jsd_base2(th, rh), ead_soft=jsd_base2(ts, rs),
                   rlc_hard_pearson=safe_float(hard_rlc["pearson"]), rlc_hard_spearman=safe_float(hard_rlc["spearman"]),
                   rlc_hard_weighted_pearson=safe_float(hard_rlc["weighted_pearson"]),
                   rlc_soft_pearson=safe_float(soft_rlc["pearson"]),
                   num_valid_experts_hard=int(hard_rlc["eligible"].sum()),
                   num_excluded_experts_hard=hard_rlc["num_excluded_experts"],
                   min_assignment_count_hard=hard_rlc["min_assignment_count"],
                   median_assignment_count_hard=hard_rlc["median_assignment_count"],
                   num_valid_experts_soft=int(soft_rlc["eligible"].sum()),
                   num_excluded_experts_soft=soft_rlc["num_excluded_experts"],
                   min_assignment_mass_soft=soft_rlc["min_assignment_count"],
                   median_assignment_mass_soft=soft_rlc["median_assignment_count"],
                   max_load_hard=float(th.max() / th.sum()),
                   top_1_load_hard=top_load(th, 1), top_5_load_hard=top_load(th, 5), top_10_load_hard=top_load(th, 10),
                   load_cv_hard=load_cv(th), load_gini_hard=load_gini(th),
                   max_load_soft=float(ts.max() / ts.sum()), top_1_load_soft=top_load(ts, 1),
                   top_5_load_soft=top_load(ts, 5), top_10_load_soft=top_load(ts, 10),
                   load_cv_soft=load_cv(ts), load_gini_soft=load_gini(ts),
                   corpus_token_weighted_answer_nll=safe_float(corpus_nll),
                   mean_example_answer_nll=safe_float(mean_nll), std_example_answer_nll=safe_float(std_nll),
                   median_example_answer_nll=safe_float(median_nll), mean_answer_nll=safe_float(mean_nll), warnings=warnings)
        layer_rows.append(row)
        for expert in range(cfg["routing"]["num_experts"]):
            ah, asm = target.answer_hard_count[layer, expert], target.answer_soft_mass[layer, expert]
            expert_rows.append(dict(schema_version=SCHEMA_VERSION, run_id=cfg["run"]["id"],
                model_revision=cfg["model"]["revision"], dataset=dataset, dataset_revision=dataset_revision,
                subset=subset, seed=seed, answer_mode=answer_mode, max_length=max_length,
                layer=layer, expert=expert, prompt_hard_assignment_count=th[expert],
                prompt_hard_load_fraction=th[expert] / th.sum(), prompt_soft_mass=ts[expert],
                prompt_soft_load_fraction=ts[expert] / ts.sum(), answer_hard_assignment_count=ah,
                answer_hard_load_fraction=ah / target.answer_hard_count[layer].sum() if target.answer_hard_count[layer].sum() else None,
                answer_hard_loss_sum=target.answer_hard_loss_sum[layer, expert],
                answer_hard_mean_loss=target.answer_hard_loss_sum[layer, expert] / ah if ah else None,
                answer_soft_mass=asm, answer_soft_loss_sum=target.answer_soft_loss_sum[layer, expert],
                answer_soft_mean_loss=target.answer_soft_loss_sum[layer, expert] / asm if asm else None,
                eligible_for_hard_rlc=bool(hard_rlc["eligible"][expert]),
                eligible_for_soft_rlc=bool(soft_rlc["eligible"][expert])))
    validate_rows(layer_rows, PER_LAYER_COLUMNS); validate_rows(expert_rows, PER_EXPERT_COLUMNS)
    return layer_rows, expert_rows


def stats_from_per_example(arrays: dict[str, np.ndarray], indices: np.ndarray | None = None) -> SufficientStatistics:
    if indices is None:
        indices = np.arange(len(arrays["prompt_hard_count"]))
    sums = [arrays[name][indices].sum(0) for name in ("prompt_hard_count", "prompt_soft_mass", "answer_hard_count",
            "answer_hard_loss_sum", "answer_soft_mass", "answer_soft_loss_sum")]
    return SufficientStatistics(*sums,
        answer_loss_sum=float(arrays["answer_loss_sum"][indices].sum()),
        answer_token_count=int(arrays["answer_token_count"][indices].sum()),
        prompt_token_count=int(arrays["prompt_token_count"][indices].sum()))
