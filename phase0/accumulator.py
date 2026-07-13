from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SufficientStatistics:
    prompt_hard_count: np.ndarray
    prompt_soft_mass: np.ndarray
    answer_hard_count: np.ndarray
    answer_hard_loss_sum: np.ndarray
    answer_soft_mass: np.ndarray
    answer_soft_loss_sum: np.ndarray
    answer_loss_sum: float = 0.0
    answer_token_count: int = 0
    prompt_token_count: int = 0

    @classmethod
    def zeros(cls, layers: int, experts: int) -> "SufficientStatistics":
        arrays = [np.zeros((layers, experts), dtype=np.float64) for _ in range(6)]
        return cls(*arrays)

    def add(self, other: "SufficientStatistics") -> None:
        for name in ("prompt_hard_count", "prompt_soft_mass", "answer_hard_count",
                     "answer_hard_loss_sum", "answer_soft_mass", "answer_soft_loss_sum"):
            getattr(self, name)[:] += getattr(other, name)
        self.answer_loss_sum += other.answer_loss_sum
        self.answer_token_count += other.answer_token_count
        self.prompt_token_count += other.prompt_token_count


def router_probabilities(router_values, values_are_probabilities: bool = False):
    import torch
    x = router_values.float()
    if values_are_probabilities:
        if torch.any(x < 0) or not torch.allclose(x.sum(-1), torch.ones_like(x[..., 0]), atol=1e-4, rtol=1e-4):
            raise AssertionError("Post-softmax router values are invalid")
        return x
    return torch.softmax(x, dim=-1)


def normalize_router_shape(router, batch: int, seq: int, experts: int):
    if router.ndim == 2 and router.shape == (batch * seq, experts):
        return router.reshape(batch, seq, experts)
    if router.ndim == 3 and router.shape == (batch, seq, experts):
        return router
    raise AssertionError(f"Unexpected router shape {tuple(router.shape)}; expected {(batch, seq, experts)}")


def collect_batch(logits, routers, input_ids, attention_mask, prompt_mask, answer_mask,
                  top_k: int, num_experts: int, values_are_probabilities: bool = False) -> SufficientStatistics:
    import torch
    import torch.nn.functional as F
    batch, seq = input_ids.shape
    layers = len(routers)
    stats = SufficientStatistics.zeros(layers, num_experts)
    shift_loss = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.shape[-1]),
                                 input_ids[:, 1:].reshape(-1), reduction="none").reshape(batch, seq - 1)
    valid_answer = answer_mask[:, 1:].bool() & attention_mask[:, 1:].bool()
    stats.answer_loss_sum = float(shift_loss[valid_answer].double().sum().cpu())
    stats.answer_token_count = int(valid_answer.sum().cpu())
    stats.prompt_token_count = int((prompt_mask.bool() & attention_mask.bool()).sum().cpu())
    for layer, raw in enumerate(routers):
        raw = normalize_router_shape(raw, batch, seq, num_experts)
        probs = router_probabilities(raw, values_are_probabilities)
        if not torch.isfinite(probs).all() or torch.any(probs < 0):
            raise AssertionError("Invalid router probabilities")
        if not torch.allclose(probs.sum(-1), torch.ones_like(probs[..., 0]), atol=1e-4, rtol=1e-4):
            raise AssertionError("Router probabilities do not sum to one")
        indices = torch.topk(probs, top_k, dim=-1).indices
        if not torch.equal(indices, torch.topk(raw, top_k, dim=-1).indices):
            raise AssertionError("Top-k indices changed after probability conversion")
        onehot = F.one_hot(indices, num_classes=num_experts).sum(-2).float()
        pm = (prompt_mask.bool() & attention_mask.bool()).unsqueeze(-1)
        stats.prompt_hard_count[layer] = (onehot * pm).sum((0, 1)).double().cpu().numpy()
        stats.prompt_soft_mass[layer] = (probs * pm).sum((0, 1)).double().cpu().numpy()
        # Causal alignment: loss for original token i uses router at i-1.
        aligned_probs, aligned_onehot = probs[:, :-1], onehot[:, :-1]
        am = valid_answer.unsqueeze(-1)
        loss = shift_loss.unsqueeze(-1)
        stats.answer_hard_count[layer] = (aligned_onehot * am).sum((0, 1)).double().cpu().numpy()
        stats.answer_hard_loss_sum[layer] = (aligned_onehot * am * loss).sum((0, 1)).double().cpu().numpy()
        stats.answer_soft_mass[layer] = (aligned_probs * am).sum((0, 1)).double().cpu().numpy()
        stats.answer_soft_loss_sum[layer] = (aligned_probs * am * loss).sum((0, 1)).double().cpu().numpy()
    expected = stats.prompt_token_count * top_k
    if not np.all(stats.prompt_hard_count.sum(1) == expected):
        raise AssertionError("Hard assignment invariant failed")
    if not np.allclose(stats.prompt_soft_mass.sum(1), stats.prompt_token_count, atol=1e-4):
        raise AssertionError("Soft mass invariant failed")
    answer_expected = stats.answer_token_count * top_k
    if not np.all(stats.answer_hard_count.sum(1) == answer_expected):
        raise AssertionError("Causally aligned hard answer assignment invariant failed")
    if not np.allclose(stats.answer_soft_mass.sum(1), stats.answer_token_count, atol=1e-4):
        raise AssertionError("Causally aligned soft answer mass invariant failed")
    return stats
