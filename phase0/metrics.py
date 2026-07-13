from __future__ import annotations

import math
import warnings

import numpy as np


EPS = 1e-12


def distribution(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    if np.any(x < 0) or not np.all(np.isfinite(x)) or x.sum() <= 0:
        raise ValueError("Distribution input must be finite, non-negative, and nonempty")
    return x / x.sum()


def entropy(values: np.ndarray) -> float:
    p = distribution(values)
    nz = p > 0
    return float(-(p[nz] * np.log(p[nz])).sum())


def normalized_entropy(values: np.ndarray) -> float:
    return entropy(values) / math.log(np.asarray(values).size)


def effective_experts(values: np.ndarray) -> float:
    return math.exp(entropy(values))


def load_cv(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=np.float64)
    return float(np.std(x) / np.mean(x)) if np.mean(x) else math.nan


def load_gini(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=np.float64)
    if np.any(x < 0):
        raise ValueError("Gini requires non-negative values")
    if x.sum() == 0:
        return 0.0
    x = np.sort(x)
    n = x.size
    return float((2 * np.dot(np.arange(1, n + 1), x) / (n * x.sum())) - (n + 1) / n)


def top_load(values: np.ndarray, n: int) -> float:
    p = distribution(values)
    return float(np.sort(p)[-min(n, p.size):].sum())


def red(target_entropy: float, reference_entropy: float) -> tuple[float, float]:
    raw = 1.0 - target_entropy / (reference_entropy + EPS)
    return float(raw), float(np.clip(raw, 0.0, 1.0))


def jsd_base2(p_values: np.ndarray, q_values: np.ndarray) -> float:
    p, q = distribution(p_values), distribution(q_values)
    if p.shape != q.shape:
        raise ValueError("JSD distributions must have equal shapes")
    m = (p + q) / 2
    def kl(x):
        nz = x > 0
        return float((x[nz] * np.log2(x[nz] / m[nz])).sum())
    value = 0.5 * (kl(p) + kl(q))
    if not -1e-12 <= value <= 1 + 1e-12:
        raise AssertionError(f"Base-2 JSD outside [0,1]: {value}")
    return float(np.clip(value, 0, 1))


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2 + 1
        i = j
    return ranks


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.size < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        warnings.warn("Correlation undefined for insufficient or constant input", RuntimeWarning)
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return pearson(_rankdata(np.asarray(x)), _rankdata(np.asarray(y)))


def weighted_pearson(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    x, y, w = map(lambda z: np.asarray(z, dtype=np.float64), (x, y, weights))
    if x.size < 2 or np.ptp(x) == 0 or np.ptp(y) == 0 or w.sum() <= 0:
        warnings.warn("Weighted correlation undefined", RuntimeWarning)
        return math.nan
    mx, my = np.sum(w * x) / w.sum(), np.sum(w * y) / w.sum()
    numerator = np.sum(w * (x - mx) * (y - my))
    denominator = math.sqrt(np.sum(w * (x - mx) ** 2) * np.sum(w * (y - my) ** 2))
    return float(numerator / denominator) if denominator else math.nan


def rlc(counts: np.ndarray, loss_sums: np.ndarray, min_count: float = 20,
        min_experts: int = 10, weighted: bool = True) -> dict:
    counts, loss_sums = np.asarray(counts, dtype=np.float64), np.asarray(loss_sums, dtype=np.float64)
    eligible = counts >= min_count
    means = np.divide(loss_sums, counts, out=np.full_like(loss_sums, np.nan), where=counts > 0)
    diagnostics = {"num_valid_experts": int(eligible.sum()), "num_excluded_experts": int((~eligible).sum()),
                   "min_assignment_count": float(np.min(counts)) if counts.size else math.nan,
                   "median_assignment_count": float(np.median(counts)) if counts.size else math.nan}
    if eligible.sum() < min_experts:
        return {"pearson": math.nan, "spearman": math.nan, "weighted_pearson": math.nan,
                "eligible": eligible, "mean_loss": means, "warning": "fewer_than_min_valid_experts", **diagnostics}
    load = counts[eligible] / counts.sum()
    loss = means[eligible]
    p = pearson(load, loss); s = spearman(load, loss)
    wp = weighted_pearson(load, loss, counts[eligible]) if weighted else math.nan
    invalid = []
    if not np.isfinite(p): invalid.append("pearson_undefined_constant_input")
    if not np.isfinite(s): invalid.append("spearman_undefined_constant_input")
    if weighted and not np.isfinite(wp): invalid.append("weighted_pearson_undefined_constant_input")
    return {"pearson": p, "spearman": s, "weighted_pearson": wp,
            "eligible": eligible, "mean_loss": means, "warning": ";".join(invalid), **diagnostics}


def layer_aggregates(values: np.ndarray, kind: str) -> dict:
    x = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(x)
    if not valid.any():
        return {"valid_layer_mean": math.nan, "valid_layer_median": math.nan,
                "max": math.nan, "layer_argmax_zero_based": None, "num_valid_layers": 0}
    result = {"valid_layer_mean": float(np.mean(x[valid])), "valid_layer_median": float(np.median(x[valid])),
              "max": float(np.max(x[valid])), "layer_argmax_zero_based": int(np.nanargmax(x)),
              "num_valid_layers": int(valid.sum())}
    if kind == "red":
        k = math.ceil(len(x) / 3)
        ids = np.argsort(x)[-k:][::-1]
        result.update(all_layer_mean=float(np.mean(x)), top6_mean=float(np.mean(x[ids])),
                      top_layer_ids_zero_based=[int(i) for i in ids])
    if kind == "ead":
        weights = np.arange(1, len(x) + 1, dtype=np.float64)
        weights /= weights.sum()
        result.update(all_layer_mean=float(np.mean(x)), depth_weighted=float(np.sum(weights * x)))
    return result


def exploratory_composites(red_clipped: float, ead: float, rlc_value: float) -> dict:
    if not np.isfinite(rlc_value):
        return {"epmi_a_exploratory": math.nan, "epmi_b_exploratory": math.nan}
    return {"epmi_a_exploratory": (red_clipped + ead + max(0, rlc_value)) / 3,
            "epmi_b_exploratory": (red_clipped + ead + (rlc_value + 1) / 2) / 3}
