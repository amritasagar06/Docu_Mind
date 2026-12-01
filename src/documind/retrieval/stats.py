from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MetricCI:
    mean: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class PairedComparison:
    mode_a: str
    mode_b: str
    metric: str
    mean_diff_a_minus_b: float
    diff_ci_low: float
    diff_ci_high: float
    wins_a: int
    wins_b: int
    ties: int


def bootstrap_metric_ci(
    values: list[float] | np.ndarray,
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> MetricCI:
    """Compute non-parametric bootstrap mean and (1 - alpha) percentile CI."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("values must be a non-empty 1D array")
    if n_resamples < 100:
        raise ValueError("n_resamples must be at least 100")

    rng = np.random.default_rng(seed)
    n = arr.size
    # Resample question indices with replacement
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = arr[idx].mean(axis=1)

    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)
    ci_low, ci_high = np.percentile(boot_means, [low_q, high_q])
    return MetricCI(
        mean=float(arr.mean()),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
    )


def paired_bootstrap_comparison(
    scores_a: list[float] | np.ndarray,
    scores_b: list[float] | np.ndarray,
    *,
    mode_a: str,
    mode_b: str,
    metric: str,
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
    tol: float = 1e-12,
) -> PairedComparison:
    """Paired bootstrap CI on mean difference (A - B) and per-question win/loss/tie counts."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("scores_a and scores_b must be non-empty 1D arrays of equal length")

    diffs = a - b
    wins_a = int(np.sum(diffs > tol))
    wins_b = int(np.sum(diffs < -tol))
    ties = int(a.size - wins_a - wins_b)

    rng = np.random.default_rng(seed)
    n = a.size
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_diffs = diffs[idx].mean(axis=1)

    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)
    ci_low, ci_high = np.percentile(boot_diffs, [low_q, high_q])

    return PairedComparison(
        mode_a=mode_a,
        mode_b=mode_b,
        metric=metric,
        mean_diff_a_minus_b=float(diffs.mean()),
        diff_ci_low=float(ci_low),
        diff_ci_high=float(ci_high),
        wins_a=wins_a,
        wins_b=wins_b,
        ties=ties,
    )