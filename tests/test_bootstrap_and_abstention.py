from __future__ import annotations

import pytest

from documind.retrieval.abstention import (
    AbstentionConfig,
    calibrate_abstention_config,
    compute_abstention_metrics,
    decide_abstention,
)
from documind.retrieval.stats import bootstrap_metric_ci, paired_bootstrap_comparison


def test_bootstrap_ci_is_reproducible_and_bounds_mean() -> None:
    scores = [1.0, 0.0, 1.0, 0.5, 0.0, 1.0, 0.25, 0.75]
    r1 = bootstrap_metric_ci(scores, n_resamples=1000, seed=42)
    r2 = bootstrap_metric_ci(scores, n_resamples=1000, seed=42)

    assert r1 == r2
    assert r1.ci_low <= r1.mean <= r1.ci_high


def test_paired_comparison_counts_wins_losses_ties() -> None:
    a = [1.0, 0.5, 0.0, 0.8]
    b = [0.5, 0.5, 0.2, 0.8]
    comp = paired_bootstrap_comparison(
        a, b, mode_a="hybrid", mode_b="dense", metric="recall@10", n_resamples=1000, seed=42
    )

    assert comp.wins_a == 1
    assert comp.wins_b == 1
    assert comp.ties == 2
    assert comp.mean_diff_a_minus_b == pytest.approx(0.075)


def test_abstention_calibration_and_metrics() -> None:
    dev = [
        (True, 0.032, 0.6),
        (True, 0.025, 0.5),
        (False, 0.008, 0.3),
        (False, 0.010, 0.3),
    ]
    cfg = calibrate_abstention_config(
        dev,
        min_top_score_grid=[0.005, 0.015, 0.020],
        min_overlap_grid=[0.25],
        max_false_abstention_rate=0.25,
    )
    assert cfg.min_top_score == 0.015

    dec = decide_abstention(
        question="What causes MQRC_CLUSTER_RESOLUTION_ERROR?",
        top_scores=[0.004],
        top_passage_texts=["Unrelated note"],
        config=cfg,
    )
    assert dec.abstained is True

    metrics = compute_abstention_metrics(
        is_answerable=[True, False, False],
        predicted_abstained=[False, True, False],
        answered_correct=[True, None, False],
    )
    assert metrics["false_answer_rate"] == pytest.approx(0.5)
    assert metrics["false_abstention_rate"] == pytest.approx(0.0)
    assert metrics["selective_accuracy"] == pytest.approx(0.5)