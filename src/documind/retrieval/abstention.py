"""Evidence-based abstention decision logic, dev-split calibration, and metrics."""

from __future__ import annotations

from dataclasses import dataclass
import re


_TERM_RE = re.compile(r"[a-z0-9]+(?:[_./:+-][a-z0-9]+)*", re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


@dataclass(frozen=True, slots=True)
class AbstentionConfig:
    """Thresholds calibrated on the development partition before held-out evaluation."""

    min_top_score: float
    min_support_overlap: float = 0.25


@dataclass(frozen=True, slots=True)
class AbstentionDecision:
    """Result of checking whether retrieved evidence supports answering."""

    abstained: bool
    reason: str
    top_score: float
    support_overlap: float


def compute_evidence_overlap(question: str, passages: list[str]) -> float:
    """Fraction of non-stopword question terms matched in top retrieved passages."""
    q_terms = {
        tok.casefold()
        for tok in _TERM_RE.findall(question)
        if len(tok) > 1 and tok.casefold() not in _STOPWORDS
    }
    if not q_terms:
        return 0.0
    corpus_terms: set[str] = set()
    for passage in passages:
        for tok in _TERM_RE.findall(passage):
            corpus_terms.add(tok.casefold())
    if not corpus_terms:
        return 0.0
    return len(q_terms & corpus_terms) / len(q_terms)


def decide_abstention(
    *,
    question: str,
    top_scores: list[float],
    top_passage_texts: list[str],
    config: AbstentionConfig,
) -> AbstentionDecision:
    """Abstain when retrieval score or passage term overlap is below calibrated thresholds."""
    if not question.strip():
        raise ValueError("question cannot be empty")
    top_score = max(top_scores) if top_scores else 0.0
    overlap = compute_evidence_overlap(question, top_passage_texts)

    if not top_scores or top_score < config.min_top_score:
        return AbstentionDecision(
            abstained=True,
            reason=f"top_score_below_threshold:{top_score:.6f}<{config.min_top_score:.6f}",
            top_score=top_score,
            support_overlap=overlap,
        )
    if overlap < config.min_support_overlap:
        return AbstentionDecision(
            abstained=True,
            reason=f"low_evidence_overlap:{overlap:.4f}<{config.min_support_overlap:.4f}",
            top_score=top_score,
            support_overlap=overlap,
        )
    return AbstentionDecision(
        abstained=False,
        reason="sufficient_evidence",
        top_score=top_score,
        support_overlap=overlap,
    )


def calibrate_abstention_config(
    dev_observations: list[tuple[bool, float, float]],
    *,
    min_top_score_grid: list[float] | None = None,
    min_overlap_grid: list[float] | None = None,
    max_false_abstention_rate: float = 0.15,
) -> AbstentionConfig:
    """Calibrate thresholds strictly on dev observations of (is_answerable, top_score, overlap).

    Chooses the configuration maximizing abstention accuracy while keeping
    false_abstention_rate <= max_false_abstention_rate.
    """
    if not dev_observations:
        raise ValueError("dev_observations cannot be empty")
    if not 0.0 <= max_false_abstention_rate <= 1.0:
        raise ValueError("max_false_abstention_rate must be between 0.0 and 1.0")

    score_candidates = min_top_score_grid or [
        round(0.002 * i, 6) for i in range(1, 51)
    ]
    overlap_candidates = min_overlap_grid or [0.15, 0.20, 0.25, 0.30, 0.35]

    answerable_total = sum(1 for is_ans, _, _ in dev_observations if is_ans)
    best_cfg = AbstentionConfig(
        min_top_score=score_candidates[0],
        min_support_overlap=overlap_candidates[0],
    )
    best_score_key = (-1.0, -1.0)

    for s_thresh in score_candidates:
        for o_thresh in overlap_candidates:
            correct = 0
            false_abstentions = 0
            for is_ans, top_score, overlap in dev_observations:
                pred_abstain = (top_score < s_thresh) or (overlap < o_thresh)
                expected_abstain = not is_ans
                if pred_abstain == expected_abstain:
                    correct += 1
                if is_ans and pred_abstain:
                    false_abstentions += 1

            far = (false_abstentions / answerable_total) if answerable_total else 0.0
            acc = correct / len(dev_observations)
            if far <= max_false_abstention_rate:
                key = (acc, -far)
                if key > best_score_key:
                    best_score_key = key
                    best_cfg = AbstentionConfig(
                        min_top_score=s_thresh,
                        min_support_overlap=o_thresh,
                    )

    return best_cfg


def compute_abstention_metrics(
    *,
    is_answerable: list[bool],
    predicted_abstained: list[bool],
    answered_correct: list[bool | None],
) -> dict[str, float | int | None]:
    """Compute abstention accuracy, false answer rate, false abstention rate,
    answer coverage, and selective accuracy.
    """
    n = len(is_answerable)
    if n == 0 or not (len(predicted_abstained) == n and len(answered_correct) == n):
        raise ValueError("Input lists must be non-empty and of equal length")

    expected_abstain = [not flag for flag in is_answerable]
    correct_decisions = sum(
        1 for exp, pred in zip(expected_abstain, predicted_abstained) if exp == pred
    )

    unanswerable_n = sum(1 for flag in is_answerable if not flag)
    false_answers = sum(
        1
        for flag, pred in zip(is_answerable, predicted_abstained)
        if (not flag) and (not pred)
    )

    answerable_n = sum(1 for flag in is_answerable if flag)
    false_abstentions = sum(
        1 for flag, pred in zip(is_answerable, predicted_abstained) if flag and pred
    )

    answered_idx = [i for i, pred in enumerate(predicted_abstained) if not pred]
    graded = [answered_correct[i] for i in answered_idx if answered_correct[i] is not None]

    return {
        "total_cases": n,
        "unanswerable_cases": unanswerable_n,
        "answerable_cases": answerable_n,
        "answered_cases": len(answered_idx),
        "abstention_accuracy": correct_decisions / n,
        "false_answer_rate": (false_answers / unanswerable_n) if unanswerable_n else None,
        "false_abstention_rate": (false_abstentions / answerable_n) if answerable_n else None,
        "answer_coverage": len(answered_idx) / n,
        "selective_accuracy": (
            (sum(1 for ok in graded if ok) / len(graded)) if graded else None
        ),
    }