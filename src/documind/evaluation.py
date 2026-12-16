from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
import statistics
from typing import Iterable

from documind.generation import EvidenceBlock, GroundedAnswer, LLMClient, generate_grounded_answer
from documind.verification import VerificationReport, verify_grounded_answer

_WORD_RE = re.compile(r"[a-z0-9_]+")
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
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "with",
    }
)


@dataclass(frozen=True)
class RAGEvalCase:
    """Input case for end-to-end grounded RAG evaluation."""

    question_id: str
    question: str
    is_answerable: bool
    evidence: list[EvidenceBlock]
    expected_document_ids: tuple[str, ...] = ()
    reference_answer: str | None = None


@dataclass(frozen=True)
class CaseEvaluationResult:
    """Per-case outcome combining generation and deterministic verification."""

    question_id: str
    is_answerable: bool
    abstained: bool
    abstention_reason: str | None
    citations_used: tuple[int, ...]
    verified_citations: tuple[int, ...]
    invalid_citations: tuple[int, ...]
    claim_count: int
    supported_claim_count: int
    unsupported_claim_count: int
    heuristic_confidence: float
    retrieved_expected_doc: bool | None
    reference_token_f1: float | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class EndToEndEvalSummary:
    """Aggregate summary across an end-to-end RAG evaluation batch."""

    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    abstained_cases: int
    answered_cases: int
    abstention_accuracy: float
    answer_coverage: float
    false_abstention_rate: float
    false_answer_rate: float
    selective_accuracy: float | None
    evidence_expected_doc_hit_rate: float | None
    answered_with_valid_citations_rate: float
    claim_support_rate: float
    mean_heuristic_confidence: float
    mean_reference_token_f1: float | None
    cases: tuple[CaseEvaluationResult, ...] = ()

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["cases"] = [asdict(item) for item in self.cases]
        return payload


def _content_tokens(text: str) -> list[str]:
    return [
        tok
        for tok in _WORD_RE.findall(text.lower())
        if len(tok) > 1 and tok not in _STOPWORDS
    ]


def compute_token_f1(prediction: str, reference: str) -> float:
    """Compute content-token overlap F1 between generated and reference text."""
    pred_tokens = _content_tokens(prediction)
    ref_tokens = _content_tokens(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counts: dict[str, int] = {}
    for tok in pred_tokens:
        pred_counts[tok] = pred_counts.get(tok, 0) + 1

    ref_counts: dict[str, int] = {}
    for tok in ref_tokens:
        ref_counts[tok] = ref_counts.get(tok, 0) + 1

    overlap = sum(min(count, ref_counts.get(tok, 0)) for tok, count in pred_counts.items())
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return round((2 * precision * recall) / (precision + recall), 4)


def evaluate_case(
    *,
    case: RAGEvalCase,
    client: LLMClient,
    model: str = "llama3.2:3b",
    min_evidence_chars: int = 20,
    min_support_ratio: float = 0.35,
    reference_f1_threshold: float = 0.25,
) -> tuple[CaseEvaluationResult, GroundedAnswer, VerificationReport]:
    """Run grounded answer generation and verification on a single case."""
    grounded = generate_grounded_answer(
        question=case.question,
        evidence=case.evidence,
        client=client,
        model=model,
        min_evidence_chars=min_evidence_chars,
    )
    report = verify_grounded_answer(
        answer=grounded,
        evidence=case.evidence,
        min_support_ratio=min_support_ratio,
    )

    expected_set = set(case.expected_document_ids)
    if case.is_answerable and expected_set:
        evidence_doc_ids = {block.document_id for block in case.evidence}
        retrieved_expected_doc: bool | None = bool(evidence_doc_ids & expected_set)
    else:
        retrieved_expected_doc = None

    ref_f1: float | None = None
    if case.reference_answer is not None and case.reference_answer.strip():
        if grounded.abstained:
            ref_f1 = 0.0
        else:
            ref_f1 = compute_token_f1(grounded.answer, case.reference_answer)

    claim_count = len(report.claims)
    supported_claim_count = sum(1 for c in report.claims if c.supported)
    unsupported_claim_count = len(report.unsupported_claims)

    result = CaseEvaluationResult(
        question_id=case.question_id,
        is_answerable=case.is_answerable,
        abstained=grounded.abstained,
        abstention_reason=grounded.abstention_reason,
        citations_used=grounded.citations_used,
        verified_citations=report.verified_citations,
        invalid_citations=report.invalid_citations,
        claim_count=claim_count,
        supported_claim_count=supported_claim_count,
        unsupported_claim_count=unsupported_claim_count,
        heuristic_confidence=report.heuristic_confidence,
        retrieved_expected_doc=retrieved_expected_doc,
        reference_token_f1=ref_f1,
        warnings=report.warnings,
    )
    return result, grounded, report


def evaluate_rag_batch(
    cases: Iterable[RAGEvalCase],
    *,
    client: LLMClient,
    model: str = "llama3.2:3b",
    min_evidence_chars: int = 20,
    min_support_ratio: float = 0.35,
    reference_f1_threshold: float = 0.25,
) -> EndToEndEvalSummary:
    """Evaluate a batch of RAG cases and aggregate abstention and grounding metrics."""
    case_list = list(cases)
    results: list[CaseEvaluationResult] = []
    for item in case_list:
        case_res, _, _ = evaluate_case(
            case=item,
            client=client,
            model=model,
            min_evidence_chars=min_evidence_chars,
            min_support_ratio=min_support_ratio,
            reference_f1_threshold=reference_f1_threshold,
        )
        results.append(case_res)

    total = len(results)
    answerable = [r for r in results if r.is_answerable]
    unanswerable = [r for r in results if not r.is_answerable]
    abstained = [r for r in results if r.abstained]
    answered = [r for r in results if not r.abstained]

    false_abstentions = sum(1 for r in answerable if r.abstained)
    false_answers = sum(1 for r in unanswerable if not r.abstained)
    correct_abstentions = sum(1 for r in unanswerable if r.abstained) + sum(
        1 for r in answerable if not r.abstained
    )

    abstention_accuracy = (correct_abstentions / total) if total else 0.0
    answer_coverage = ((len(answerable) - false_abstentions) / len(answerable)) if answerable else 0.0
    false_abstention_rate = (false_abstentions / len(answerable)) if answerable else 0.0
    false_answer_rate = (false_answers / len(unanswerable)) if unanswerable else 0.0

    doc_hits = [r.retrieved_expected_doc for r in results if r.retrieved_expected_doc is not None]
    evidence_doc_hit_rate = (sum(1 for hit in doc_hits if hit) / len(doc_hits)) if doc_hits else None

    answered_valid_cite = sum(
        1 for r in answered if r.verified_citations and not r.invalid_citations
    )
    answered_valid_cite_rate = (answered_valid_cite / len(answered)) if answered else 0.0

    total_claims = sum(r.claim_count for r in answered)
    total_supported_claims = sum(r.supported_claim_count for r in answered)
    claim_support_rate = (total_supported_claims / total_claims) if total_claims else 0.0

    mean_conf = statistics.fmean(r.heuristic_confidence for r in results) if results else 0.0

    f1_scores = [r.reference_token_f1 for r in results if r.reference_token_f1 is not None]
    mean_f1 = statistics.fmean(f1_scores) if f1_scores else None

    answered_with_ref = [r for r in answered if r.reference_token_f1 is not None]
    if answered_with_ref:
        passed_ref = sum(
            1 for r in answered_with_ref if (r.reference_token_f1 or 0.0) >= reference_f1_threshold
        )
        selective_acc: float | None = passed_ref / len(answered_with_ref)
    else:
        selective_acc = None

    return EndToEndEvalSummary(
        total_cases=total,
        answerable_cases=len(answerable),
        unanswerable_cases=len(unanswerable),
        abstained_cases=len(abstained),
        answered_cases=len(answered),
        abstention_accuracy=round(abstention_accuracy, 4),
        answer_coverage=round(answer_coverage, 4),
        false_abstention_rate=round(false_abstention_rate, 4),
        false_answer_rate=round(false_answer_rate, 4),
        selective_accuracy=round(selective_acc, 4) if selective_acc is not None else None,
        evidence_expected_doc_hit_rate=(
            round(evidence_doc_hit_rate, 4) if evidence_doc_hit_rate is not None else None
        ),
        answered_with_valid_citations_rate=round(answered_valid_cite_rate, 4),
        claim_support_rate=round(claim_support_rate, 4),
        mean_heuristic_confidence=round(mean_conf, 4),
        mean_reference_token_f1=round(mean_f1, 4) if mean_f1 is not None else None,
        cases=tuple(results),
    )