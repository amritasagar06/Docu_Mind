from __future__ import annotations

from dataclasses import dataclass, field
import re

from documind.generation import EvidenceBlock, GroundedAnswer

_TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")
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
class ClaimVerification:
    """Verification outcome for a single grounded claim."""

    claim_text: str
    citations: tuple[int, ...]
    has_valid_citations: bool
    supported: bool
    support_ratio: float
    reason: str


@dataclass(frozen=True)
class VerificationReport:
    """Deterministic citation and lexical support check over a GroundedAnswer."""

    abstained: bool
    verified_citations: tuple[int, ...]
    invalid_citations: tuple[int, ...]
    unsupported_claims: tuple[str, ...]
    claims: tuple[ClaimVerification, ...]
    heuristic_confidence: float
    is_calibrated: bool = False
    confidence_note: str = (
        "Unmeasured heuristic score combining valid citation share and lexical overlap; "
        "not a calibrated probability."
    )
    warnings: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class FeedbackRecord:
    """User or reviewer feedback record for an answer and its verification report."""

    question: str
    answer_text: str
    abstained: bool
    helpful: bool
    verified_citations: tuple[int, ...]
    invalid_citations: tuple[int, ...]
    heuristic_confidence: float
    notes: str = ""


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in _TOKEN_PATTERN.findall(text.lower())
        if len(tok) > 1 and tok not in _STOPWORDS
    }


def _lexical_support_ratio(claim_text: str, cited_texts: list[str]) -> float:
    """Fraction of claim content tokens present across the cited evidence blocks."""
    claim_tokens = _content_tokens(claim_text)
    if not claim_tokens:
        return 0.0
    evidence_tokens: set[str] = set()
    for passage in cited_texts:
        evidence_tokens.update(_content_tokens(passage))
    if not evidence_tokens:
        return 0.0
    matched = claim_tokens & evidence_tokens
    return len(matched) / len(claim_tokens)


def verify_grounded_answer(
    *,
    answer: GroundedAnswer,
    evidence: list[EvidenceBlock],
    min_support_ratio: float = 0.35,
) -> VerificationReport:
    """Verify citation indices and claim support against retrieved evidence blocks."""
    if not 0.0 <= min_support_ratio <= 1.0:
        raise ValueError("min_support_ratio must be between 0.0 and 1.0.")

    evidence_by_index = {block.index: block for block in evidence}
    warnings: list[str] = list(answer.warnings)

    if answer.abstained:
        return VerificationReport(
            abstained=True,
            verified_citations=(),
            invalid_citations=(),
            unsupported_claims=(),
            claims=(),
            heuristic_confidence=0.0,
            is_calibrated=False,
            warnings=tuple(warnings),
        )

    all_cited = set(answer.citations_used)
    for claim in answer.claims:
        all_cited.update(claim.citations)

    verified_citations = tuple(sorted(idx for idx in all_cited if idx in evidence_by_index))
    invalid_citations = tuple(sorted(idx for idx in all_cited if idx not in evidence_by_index))
    if invalid_citations:
        warnings.append(f"invalid_citation_indices:{invalid_citations}")

    claims_to_check = answer.claims if answer.claims else (
        type("FallbackClaim", (), {"text": answer.answer, "citations": answer.citations_used})(),
    )

    claim_reports: list[ClaimVerification] = []
    unsupported_claims: list[str] = []

    for item in claims_to_check:
        cites = tuple(sorted(set(item.citations)))
        valid_cites = [idx for idx in cites if idx in evidence_by_index]
        bad_cites = [idx for idx in cites if idx not in evidence_by_index]

        if not cites:
            ratio = 0.0
            supported = False
            reason = "missing_citations"
        elif not valid_cites:
            ratio = 0.0
            supported = False
            reason = f"nonexistent_evidence_blocks:{bad_cites}"
        else:
            cited_passages = [evidence_by_index[idx].text for idx in valid_cites]
            ratio = _lexical_support_ratio(item.text, cited_passages)
            if bad_cites:
                supported = False
                reason = f"partial_invalid_citations:{bad_cites}"
            elif ratio >= min_support_ratio:
                supported = True
                reason = "supported_by_cited_evidence"
            else:
                supported = False
                reason = f"low_lexical_overlap:{ratio:.2f}<{min_support_ratio:.2f}"

        if not supported:
            unsupported_claims.append(item.text)

        claim_reports.append(
            ClaimVerification(
                claim_text=item.text,
                citations=cites,
                has_valid_citations=bool(valid_cites) and not bad_cites,
                supported=supported,
                support_ratio=round(ratio, 4),
                reason=reason,
            )
        )

    total_claims = len(claim_reports)
    supported_count = sum(1 for c in claim_reports if c.supported)
    claim_support_rate = (supported_count / total_claims) if total_claims else 0.0

    total_cites = len(verified_citations) + len(invalid_citations)
    valid_cite_rate = (len(verified_citations) / total_cites) if total_cites else 0.0

    mean_overlap = (
        sum(c.support_ratio for c in claim_reports) / total_claims if total_claims else 0.0
    )

    # Heuristic blend only—explicitly not calibrated as a true probability.
    heuristic_confidence = round(
        max(0.0, min(1.0, 0.5 * claim_support_rate + 0.3 * valid_cite_rate + 0.2 * mean_overlap)),
        4,
    )

    return VerificationReport(
        abstained=False,
        verified_citations=verified_citations,
        invalid_citations=invalid_citations,
        unsupported_claims=tuple(unsupported_claims),
        claims=tuple(claim_reports),
        heuristic_confidence=heuristic_confidence,
        is_calibrated=False,
        warnings=tuple(warnings),
    )


def build_feedback_record(
    *,
    question: str,
    answer: GroundedAnswer,
    report: VerificationReport,
    helpful: bool,
    notes: str = "",
) -> FeedbackRecord:
    """Create a structured feedback record linked to verification results."""
    return FeedbackRecord(
        question=question.strip(),
        answer_text=answer.answer,
        abstained=answer.abstained,
        helpful=helpful,
        verified_citations=report.verified_citations,
        invalid_citations=report.invalid_citations,
        heuristic_confidence=report.heuristic_confidence,
        notes=notes.strip(),
    )