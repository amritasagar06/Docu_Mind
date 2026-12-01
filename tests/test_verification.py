from __future__ import annotations

from documind.generation import EvidenceBlock, GroundedAnswer, GroundedClaim
from documind.verification import (
    build_feedback_record,
    verify_grounded_answer,
)


def _evidence() -> list[EvidenceBlock]:
    return [
        EvidenceBlock(
            index=1,
            chunk_id="c-1",
            document_id="d-1",
            text="Set MAX_POOL_SIZE=50 in config/db.env to prevent connection exhaustion.",
            source_name="db.md",
        ),
        EvidenceBlock(
            index=2,
            chunk_id="c-2",
            document_id="d-2",
            text="MQRC_CLUSTER_RESOLUTION_ERROR happens when queue resolution fails.",
            source_name="mq.md",
        ),
    ]


def test_supported_claim_passes_and_marks_uncalibrated_heuristic() -> None:
    answer = GroundedAnswer(
        answer="Set MAX_POOL_SIZE=50 in config/db.env [1].",
        abstained=False,
        citations_used=(1,),
        claims=(
            GroundedClaim(
                text="Set MAX_POOL_SIZE=50 in config/db.env.",
                citations=(1,),
            ),
        ),
    )
    report = verify_grounded_answer(answer=answer, evidence=_evidence())

    assert report.verified_citations == (1,)
    assert report.invalid_citations == ()
    assert report.unsupported_claims == ()
    assert report.claims[0].supported is True
    assert report.is_calibrated is False
    assert 0.0 < report.heuristic_confidence <= 1.0


def test_rejects_nonexistent_citation_and_flags_unsupported_claim() -> None:
    answer = GroundedAnswer(
        answer="Use setting FOO_BAR=999 [9] and restart the cluster [2].",
        abstained=False,
        citations_used=(2, 9),
        claims=(
            GroundedClaim(text="Use setting FOO_BAR=999.", citations=(9,)),
            GroundedClaim(text="Restart the cluster.", citations=(2,)),
        ),
    )
    report = verify_grounded_answer(answer=answer, evidence=_evidence())

    assert report.verified_citations == (2,)
    assert report.invalid_citations == (9,)
    assert "Use setting FOO_BAR=999." in report.unsupported_claims
    assert "Restart the cluster." in report.unsupported_claims
    assert report.claims[0].has_valid_citations is False


def test_mixed_claims_separate_supported_and_unsupported() -> None:
    answer = GroundedAnswer(
        answer="Set MAX_POOL_SIZE=50 [1]. Also enable quantum caching [1].",
        abstained=False,
        citations_used=(1,),
        claims=(
            GroundedClaim(
                text="Set MAX_POOL_SIZE=50 in config/db.env.",
                citations=(1,),
            ),
            GroundedClaim(
                text="Enable quantum caching across all nodes.",
                citations=(1,),
            ),
        ),
    )
    report = verify_grounded_answer(answer=answer, evidence=_evidence())

    assert report.claims[0].supported is True
    assert report.claims[1].supported is False
    assert report.unsupported_claims == ("Enable quantum caching across all nodes.",)


def test_feedback_record_captures_verification_fields() -> None:
    answer = GroundedAnswer(
        answer="Set MAX_POOL_SIZE=50 [1].",
        abstained=False,
        citations_used=(1,),
        claims=(GroundedClaim(text="Set MAX_POOL_SIZE=50.", citations=(1,)),),
    )
    report = verify_grounded_answer(answer=answer, evidence=_evidence())
    fb = build_feedback_record(
        question="How do I set MAX_POOL_SIZE?",
        answer=answer,
        report=report,
        helpful=True,
        notes="Matches runbook",
    )

    assert fb.helpful is True
    assert fb.verified_citations == (1,)
    assert fb.heuristic_confidence == report.heuristic_confidence