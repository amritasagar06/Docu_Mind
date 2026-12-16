from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from documind.evaluation import (  # noqa: E402
    RAGEvalCase,
    compute_token_f1,
    evaluate_case,
    evaluate_rag_batch,
)
from documind.generation import EvidenceBlock  # noqa: E402


class _StubLLMClient:
    def __init__(self, responses_by_prompt_sub: dict[str, str], default_response: str) -> None:
        self._responses = responses_by_prompt_sub
        self._default = default_response
        self.calls: list[str] = []

    def generate(self, *, system_prompt: str, user_prompt: str, model: str) -> str:
        self.calls.append(user_prompt)
        for needle, payload in self._responses.items():
            if needle in user_prompt:
                return payload
        return self._default


def _sample_evidence() -> list[EvidenceBlock]:
    return [
        EvidenceBlock(
            index=1,
            chunk_id="chunk_1",
            document_id="doc_1",
            text="Restart the WebSphere Application Server profile after updating the JVM heap size.",
            heading="JVM Tuning",
            source_name="was_admin.md",
        ),
        EvidenceBlock(
            index=2,
            chunk_id="chunk_2",
            document_id="doc_2",
            text="Check SystemOut.log for OutOfMemoryError or StackOverflowError details.",
            heading="Diagnostics",
            source_name="logs.md",
        ),
    ]


def test_evaluate_case_supported_answer_and_f1() -> None:
    client = _StubLLMClient(
        responses_by_prompt_sub={},
        default_response=json.dumps(
            {
                "answer": "Restart the WebSphere Application Server profile after updating JVM heap size [1].",
                "abstained": False,
                "abstention_reason": None,
                "citations_used": [1],
                "claims": [
                    {
                        "text": "Restart WebSphere Application Server profile after updating JVM heap size.",
                        "citations": [1],
                    }
                ],
            }
        ),
    )
    case = RAGEvalCase(
        question_id="Q1",
        question="How do I apply JVM heap changes in WebSphere?",
        is_answerable=True,
        evidence=_sample_evidence(),
        expected_document_ids=("doc_1",),
        reference_answer="Restart the WebSphere Application Server profile after updating JVM heap size.",
    )

    result, grounded, report = evaluate_case(case=case, client=client, model="stub-model")

    assert not grounded.abstained
    assert not result.abstained
    assert result.retrieved_expected_doc is True
    assert result.verified_citations == (1,)
    assert result.invalid_citations == ()
    assert result.supported_claim_count == 1
    assert result.unsupported_claim_count == 0
    assert report.heuristic_confidence > 0.7
    assert result.reference_token_f1 is not None and result.reference_token_f1 > 0.8


def test_evaluate_case_flags_invalid_citations_and_unsupported_claims() -> None:
    client = _StubLLMClient(
        responses_by_prompt_sub={},
        default_response=json.dumps(
            {
                "answer": "Enable quantum failover mode on port 9999 [1][9].",
                "abstained": False,
                "abstention_reason": None,
                "citations_used": [1, 9],
                "claims": [
                    {
                        "text": "Enable quantum failover mode on port 9999.",
                        "citations": [9],
                    }
                ],
            }
        ),
    )
    case = RAGEvalCase(
        question_id="Q2",
        question="How do I enable quantum failover mode?",
        is_answerable=True,
        evidence=_sample_evidence(),
        expected_document_ids=("doc_1",),
    )

    result, grounded, _ = evaluate_case(case=case, client=client, model="stub-model")

    assert grounded.citations_used == (1,)
    assert "dropped_citation_9" in result.warnings
    assert result.verified_citations == (1,)
    assert result.invalid_citations == ()
    assert result.unsupported_claim_count == 1
    assert result.supported_claim_count == 0


def test_evaluate_rag_batch_abstention_and_coverage() -> None:
    client = _StubLLMClient(
        responses_by_prompt_sub={
            "unanswerable question": json.dumps(
                {
                    "answer": "Insufficient evidence in the provided blocks.",
                    "abstained": True,
                    "abstention_reason": "no_relevant_evidence",
                    "citations_used": [],
                    "claims": [],
                }
            )
        },
        default_response=json.dumps(
            {
                "answer": "Check SystemOut.log for StackOverflowError details [2].",
                "abstained": False,
                "abstention_reason": None,
                "citations_used": [2],
                "claims": [
                    {
                        "text": "Check SystemOut.log for StackOverflowError details.",
                        "citations": [2],
                    }
                ],
            }
        ),
    )
    cases = [
        RAGEvalCase(
            question_id="Q_ANS",
            question="Where do I check StackOverflowError details?",
            is_answerable=True,
            evidence=_sample_evidence(),
            expected_document_ids=("doc_2",),
            reference_answer="Check SystemOut.log for StackOverflowError details.",
        ),
        RAGEvalCase(
            question_id="Q_UNANS",
            question="What is an unanswerable question about an unlisted product?",
            is_answerable=False,
            evidence=[],
            expected_document_ids=(),
            reference_answer=None,
        ),
    ]

    summary = evaluate_rag_batch(cases, client=client, model="stub-model")

    assert summary.total_cases == 2
    assert summary.answerable_cases == 1
    assert summary.unanswerable_cases == 1
    assert summary.abstained_cases == 1
    assert summary.answered_cases == 1
    assert summary.abstention_accuracy == 1.0
    assert summary.answer_coverage == 1.0
    assert summary.false_abstention_rate == 0.0
    assert summary.false_answer_rate == 0.0
    assert summary.evidence_expected_doc_hit_rate == 1.0
    assert summary.answered_with_valid_citations_rate == 1.0
    assert summary.claim_support_rate == 1.0
    assert summary.selective_accuracy == 1.0


def test_compute_token_f1_edge_cases() -> None:
    assert compute_token_f1("", "") == 1.0
    assert compute_token_f1("restart server", "") == 0.0
    assert compute_token_f1("", "restart server") == 0.0
    assert compute_token_f1("restart server", "restart server") == 1.0