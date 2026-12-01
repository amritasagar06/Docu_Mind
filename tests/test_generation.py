from __future__ import annotations

import json
import pytest

from documind.generation import (
    EvidenceBlock,
    build_evidence_prompt,
    generate_grounded_answer,
)


class StubLLMClient:
    """Stub LLM client capturing prompts and returning fixed responses."""

    def __init__(self, response_text: str) -> None:
        self.response_text = response_text
        self.calls: list[dict[str, str]] = []

    def generate(self, *, system_prompt: str, user_prompt: str, model: str) -> str:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "model": model,
            }
        )
        return self.response_text


def _sample_evidence() -> list[EvidenceBlock]:
    return [
        EvidenceBlock(
            index=1,
            chunk_id="c-101",
            document_id="d-pool",
            text="Configure MAX_POOL_SIZE=50 in database.properties.",
            heading="Pool Settings",
            page_number=2,
            source_name="db-guide.md",
        ),
        EvidenceBlock(
            index=2,
            chunk_id="c-102",
            document_id="d-http",
            text="HTTP 422 indicates unprocessable entity payload validation failure.",
            heading="Error Codes",
            source_name="api-errors.txt",
        ),
    ]


def test_abstains_when_evidence_is_empty() -> None:
    stub = StubLLMClient(response_text="{}")
    result = generate_grounded_answer(
        question="What is MAX_POOL_SIZE?",
        evidence=[],
        client=stub,
    )

    assert result.abstained is True
    assert result.abstention_reason == "insufficient_or_missing_evidence"
    assert result.citations_used == ()
    assert stub.calls == []


def test_prompt_only_contains_question_and_evidence_blocks() -> None:
    evidence = _sample_evidence()
    prompt = build_evidence_prompt("Explain HTTP 422.", evidence)

    assert "Explain HTTP 422." in prompt
    assert "[1]" in prompt
    assert "[2]" in prompt
    assert "MAX_POOL_SIZE=50" in prompt
    assert "HTTP 422" in prompt


def test_filters_out_of_range_citations_and_preserves_valid_ones() -> None:
    payload = json.dumps(
        {
            "answer": "Set MAX_POOL_SIZE=50 in database.properties [1].",
            "abstained": False,
            "abstention_reason": None,
            "citations_used": [1, 8],
            "claims": [
                {
                    "text": "Set MAX_POOL_SIZE=50 in database.properties.",
                    "citations": [1, 8],
                }
            ],
        }
    )
    stub = StubLLMClient(response_text=payload)
    result = generate_grounded_answer(
        question="Where is MAX_POOL_SIZE set?",
        evidence=_sample_evidence(),
        client=stub,
    )

    assert result.abstained is False
    assert result.citations_used == (1,)
    assert result.claims[0].citations == (1,)
    assert any("8" in w for w in result.warnings)


def test_handles_malformed_output_without_crashing() -> None:
    stub = StubLLMClient(response_text="unstructured response with [7]")
    result = generate_grounded_answer(
        question="What does HTTP 422 mean?",
        evidence=_sample_evidence(),
        client=stub,
    )

    assert result.abstained is False
    assert result.citations_used == ()
    assert "malformed_json_fallback" in result.warnings
    assert "dropped_invalid_citations:(7,)" in result.warnings


def test_rejects_blank_question() -> None:
    stub = StubLLMClient(response_text="{}")
    with pytest.raises(ValueError):
        generate_grounded_answer(question="  ", evidence=_sample_evidence(), client=stub)