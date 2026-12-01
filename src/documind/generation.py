from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Protocol
from urllib import error, request

PROMPT_VERSION = "day8-grounded-v1"
_CITATION_PATTERN = re.compile(r"\[(\d+)\]")

SYSTEM_PROMPT = """You are DocuMind AI, a technical documentation assistant.
Answer ONLY using the numbered evidence blocks provided.
Rules:
1. Cite supporting evidence blocks inline using [1], [2], etc.
2. Never rely on outside knowledge, assumptions, or unstated facts.
3. If the evidence is missing, incomplete, or does not support a reliable answer, set abstained=true and explain why.
4. Return valid JSON matching:
{
  "answer": "string",
  "abstained": false,
  "abstention_reason": null,
  "citations_used": [1],
  "claims": [{"text": "string", "citations": [1]}]
}
"""


@dataclass(frozen=True)
class EvidenceBlock:
    """Single retrieved passage exposed to the answer model."""

    index: int
    chunk_id: str
    document_id: str
    text: str
    heading: str | None = None
    page_number: int | None = None
    source_name: str | None = None


@dataclass(frozen=True)
class GroundedClaim:
    """Claim produced by the model with 1-based evidence block references."""

    text: str
    citations: tuple[int, ...] = ()


@dataclass(frozen=True)
class GroundedAnswer:
    """Structured answer or abstention returned by Day 8 generation."""

    answer: str
    abstained: bool
    abstention_reason: str | None = None
    citations_used: tuple[int, ...] = ()
    claims: tuple[GroundedClaim, ...] = ()
    prompt_version: str = PROMPT_VERSION
    model: str = ""
    raw_response: str = ""
    warnings: tuple[str, ...] = field(default_factory=tuple)


class LLMClient(Protocol):
    """Protocol for Ollama or stubbed test clients."""

    def generate(self, *, system_prompt: str, user_prompt: str, model: str) -> str:
        ...


class OllamaClient:
    """HTTP client for a local Ollama instance."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout_seconds: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def generate(self, *, system_prompt: str, user_prompt: str, model: str) -> str:
        payload = json.dumps(
            {
                "model": model,
                "system": system_prompt,
                "prompt": user_prompt,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.0},
            }
        ).encode("utf-8")

        req = request.Request(
            url=f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except error.URLError as exc:
            raise RuntimeError(f"Ollama request failed: {exc}") from exc

        content = body.get("response")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Ollama returned an empty response payload.")
        return content


def build_evidence_prompt(question: str, evidence: list[EvidenceBlock]) -> str:
    """Build a prompt containing only the question and numbered evidence blocks."""
    cleaned_q = question.strip()
    if not evidence:
        return (
            f"Question:\n{cleaned_q}\n\n"
            "Evidence:\n[NONE]\n\n"
            "No evidence blocks are available. Abstain."
        )

    blocks: list[str] = []
    for item in evidence:
        meta = [f"chunk_id={item.chunk_id}", f"doc_id={item.document_id}"]
        if item.source_name:
            meta.append(f"source={item.source_name}")
        if item.heading:
            meta.append(f"heading={item.heading}")
        if item.page_number is not None:
            meta.append(f"page={item.page_number}")
        blocks.append(f"[{item.index}] ({', '.join(meta)})\n{item.text.strip()}")

    return f"Question:\n{cleaned_q}\n\nEvidence:\n" + "\n\n".join(blocks)


def _parse_json_object(raw: str) -> dict[str, object] | None:
    """Extract a JSON object if present; return None on malformed output."""
    text = raw.strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()

    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


def generate_grounded_answer(
    *,
    question: str,
    evidence: list[EvidenceBlock],
    client: LLMClient,
    model: str = "llama3.2:3b",
    min_evidence_chars: int = 20,
) -> GroundedAnswer:
    """Generate a grounded answer from evidence blocks or abstain explicitly."""
    cleaned_q = question.strip()
    if not cleaned_q:
        raise ValueError("Question must not be empty.")

    total_chars = sum(len(block.text.strip()) for block in evidence)
    if not evidence or total_chars < min_evidence_chars:
        return GroundedAnswer(
            answer="Insufficient evidence in the indexed documents to answer this question.",
            abstained=True,
            abstention_reason="insufficient_or_missing_evidence",
            citations_used=(),
            claims=(),
            prompt_version=PROMPT_VERSION,
            model=model,
            raw_response="",
            warnings=(),
        )

    prompt = build_evidence_prompt(cleaned_q, evidence)
    raw = client.generate(system_prompt=SYSTEM_PROMPT, user_prompt=prompt, model=model)
    allowed_indices = {block.index for block in evidence}

    parsed = _parse_json_object(raw)
    if parsed is None:
        cleaned_raw = raw.strip()
        if not cleaned_raw:
            return GroundedAnswer(
                answer="Unable to produce a grounded answer from malformed model output.",
                abstained=True,
                abstention_reason="malformed_model_output",
                model=model,
                raw_response=raw,
                warnings=("empty_or_malformed_output",),
            )
        valid_cites = tuple(
            sorted(
                {
                    int(match)
                    for match in _CITATION_PATTERN.findall(cleaned_raw)
                    if int(match) in allowed_indices
                }
            )
        )
        invalid_cites = tuple(
            sorted(
                {
                    int(match)
                    for match in _CITATION_PATTERN.findall(cleaned_raw)
                    if int(match) not in allowed_indices
                }
            )
        )
        warnings = ["malformed_json_fallback"]
        if invalid_cites:
            warnings.append(f"dropped_invalid_citations:{invalid_cites}")
        return GroundedAnswer(
            answer=cleaned_raw,
            abstained=False,
            abstention_reason=None,
            citations_used=valid_cites,
            claims=(GroundedClaim(text=cleaned_raw, citations=valid_cites),),
            prompt_version=PROMPT_VERSION,
            model=model,
            raw_response=raw,
            warnings=tuple(warnings),
        )

    warnings_list: list[str] = []
    abstained = bool(parsed.get("abstained", False))
    reason_raw = parsed.get("abstention_reason")
    abstention_reason = str(reason_raw).strip() if reason_raw else None

    if abstained:
        answer_text = str(
            parsed.get("answer")
            or "Insufficient evidence in the indexed documents to answer this question."
        ).strip()
        return GroundedAnswer(
            answer=answer_text,
            abstained=True,
            abstention_reason=abstention_reason or "model_abstained",
            citations_used=(),
            claims=(),
            prompt_version=PROMPT_VERSION,
            model=model,
            raw_response=raw,
            warnings=tuple(warnings_list),
        )

    cited_set: set[int] = set()
    raw_citations = parsed.get("citations_used", [])
    if isinstance(raw_citations, list):
        for idx in raw_citations:
            if isinstance(idx, int) and idx in allowed_indices:
                cited_set.add(idx)
            elif isinstance(idx, int):
                warnings_list.append(f"dropped_citation_{idx}")

    claims_list: list[GroundedClaim] = []
    raw_claims = parsed.get("claims", [])
    if isinstance(raw_claims, list):
        for item in raw_claims:
            if not isinstance(item, dict):
                continue
            claim_text = str(item.get("text", "")).strip()
            if not claim_text:
                continue
            claim_cites_raw = item.get("citations", [])
            claim_cites: list[int] = []
            if isinstance(claim_cites_raw, list):
                for idx in claim_cites_raw:
                    if isinstance(idx, int) and idx in allowed_indices:
                        claim_cites.append(idx)
                        cited_set.add(idx)
                    elif isinstance(idx, int):
                        warnings_list.append(f"dropped_claim_citation_{idx}")
            claims_list.append(
                GroundedClaim(text=claim_text, citations=tuple(sorted(set(claim_cites))))
            )

    answer_text = str(parsed.get("answer", "")).strip()
    inline_cites = {
        int(match)
        for match in _CITATION_PATTERN.findall(answer_text)
        if int(match) in allowed_indices
    }
    cited_set.update(inline_cites)

    if not answer_text or not cited_set:
        return GroundedAnswer(
            answer="Unable to ground an answer with valid citations from the provided evidence.",
            abstained=True,
            abstention_reason="missing_valid_citations",
            citations_used=(),
            claims=(),
            prompt_version=PROMPT_VERSION,
            model=model,
            raw_response=raw,
            warnings=tuple(warnings_list + ["abstained_missing_valid_citations"]),
        )

    if not claims_list:
        claims_list.append(
            GroundedClaim(text=answer_text, citations=tuple(sorted(cited_set)))
        )

    return GroundedAnswer(
        answer=answer_text,
        abstained=False,
        abstention_reason=None,
        citations_used=tuple(sorted(cited_set)),
        claims=tuple(claims_list),
        prompt_version=PROMPT_VERSION,
        model=model,
        raw_response=raw,
        warnings=tuple(warnings_list),
    )