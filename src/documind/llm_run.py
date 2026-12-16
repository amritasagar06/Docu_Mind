"""Fail-loud client selection, run manifest and the per-case record for real-model runs."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter
from urllib import error, request

from documind.generation import (PROMPT_VERSION, SYSTEM_PROMPT, EvidenceBlock, LLMClient,
                                 OllamaClient, generate_grounded_answer)
from documind.verification import verify_grounded_answer


class StubClient:
    def generate(self, *, system_prompt: str, user_prompt: str, model: str) -> str:
        return json.dumps({"answer": "stub", "abstained": True, "abstention_reason": "stub"})


def ollama_model_digest(base_url: str, model: str) -> str:
    """Return the digest of an installed model, or exit non-zero."""
    try:
        with request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=10) as response:
            models = json.load(response)["models"]
    except (error.URLError, OSError, KeyError, ValueError) as exc:
        raise SystemExit(f"Ollama is unreachable at {base_url}: {exc}")
    for item in models:
        if item.get("name") == model:
            return item["digest"]
    raise SystemExit(f"Model {model} is not installed. Run: ollama pull {model}")


def make_client(llm: str, *, allow_stub: bool, base_url: str, model: str,
                timeout: float) -> tuple[LLMClient, str | None]:
    if llm == "stub":
        if not allow_stub:
            raise SystemExit("The stub needs --allow-stub; it never produces real results.")
        return StubClient(), None
    if llm != "ollama":
        raise SystemExit(f"Unknown --llm value: {llm}")
    digest = ollama_model_digest(base_url, model)
    return OllamaClient(base_url=base_url, timeout_seconds=timeout), digest


def run_case(question_id: str, question: str, evidence: list[EvidenceBlock], *,
             client: LLMClient, model: str, llm: str) -> dict[str, object]:
    """Only the question and evidence go in, so labels cannot reach the prompt."""
    record: dict[str, object] = {
        "question_id": question_id, "llm": llm,
        "evidence": [{"index": b.index, "document_id": b.document_id, "chunk_id": b.chunk_id}
                     for b in evidence],
    }
    started = perf_counter()
    try:
        answer = generate_grounded_answer(question=question, evidence=evidence,
                                          client=client, model=model)
        report = verify_grounded_answer(answer=answer, evidence=evidence)
        record.update(answer=answer.answer, abstained=answer.abstained,
                      abstention_reason=answer.abstention_reason,
                      citations=list(answer.citations_used), raw_response=answer.raw_response,
                      warnings=list(report.warnings),
                      unsupported_claims=len(report.unsupported_claims), error=None)
    except (RuntimeError, ValueError, OSError) as exc:  # recorded and counted, never hidden
        record.update(error=f"{type(exc).__name__}: {exc}")
    record["seconds"] = round(perf_counter() - started, 2)
    return record


def run_row(row: dict, hits: list, *, client: LLMClient, model: str, llm: str) -> dict[str, object]:
    """The label boundary: from a benchmark row, only the ID and question are read."""
    evidence = [EvidenceBlock(index=n, chunk_id=h.chunk.chunk_id,
                              document_id=h.chunk.document_id, text=h.chunk.text)
                for n, h in enumerate(hits, start=1)]
    return run_case(row["question_id"], row["question"], evidence,
                    client=client, model=model, llm=llm)


def build_manifest(*, root: Path, llm: str, model: str, digest: str | None,
                   settings: dict, dataset_revision: str) -> dict[str, object]:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, capture_output=True,
                              text=True, check=False).stdout.strip()

    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "llm": llm, "model": model, "model_digest": digest,
        "prompt_version": PROMPT_VERSION,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "temperature": 0.0,
        "settings": settings,
        "settings_sha256": hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest(),
        "dataset_revision": dataset_revision,
        "platform": platform.platform(), "processor": platform.processor(),
        "python": platform.python_version(),
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
