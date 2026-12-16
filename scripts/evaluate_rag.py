"""Run end-to-end grounded RAG evaluation over TechQA benchmark cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from documind.embeddings.sentence_transformers import (  # noqa: E402
    DEFAULT_MODEL_NAME,
    DEFAULT_MODEL_REVISION,
    SentenceTransformerEmbedder,
)
from documind.evaluation import RAGEvalCase, evaluate_rag_batch  # noqa: E402
from documind.generation import EvidenceBlock, LLMClient, OllamaClient  # noqa: E402
from documind.retrieval import LocalIndexManager  # noqa: E402

BENCHMARK = ROOT / "data/processed/techqa_benchmark_cases.jsonl"
SOURCE_MANIFEST = ROOT / "data/manifests/techqa.json"
INDEX_DIR = ROOT / "data/indexes/techqa"
RESULTS_DIR = ROOT / "data/eval/results"


class _DryRunExtractiveClient:
    """Offline fallback client that builds a minimal cited response from block 1."""

    def generate(self, *, system_prompt: str, user_prompt: str, model: str) -> str:
        if "Evidence:\n[NONE]" in user_prompt:
            return json.dumps(
                {
                    "answer": "Insufficient evidence in the indexed documents.",
                    "abstained": True,
                    "abstention_reason": "no_evidence_retrieved",
                    "citations_used": [],
                    "claims": [],
                }
            )
        lines = [line.strip() for line in user_prompt.splitlines() if line.strip()]
        snippet = ""
        for idx, line in enumerate(lines):
            if line.startswith("[1] "):
                snippet = " ".join(lines[idx + 1 : idx + 3])[:240]
                break
        if not snippet:
            return json.dumps(
                {
                    "answer": "Insufficient evidence in retrieved blocks.",
                    "abstained": True,
                    "abstention_reason": "empty_snippet",
                    "citations_used": [],
                    "claims": [],
                }
            )
        return json.dumps(
            {
                "answer": f"{snippet} [1]",
                "abstained": False,
                "abstention_reason": None,
                "citations_used": [1],
                "claims": [{"text": snippet, "citations": [1]}],
            }
        )


def _results_to_evidence(results: list[object], max_blocks: int) -> list[EvidenceBlock]:
    blocks: list[EvidenceBlock] = []
    for rank, item in enumerate(results[:max_blocks], start=1):
        chunk = getattr(item, "chunk", None)
        if chunk is None:
            continue
        metadata = getattr(chunk, "metadata", None) or {}
        heading = metadata.get("heading") if isinstance(metadata, dict) else None
        source_name = metadata.get("source_name") if isinstance(metadata, dict) else None
        page_num = metadata.get("page_number") if isinstance(metadata, dict) else None
        blocks.append(
            EvidenceBlock(
                index=rank,
                chunk_id=str(getattr(chunk, "chunk_id", f"chunk_{rank}")),
                document_id=str(getattr(chunk, "document_id", "")),
                text=str(getattr(chunk, "text", "")),
                heading=str(heading) if heading else None,
                page_number=int(page_num) if isinstance(page_num, int) else None,
                source_name=str(source_name) if source_name else None,
            )
        )
    return blocks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("evaluation", "development"), default="evaluation")
    parser.add_argument("--limit", type=int, default=20, help="maximum benchmark cases to evaluate (0 for all)")
    parser.add_argument("--top-k", type=int, default=5, help="evidence blocks passed to generator")
    parser.add_argument("--dense-k", type=int, default=10, help="dense candidates before RRF")
    parser.add_argument("--sparse-k", type=int, default=10, help="sparse candidates before RRF")
    parser.add_argument("--rrf-constant", type=int, default=60, help="RRF constant k")
    parser.add_argument("--model", type=str, default="llama3.2:3b", help="Ollama model name")
    parser.add_argument("--ollama-url", type=str, default="http://localhost:11434", help="Ollama base URL")
    parser.add_argument("--timeout", type=float, default=60.0, help="Ollama request timeout in seconds")
    parser.add_argument("--dry-run", action="store_true", help="use offline stub client instead of Ollama")
    parser.add_argument(
        "--include-reference-f1",
        action="store_true",
        help="compute lexical token F1 against reference answers when present in benchmark rows",
    )
    args = parser.parse_args()

    for required in (BENCHMARK, SOURCE_MANIFEST, INDEX_DIR / "index_config.json"):
        if not required.is_file():
            raise SystemExit(f"Missing {required}; run the documented TechQA preparation first")

    source_manifest = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    index_config = json.loads((INDEX_DIR / "index_config.json").read_text(encoding="utf-8"))
    if index_config["embedding_model"] != DEFAULT_MODEL_NAME or index_config["embedding_revision"] != DEFAULT_MODEL_REVISION:
        raise SystemExit("Index model configuration does not match this evaluation runner")
    if index_config["dataset_revision"] != source_manifest["revision"]:
        raise SystemExit("Index and dataset manifest revisions do not match")

    rows = [json.loads(line) for line in BENCHMARK.read_text(encoding="utf-8").splitlines() if line.strip()]
    split_rows = [row for row in rows if row.get("local_split") == args.split]
    if args.limit > 0:
        split_rows = split_rows[: args.limit]
    if not split_rows:
        raise SystemExit(f"No benchmark rows found for split={args.split}")

    manager = LocalIndexManager(
        INDEX_DIR,
        SentenceTransformerEmbedder(device="cpu"),
        collection_name="techqa_chunks",
        rrf_constant=args.rrf_constant,
    )
    if manager.vector_store.count != manager.keyword_index.count or not manager.vector_store.count:
        raise SystemExit("Dense and sparse indexes are missing or inconsistent; run scripts/index_techqa.py")

    rag_cases: list[RAGEvalCase] = []
    for idx, row in enumerate(split_rows, start=1):
        hits = manager.search(
            row["question"],
            mode="hybrid",
            top_k=args.top_k,
            dense_k=args.dense_k,
            sparse_k=args.sparse_k,
        )
        evidence = _results_to_evidence(hits, max_blocks=args.top_k)
        ref_answer: str | None = None
        if args.include_reference_f1 and isinstance(row.get("reference_answer"), str):
            ref_answer = row["reference_answer"]
        rag_cases.append(
            RAGEvalCase(
                question_id=str(row["question_id"]),
                question=str(row["question"]),
                is_answerable=bool(row.get("is_answerable", True)),
                evidence=evidence,
                expected_document_ids=tuple(row.get("expected_document_ids") or ()),
                reference_answer=ref_answer,
            )
        )
        if idx % 10 == 0 or idx == len(split_rows):
            print(f"Retrieved evidence for {idx}/{len(split_rows)} {args.split} cases", flush=True)

    client: LLMClient = _DryRunExtractiveClient() if args.dry_run else OllamaClient(
        base_url=args.ollama_url,
        timeout_seconds=args.timeout,
    )
    started = perf_counter()
    summary = evaluate_rag_batch(rag_cases, client=client, model=args.model)
    elapsed_s = round(perf_counter() - started, 3)

    payload = summary.to_dict()
    payload["run_metadata"] = {
        "split": args.split,
        "cases_evaluated": len(rag_cases),
        "top_k_evidence": args.top_k,
        "dense_k": args.dense_k,
        "sparse_k": args.sparse_k,
        "rrf_constant": args.rrf_constant,
        "model": "dry-run-extractive" if args.dry_run else args.model,
        "dry_run": args.dry_run,
        "generation_and_verification_seconds": elapsed_s,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_tag = "dry_run" if args.dry_run else "ollama"
    out_json = RESULTS_DIR / f"techqa_rag_{run_tag}_summary.json"
    out_cases = RESULTS_DIR / f"techqa_rag_{run_tag}_cases.jsonl"
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with out_cases.open("w", encoding="utf-8", newline="\n") as handle:
        for case_item in summary.cases:
            handle.write(json.dumps(case_item.to_dict() if hasattr(case_item, "to_dict") else case_item.__dict__, sort_keys=True) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())