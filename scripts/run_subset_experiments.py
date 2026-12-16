from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import statistics
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from documind.chunking import ChunkingConfig, FixedSizeChunker, RecursiveChunker  # noqa: E402
from documind.embeddings.sentence_transformers import (  # noqa: E402
    DEFAULT_MODEL_NAME,
    DEFAULT_MODEL_REVISION,
    SentenceTransformerEmbedder,
)
from documind.ingestion.models import Document  # noqa: E402
from documind.retrieval import BM25SearchIndex, ChunkManifestStore, HybridRetriever  # noqa: E402
from documind.vectorstore import ChromaVectorStore  # noqa: E402

BENCHMARK_PATH = ROOT / "data/processed/techqa_benchmark_cases.jsonl"
DOCS_PATH = ROOT / "data/processed/techqa_documents.jsonl"
RESULTS_DIR = ROOT / "data/eval/results"
INDEXES_ROOT = ROOT / "data/indexes"


def _record_to_doc(record: dict) -> Document:
    return Document(
        text=record["text"],
        source_name=record["source_name"],
        source_uri=record["source_uri"],
        headings=record.get("headings", []),
        page_number=record.get("page_number"),
        content_type=record.get("content_type"),
        metadata={
            "dataset_id": record["dataset_id"],
            "dataset_revision": record["dataset_revision"],
            "content_sha256": record["content_sha256"],
            "license": record["license"],
            "source_filenames": ",".join(record.get("source_filenames", [])),
        },
    )


def _select_subset_records(target_doc_ids: set[str], background_docs: int, seed: int) -> tuple[list[dict], int, int]:
    required_records: dict[str, dict] = {}
    other_records: list[dict] = []

    with DOCS_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            doc_id = str(record["document_id"])
            if doc_id in target_doc_ids:
                required_records[doc_id] = record
            else:
                other_records.append(record)

    rng = random.Random(seed)
    bg_count = min(max(0, background_docs), len(other_records))
    sampled_bg = rng.sample(other_records, bg_count) if bg_count > 0 else []

    combined = list(required_records.values()) + sampled_bg
    rng.shuffle(combined)
    return combined, len(required_records), len(sampled_bg)


def _build_subset_chunks(
    records: list[dict],
    strategy: str,
    max_chars: int,
    overlap_chars: int,
) -> list:
    cfg = ChunkingConfig(max_chars=max_chars, overlap_chars=overlap_chars)
    if strategy == "fixed":
        chunker = FixedSizeChunker(cfg)
    elif strategy == "recursive":
        chunker = RecursiveChunker(cfg)
    else:
        raise ValueError(f"Unsupported strategy: {strategy}")

    chunks = []
    for record in records:
        doc = _record_to_doc(record)
        doc_chunks = chunker.chunk(doc)
        for chunk in doc_chunks:
            chunk.document_id = record["document_id"]
        chunks.extend(doc_chunks)
    return chunks


def _build_subset_retriever(
    exp_name: str,
    records: list[dict],
    strategy: str,
    max_chars: int,
    overlap_chars: int,
    model_name: str,
    model_revision: str | None,
    rrf_constant: int,
    embed_batch_size: int = 128,
    upsert_batch_size: int = 2048,
) -> tuple[HybridRetriever, int, float]:
    exp_dir = INDEXES_ROOT / f"subset_{exp_name}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    manifest_store = ChunkManifestStore(exp_dir / "chunk_manifest.jsonl")

    embedder = SentenceTransformerEmbedder(
        model_name=model_name,
        device="cpu",
        batch_size=embed_batch_size,
        revision=model_revision,
    )
    collection_name = f"sub_{exp_name}"[:60]

    temp_store = ChromaVectorStore(exp_dir / "chroma", embedder, collection_name=collection_name)
    if collection_name in temp_store._collection_names():
        temp_store._client.delete_collection(name=collection_name)
    vector_store = ChromaVectorStore(exp_dir / "chroma", embedder, collection_name=collection_name)

    t_build = perf_counter()
    chunks = _build_subset_chunks(records, strategy, max_chars, overlap_chars)
    if not chunks:
        raise RuntimeError(f"No chunks produced for subset experiment {exp_name}")

    for start in range(0, len(chunks), upsert_batch_size):
        vector_store.add(chunks[start : start + upsert_batch_size])

    manifest_store.replace(chunks)
    bm25 = BM25SearchIndex(manifest_store)
    build_sec = perf_counter() - t_build
    retriever = HybridRetriever(vector_store, bm25, rrf_constant=rrf_constant)
    return retriever, len(chunks), build_sec


def main() -> int:
    parser = argparse.ArgumentParser(description="Fast fixed-scope screening on the 111 TechQA eval questions.")
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--strategy", type=str, default="fixed", choices=["fixed", "recursive"])
    parser.add_argument("--max-chars", type=int, default=1000)
    parser.add_argument("--overlap-chars", type=int, default=150)
    parser.add_argument("--background-docs", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--model-revision", type=str, default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--dense-k", type=int, default=20)
    parser.add_argument("--sparse-k", type=int, default=20)
    parser.add_argument("--rrf-constant", type=int, default=60)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()

    model_rev = None if args.model_revision in ("", "NONE", "None", "null") else args.model_revision

    rows = [
        json.loads(line)
        for line in BENCHMARK_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    development = [r for r in rows if r.get("local_split") == "development"]
    eligible = [
        r
        for r in rows
        if r.get("local_split") == "evaluation"
        and r.get("is_answerable") is True
        and r.get("expected_document_ids")
    ]

    target_doc_ids: set[str] = set()
    for r in eligible:
        target_doc_ids.update(str(x) for x in r["expected_document_ids"])

    subset_records, req_found, bg_sampled = _select_subset_records(
        target_doc_ids=target_doc_ids,
        background_docs=args.background_docs,
        seed=args.seed,
    )

    retriever, chunk_count, build_sec = _build_subset_retriever(
        exp_name=args.exp_name,
        records=subset_records,
        strategy=args.strategy,
        max_chars=args.max_chars,
        overlap_chars=args.overlap_chars,
        model_name=args.model_name,
        model_revision=model_rev,
        rrf_constant=args.rrf_constant,
    )

    for row in development[: args.warmup]:
        retriever.retrieve(
            row["question"],
            mode="hybrid",
            top_k=args.top_k,
            dense_k=args.dense_k,
            sparse_k=args.sparse_k,
        )

    recalls_10: list[float] = []
    recalls_5: list[float] = []
    mrrs_10: list[float] = []
    latencies_ms: list[float] = []
    missed_qids: list[str] = []

    for row in eligible:
        expected = set(str(x) for x in row["expected_document_ids"])
        t0 = perf_counter()
        results = retriever.retrieve(
            row["question"],
            mode="hybrid",
            top_k=args.top_k,
            dense_k=args.dense_k,
            sparse_k=args.sparse_k,
        )
        latencies_ms.append((perf_counter() - t0) * 1000.0)
        ranked_doc_ids = [res.chunk.document_id for res in results]
        r10 = len(set(ranked_doc_ids[:10]) & expected) / len(expected)
        r5 = len(set(ranked_doc_ids[:5]) & expected) / len(expected)
        relevant_ranks = [rank for rank, doc_id in enumerate(ranked_doc_ids, start=1) if doc_id in expected]
        mrr10 = 1.0 / relevant_ranks[0] if relevant_ranks else 0.0
        recalls_10.append(r10)
        recalls_5.append(r5)
        mrrs_10.append(mrr10)
        if r10 < 1.0:
            missed_qids.append(str(row["question_id"]))

    mean_r10 = statistics.fmean(recalls_10)
    mean_r5 = statistics.fmean(recalls_5)
    mean_mrr10 = statistics.fmean(mrrs_10)
    hits_10 = sum(1 for v in recalls_10 if v >= 1.0)

    report = {
        "scope": "subset_screening_not_full_corpus",
        "exp_name": args.exp_name,
        "seed": args.seed,
        "n_eligible_eval_cases": len(eligible),
        "target_docs_requested": len(target_doc_ids),
        "target_docs_found_in_corpus": req_found,
        "background_docs_sampled": bg_sampled,
        "total_subset_docs": len(subset_records),
        "indexed_chunks": chunk_count,
        "index_build_seconds": round(build_sec, 2),
        "config": {
            "strategy": args.strategy,
            "max_chars": args.max_chars,
            "overlap_chars": args.overlap_chars,
            "embedding_model": args.model_name,
            "embedding_revision": model_rev,
            "dense_k": args.dense_k,
            "sparse_k": args.sparse_k,
            "rrf_constant": args.rrf_constant,
            "top_k": args.top_k,
        },
        "hybrid_recall_at_10": mean_r10,
        "hybrid_full_hits_at_10": hits_10,
        "hybrid_misses_recall_lt_1": len(eligible) - hits_10,
        "missed_question_ids": missed_qids,
        "hybrid_recall_at_5": mean_r5,
        "hybrid_mrr_at_10": mean_mrr10,
        "hybrid_latency_ms_mean": statistics.fmean(latencies_ms),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"subset_{args.exp_name}.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[SUBSET:{args.exp_name}] docs={len(subset_records)} ({req_found} targets + {bg_sampled} bg) "
        f"chunks={chunk_count:,} build={build_sec:.1f}s "
        f"Recall@10={hits_10}/{len(eligible)} ({mean_r10:.4f}) MRR@10={mean_mrr10:.4f} -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
