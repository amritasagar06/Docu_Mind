from __future__ import annotations

import argparse
import json
from pathlib import Path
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


def _build_chunks(strategy: str, max_chars: int, overlap_chars: int) -> list:
    cfg = ChunkingConfig(max_chars=max_chars, overlap_chars=overlap_chars)
    if strategy == "fixed":
        chunker = FixedSizeChunker(cfg)
    elif strategy == "recursive":
        chunker = RecursiveChunker(cfg)
    else:
        raise ValueError(f"Unsupported strategy for sweep: {strategy}")

    chunks = []
    with DOCS_PATH.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            doc = Document(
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
            doc_chunks = chunker.chunk(doc)
            for chunk in doc_chunks:
                chunk.document_id = record["document_id"]
            chunks.extend(doc_chunks)
            if line_number % 5000 == 0:
                print(f"  Chunked {line_number:,} docs -> {len(chunks):,} chunks", flush=True)
    return chunks


def _ensure_index(
    exp_name: str,
    strategy: str,
    max_chars: int,
    overlap_chars: int,
    model_name: str,
    model_revision: str | None,
    rrf_constant: int,
    embed_batch_size: int = 128,
    upsert_batch_size: int = 2048,
) -> tuple[HybridRetriever, int]:
    exp_dir = INDEXES_ROOT / f"exp_{exp_name}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    meta_path = exp_dir / "experiment_meta.json"
    manifest_store = ChunkManifestStore(exp_dir / "chunk_manifest.jsonl")

    desired_meta = {
        "exp_name": exp_name,
        "strategy": strategy,
        "max_chars": max_chars,
        "overlap_chars": overlap_chars,
        "embedding_model": model_name,
        "embedding_revision": model_revision,
        "rrf_constant": rrf_constant,
    }

    embedder = SentenceTransformerEmbedder(
        model_name=model_name,
        device="cpu",
        batch_size=embed_batch_size,
        revision=model_revision,
    )
    collection_name = f"techqa_{exp_name}"
    vector_store = ChromaVectorStore(exp_dir / "chroma", embedder, collection_name=collection_name)

    if meta_path.is_file() and manifest_store.path.is_file():
        existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        manifest_chunks = manifest_store.load()
        if existing_meta == desired_meta and manifest_chunks and vector_store.count == len(manifest_chunks):
            print(f"Reusing existing index {exp_dir} ({len(manifest_chunks):,} chunks)", flush=True)
            bm25 = BM25SearchIndex(manifest_store)
            retriever = HybridRetriever(vector_store, bm25, rrf_constant=rrf_constant)
            return retriever, len(manifest_chunks)

    print(f"Building index {exp_dir} with {desired_meta}", flush=True)
    chunks = _build_chunks(strategy, max_chars, overlap_chars)
    if not chunks:
        raise RuntimeError(f"No chunks generated for {exp_name}")

    existing_names = vector_store._collection_names()
    if collection_name in existing_names:
        vector_store._client.delete_collection(name=collection_name)
    vector_store = ChromaVectorStore(exp_dir / "chroma", embedder, collection_name=collection_name)

    t_start = perf_counter()
    total_batches = (len(chunks) + upsert_batch_size - 1) // upsert_batch_size
    for batch_idx, start in enumerate(range(0, len(chunks), upsert_batch_size), start=1):
        t_batch = perf_counter()
        vector_store.add(chunks[start : start + upsert_batch_size])
        done = min(start + upsert_batch_size, len(chunks))
        batch_sec = perf_counter() - t_batch
        elapsed = perf_counter() - t_start
        rate = done / elapsed if elapsed > 0 else 0.0
        eta_sec = (len(chunks) - done) / rate if rate > 0 else 0.0
        print(
            f"  Batch {batch_idx}/{total_batches}: {done:,}/{len(chunks):,} chunks "
            f"({batch_sec:.1f}s/batch, {rate:.0f} chunks/s, elapsed={elapsed:.0f}s, eta={eta_sec:.0f}s)",
            flush=True,
        )

    manifest_store.replace(chunks)
    bm25 = BM25SearchIndex(manifest_store)
    meta_path.write_text(json.dumps(desired_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    retriever = HybridRetriever(vector_store, bm25, rrf_constant=rrf_constant)
    return retriever, len(chunks)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run isolated retrieval experiments on the 111 TechQA eval cases.")
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--strategy", type=str, default="fixed", choices=["fixed", "recursive"])
    parser.add_argument("--max-chars", type=int, default=1000)
    parser.add_argument("--overlap-chars", type=int, default=150)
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
    if len(eligible) != 111:
        print(f"Warning: expected 111 eligible evaluation cases, found {len(eligible)}")

    retriever, chunk_count = _ensure_index(
        exp_name=args.exp_name,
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
    zero_recall_qids: list[str] = []

    for idx, row in enumerate(eligible, start=1):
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
        hit_10 = set(ranked_doc_ids[:10]) & expected
        hit_5 = set(ranked_doc_ids[:5]) & expected
        r10 = len(hit_10) / len(expected)
        r5 = len(hit_5) / len(expected)
        relevant_ranks = [rank for rank, doc_id in enumerate(ranked_doc_ids, start=1) if doc_id in expected]
        mrr10 = 1.0 / relevant_ranks[0] if relevant_ranks else 0.0
        recalls_10.append(r10)
        recalls_5.append(r5)
        mrrs_10.append(mrr10)
        if r10 < 1.0:
            zero_recall_qids.append(str(row["question_id"]))

    mean_r10 = statistics.fmean(recalls_10)
    mean_r5 = statistics.fmean(recalls_5)
    mean_mrr10 = statistics.fmean(mrrs_10)
    hits_10 = sum(1 for v in recalls_10 if v >= 1.0)

    out = {
        "exp_name": args.exp_name,
        "n_eligible_eval_cases": len(eligible),
        "indexed_chunks": chunk_count,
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
        "missed_question_ids": zero_recall_qids,
        "hybrid_recall_at_5": mean_r5,
        "hybrid_mrr_at_10": mean_mrr10,
        "hybrid_latency_ms_mean": statistics.fmean(latencies_ms),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"exp_{args.exp_name}.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[{args.exp_name}] n={len(eligible)} chunks={chunk_count:,} "
        f"Recall@10={hits_10}/{len(eligible)} ({mean_r10:.4f}) "
        f"MRR@10={mean_mrr10:.4f} latency_mean={statistics.fmean(latencies_ms):.1f}ms -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
