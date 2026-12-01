"""Dense, sparse, and Reciprocal Rank Fusion retrieval interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from documind.chunking.base import Chunk
from documind.retrieval.bm25 import BM25Result, BM25SearchIndex
from documind.vectorstore.chroma import ChromaVectorStore, SearchResult as DenseResult


RetrievalMode = Literal["dense", "sparse", "hybrid"]


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Source-linked result with per-retriever rank and score provenance."""

    chunk: Chunk
    mode: RetrievalMode
    score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None


@dataclass(frozen=True, slots=True)
class DocumentRankingEntry:
    """Document-level aggregation derived consistently from ranked chunks."""

    document_id: str
    best_chunk: Chunk
    best_rank: int
    best_score: float
    matched_chunk_ids: tuple[str, ...]


class ReciprocalRankFusion:
    """Combine two ranked result lists with deterministic RRF ordering."""

    def __init__(self, constant: int = 60) -> None:
        if constant < 1:
            raise ValueError("constant must be at least 1")
        self.constant = constant

    def fuse(
        self,
        dense_results: list[DenseResult],
        sparse_results: list[BM25Result],
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        """Fuse source-linked results; missing channels contribute no score.

        A chunk's rank is its one-based position in the deduplicated channel list.
        Repeated IDs in one list keep their first occurrence so duplicate rows
        cannot inflate RRF weight.
        """
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        by_id: dict[str, dict[str, object]] = {}
        dense_rank_counter = 0
        for result in dense_results:
            cid = result.chunk.chunk_id
            if cid not in by_id or "dense_rank" not in by_id[cid]:
                dense_rank_counter += 1
                entry = by_id.setdefault(cid, {"chunk": result.chunk})
                entry["dense_rank"] = dense_rank_counter
                entry["dense_score"] = float(result.score)

        sparse_rank_counter = 0
        for result in sparse_results:
            cid = result.chunk.chunk_id
            if cid not in by_id or "sparse_rank" not in by_id[cid]:
                sparse_rank_counter += 1
                entry = by_id.setdefault(cid, {"chunk": result.chunk})
                entry["sparse_rank"] = sparse_rank_counter
                entry["sparse_score"] = float(result.score)

        fused: list[RetrievalResult] = []
        for entry in by_id.values():
            dense_rank = entry.get("dense_rank")
            sparse_rank = entry.get("sparse_rank")
            rrf_score = 0.0
            if dense_rank is not None:
                rrf_score += 1.0 / (self.constant + int(dense_rank))
            if sparse_rank is not None:
                rrf_score += 1.0 / (self.constant + int(sparse_rank))
            fused.append(
                RetrievalResult(
                    chunk=entry["chunk"],  # type: ignore[arg-type]
                    mode="hybrid",
                    score=rrf_score,
                    dense_rank=int(dense_rank) if dense_rank is not None else None,
                    sparse_rank=int(sparse_rank) if sparse_rank is not None else None,
                    dense_score=(
                        float(entry["dense_score"]) if "dense_score" in entry else None
                    ),
                    sparse_score=(
                        float(entry["sparse_score"]) if "sparse_score" in entry else None
                    ),
                    rrf_score=rrf_score,
                )
            )
        fused.sort(
            key=lambda result: (
                -result.score,
                min(
                    rank
                    for rank in (result.dense_rank, result.sparse_rank)
                    if rank is not None
                ),
                result.chunk.chunk_id,
            )
        )
        return fused[:top_k]


def rank_documents_from_chunks(
    results: list[RetrievalResult],
    *,
    top_docs: int | None = None,
) -> list[DocumentRankingEntry]:
    """Aggregate ranked chunks into a deterministic document-level ranking."""
    grouped: dict[str, list[tuple[int, RetrievalResult]]] = {}
    for rank_idx, item in enumerate(results, start=1):
        grouped.setdefault(item.chunk.document_id, []).append((rank_idx, item))

    entries: list[DocumentRankingEntry] = []
    for doc_id, items in grouped.items():
        best_rank, best_item = min(
            items, key=lambda pair: (pair[0], -pair[1].score, pair[1].chunk.chunk_id)
        )
        chunk_ids = tuple(
            dict.fromkeys(pair[1].chunk.chunk_id for pair in items)
        )
        entries.append(
            DocumentRankingEntry(
                document_id=doc_id,
                best_chunk=best_item.chunk,
                best_rank=best_rank,
                best_score=float(best_item.score),
                matched_chunk_ids=chunk_ids,
            )
        )

    entries.sort(key=lambda e: (-e.best_score, e.best_rank, e.document_id))
    return entries[:top_docs] if top_docs is not None else entries


class HybridRetriever:
    """Run dense-only, sparse-only, or fused retrieval over shared chunks."""

    def __init__(
        self,
        dense_index: ChromaVectorStore,
        sparse_index: BM25SearchIndex,
        rrf_constant: int = 60,
        *,
        dense_k: int = 10,
        sparse_k: int = 10,
    ) -> None:
        if dense_k < 1 or sparse_k < 1:
            raise ValueError("dense_k and sparse_k must be at least 1")
        self.dense_index = dense_index
        self.sparse_index = sparse_index
        self.rrf_constant = rrf_constant
        self.dense_k = dense_k
        self.sparse_k = sparse_k
        self.fusion = ReciprocalRankFusion(rrf_constant)

    def retrieve(
        self,
        question: str,
        *,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
        dense_k: int | None = None,
        sparse_k: int | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve the same question through a selected ranking strategy."""
        if not question.strip():
            raise ValueError("question cannot be empty")
        if mode not in {"dense", "sparse", "hybrid"}:
            raise ValueError("mode must be 'dense', 'sparse', or 'hybrid'")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        eff_dense_k = self.dense_k if dense_k is None else dense_k
        eff_sparse_k = self.sparse_k if sparse_k is None else sparse_k
        if eff_dense_k < 1 or eff_sparse_k < 1:
            raise ValueError("dense_k and sparse_k must be at least 1")

        dense_results = (
            self.dense_index.query(question, n_results=eff_dense_k)
            if mode in {"dense", "hybrid"}
            else []
        )
        sparse_results = (
            self.sparse_index.query(question, n_results=eff_sparse_k)
            if mode in {"sparse", "hybrid"}
            else []
        )

        if mode == "hybrid":
            return self.fusion.fuse(dense_results, sparse_results, top_k=top_k)
        if mode == "dense":
            out: list[RetrievalResult] = []
            seen: set[str] = set()
            for result in dense_results:
                cid = result.chunk.chunk_id
                if cid in seen:
                    continue
                seen.add(cid)
                out.append(
                    RetrievalResult(
                        chunk=result.chunk,
                        mode="dense",
                        score=result.score,
                        dense_rank=len(out) + 1,
                        dense_score=result.score,
                    )
                )
                if len(out) >= top_k:
                    break
            return out

        out_sparse: list[RetrievalResult] = []
        seen_sparse: set[str] = set()
        for result in sparse_results:
            cid = result.chunk.chunk_id
            if cid in seen_sparse:
                continue
            seen_sparse.add(cid)
            out_sparse.append(
                RetrievalResult(
                    chunk=result.chunk,
                    mode="sparse",
                    score=result.score,
                    sparse_rank=len(out_sparse) + 1,
                    sparse_score=result.score,
                )
            )
            if len(out_sparse) >= top_k:
                break
        return out_sparse