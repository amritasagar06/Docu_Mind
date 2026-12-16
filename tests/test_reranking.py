from __future__ import annotations

import inspect
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from documind.chunking.base import Chunk  # noqa: E402
from documind.embeddings.base import EmbeddingModel  # noqa: E402
from documind.retrieval.hybrid import RetrievalResult  # noqa: E402
from documind.retrieval.index import LocalIndexManager  # noqa: E402
from documind.retrieval.reranking import (  # noqa: E402
    CrossEncoderReranker,
    IdentityReranker,
    RerankingPipeline,
    build_reranker,
)


class _DummyEmbedder(EmbeddingModel):
    model_name = "dummy-embedder"
    revision = "local-stub"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(t) % 7 + 1), 0.5] for t in texts]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return self.embed(texts)


class _StubCrossEncoder:
    def predict(self, pairs: list[tuple[str, str]], show_progress_bar: bool = False) -> list[float]:
        return [10.0 if "restart" in passage.lower() else 1.0 for _, passage in pairs]


def _make_chunk(cid: str, doc_id: str, text: str, index: int = 0) -> Chunk:
    params = inspect.signature(Chunk).parameters
    kwargs: dict[str, object] = {
        "chunk_id": cid,
        "document_id": doc_id,
        "text": text,
    }
    if "source_name" in params:
        kwargs["source_name"] = f"{doc_id}.md"
    if "source_uri" in params:
        kwargs["source_uri"] = f"file:///{doc_id}.md"
    if "chunk_index" in params:
        kwargs["chunk_index"] = index
    elif "index" in params:
        kwargs["index"] = index
    if "strategy" in params:
        kwargs["strategy"] = "fixed"
    if "char_count" in params:
        kwargs["char_count"] = len(text)
    if "token_count" in params:
        kwargs["token_count"] = len(text.split())
    if "content_hash" in params:
        kwargs["content_hash"] = f"hash_{cid}"
    if "metadata" in params:
        kwargs["metadata"] = {}
    return Chunk(**kwargs)  # type: ignore[arg-type]

def test_identity_reranker_preserves_order_and_score() -> None:
    r1 = RetrievalResult(chunk=_make_chunk("c1", "d1", "first passage"), mode="hybrid", score=0.9)
    r2 = RetrievalResult(chunk=_make_chunk("c2", "d2", "second restart passage", index=1), mode="hybrid", score=0.4)
    reranked = IdentityReranker().rerank("how to restart", [r1, r2], top_k=2)

    assert [item.chunk.chunk_id for item in reranked] == ["c1", "c2"]
    assert [item.rerank_rank for item in reranked] == [1, 2]
    assert [item.score for item in reranked] == pytest.approx([0.9, 0.4])


def test_cross_encoder_requires_revision_without_injected_model() -> None:
    with pytest.raises(ValueError, match="pinned model revision"):
        CrossEncoderReranker(revision=None)

    reranker = build_reranker("cross-encoder", revision="rev-123", model=_StubCrossEncoder())
    r1 = RetrievalResult(chunk=_make_chunk("c1", "d1", "plain log output"), mode="hybrid", score=0.8)
    r2 = RetrievalResult(chunk=_make_chunk("c2", "d2", "restart the service now", index=1), mode="hybrid", score=0.2)
    out = reranker.rerank("restart service", [r1, r2], top_k=1)

    assert len(out) == 1
    assert out[0].chunk.chunk_id == "c2"
    assert out[0].retrieval_result.dense_score == r2.dense_score


def test_reranking_pipeline_bounds_and_latencies(tmp_path: Path) -> None:
    mgr = LocalIndexManager(tmp_path / "idx", _DummyEmbedder(), collection_name="test_rerank")
    mgr.add([
        _make_chunk("c1", "d1", "Restart the WebSphere server after config change."),
        _make_chunk("c2", "d2", "Check heap dump settings in the console.", index=1),
    ])
    pipeline = RerankingPipeline(mgr, IdentityReranker())
    run = pipeline.run("restart server", mode="hybrid", candidate_k=20, top_k=1, dense_k=10, sparse_k=10)

    assert len(run.results) == 1
    assert run.candidate_count <= 20
    assert run.retrieval_latency_ms >= 0.0
    assert run.reranking_latency_ms >= 0.0