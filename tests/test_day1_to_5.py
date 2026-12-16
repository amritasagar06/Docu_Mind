import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from documind.chunking.base import Chunk  # noqa: E402
from documind.llm_run import make_client, run_row  # noqa: E402
from documind.metrics import recall_at_k, reciprocal_rank_at_k  # noqa: E402
from documind.retrieval.bm25 import BM25SearchIndex  # noqa: E402


def test_metrics_by_hand() -> None:
    ranked = ["x", "a", "a", "b"]
    assert recall_at_k(ranked, {"a", "b"}, 3) == 0.5
    assert recall_at_k(ranked, {"a", "b"}, 4) == 1.0
    assert recall_at_k(ranked, {"z"}, 4) == 0.0
    assert reciprocal_rank_at_k(ranked, {"a"}) == 0.5
    assert reciprocal_rank_at_k(ranked, {"z"}) == 0.0


def test_committed_splits_do_not_overlap() -> None:
    load = lambda n: json.loads((ROOT / "data/splits" / f"{n}.json").read_text())
    dev, smoke, heldout = load("gold_dev_ids"), load("smoke_ids"), load("heldout_ids")
    assert (len(dev), len(smoke), len(heldout)) == (60, 24, 182)
    assert set(smoke) <= set(dev)
    assert not set(dev) & set(heldout)


def test_split_is_deterministic() -> None:
    from make_splits import build
    rows = [{"question_id": f"q{i}", "is_answerable": i % 2 == 0,
             "local_split": "development" if i < 100 else "evaluation"} for i in range(120)]
    assert build(rows) == build(list(reversed(rows)))


def test_prompt_contains_only_question_and_evidence() -> None:
    seen = []

    class Spy:
        def generate(self, *, system_prompt, user_prompt, model):
            seen.append(user_prompt)
            return "{}"

    chunk = Chunk(chunk_id="c1", document_id="d1", text="Restart the server after changing the pool size.", chunk_index=0,
                  source_name="s", source_uri="u", strategy="fixed")
    row = {"question_id": "q1", "question": "How do I apply a pool change?",
           "reference_answer": "LEAK_ANSWER", "is_answerable": "LEAK_FLAG",
           "expected_document_ids": ["LEAK_DOC"]}
    run_row(row, [SimpleNamespace(chunk=chunk)], client=Spy(), model="m", llm="ollama")
    assert len(seen) == 1 and "LEAK" not in seen[0]
    assert "How do I apply a pool change?" in seen[0] and "Restart the server after changing the pool size." in seen[0]


def test_stub_needs_explicit_flag_and_dead_ollama_exits() -> None:
    options = {"base_url": "http://127.0.0.1:9", "model": "m", "timeout": 1.0}
    with pytest.raises(SystemExit):
        make_client("stub", allow_stub=False, **options)
    with pytest.raises(SystemExit):
        make_client("ollama", allow_stub=False, **options)


def test_bm25_matches_exhaustive_oracle() -> None:
    from bm25_compare import Exhaustive, ListStore
    rng = random.Random(42)
    words = [f"w{i}" for i in range(60)]
    weights = [1 / (i + 1) for i in range(60)]
    chunks = [Chunk(chunk_id=f"c{i:04d}", document_id=f"d{i}",
                    text=" ".join(rng.choices(words, weights, k=rng.randint(3, 40))),
                    chunk_index=0, source_name="s", source_uri="u", strategy="fixed")
              for i in range(300)]
    index, oracle = BM25SearchIndex(ListStore(chunks)), Exhaustive(chunks)
    for _ in range(50):
        question = " ".join(rng.choices(words, weights, k=8))
        exact = oracle.top(question)
        fast = index.query(question, 10)
        assert [chunks[i].chunk_id for i, _ in exact] == [r.chunk.chunk_id for r in fast]
        assert [r.score for r in fast] == pytest.approx([s for _, s in exact])


def test_reranking_rejects_invalid_limits() -> None:
    from documind.retrieval.reranking import IdentityReranker, RerankingPipeline
    for candidate_k, top_k in ((0, 1), (21, 1), (2, 3)):
        with pytest.raises(ValueError):
            RerankingPipeline(object(), IdentityReranker()).run("q", candidate_k=candidate_k, top_k=top_k)


def test_cross_encoder_checks_score_count() -> None:
    from documind.retrieval.hybrid import RetrievalResult
    from documind.retrieval.reranking import CrossEncoderReranker

    class Short:
        def predict(self, pairs, show_progress_bar=False):
            return [0.5]

    chunk = Chunk(chunk_id="c", document_id="d", text="t", chunk_index=0,
                  source_name="s", source_uri="u", strategy="fixed")
    with pytest.raises(ValueError, match="different number of scores"):
        CrossEncoderReranker(model=Short()).rerank("q", [RetrievalResult(chunk, "hybrid", 1.0)] * 2, 2)
