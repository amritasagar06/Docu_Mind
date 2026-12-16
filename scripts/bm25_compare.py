"""Explain old vs current BM25 on identical chunks, check parity with an exhaustive scorer, time scaling."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import sys
from time import perf_counter

from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from documind.retrieval.bm25 import BM25SearchIndex, tokenize  # noqa: E402
from documind.retrieval.manifest import ChunkManifestStore  # noqa: E402


class Exhaustive:
    """Scores every chunk without the inverted index. Test oracle only."""

    def __init__(self, chunks, k1: float = 1.5, b: float = 0.75) -> None:
        self.ids = [c.chunk_id for c in chunks]
        self.tf = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(t.values()) for t in self.tf]
        self.avgdl = sum(self.lengths) / len(self.lengths)
        self.df = Counter(term for t in self.tf for term in t)
        self.k1, self.b = k1, b

    def top(self, question: str, n: int = 10) -> list[tuple[int, float]]:
        total = len(self.tf)
        idf = {t: math.log((total - self.df[t] + 0.5) / (self.df[t] + 0.5) + 1.0)
               for t in sorted(set(tokenize(question))) if t in self.df}
        scored = []
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avgdl)
            score = sum(w * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t, w in idf.items() if t in tf)
            if score > 0:
                scored.append((i, score))
        scored.sort(key=lambda item: (-item[1], self.ids[item[0]]))
        return scored[:n]


class ListStore:
    def __init__(self, chunks):
        self.chunks = chunks

    def load(self):
        return list(self.chunks)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="queries to use (0 = all 182)")
    args = parser.parse_args()
    out = ROOT / "reports/bm25"
    out.mkdir(parents=True, exist_ok=True)
    chunks = ChunkManifestStore(ROOT / "data/indexes/techqa/chunk_manifest.jsonl").load()
    cases = [json.loads(x) for x in (ROOT / "data/processed/techqa_benchmark_cases.jsonl")
             .read_text(encoding="utf-8").splitlines() if x]
    cases = [c for c in cases if c["local_split"] == "evaluation"]
    cases = cases[: args.limit or None]
    print(f"{len(chunks)} chunks, {len(cases)} queries. Building scorers...", flush=True)
    index = BM25SearchIndex(ListStore(chunks))
    oracle = Exhaustive(chunks)
    old = BM25Okapi([tokenize(c.text) for c in chunks])
    position = {c.chunk_id: i for i, c in enumerate(chunks)}

    hits = Counter()
    scored = 0
    rows = []
    for number, case in enumerate(cases, start=1):
        question, expected = case["question"], set(case["expected_document_ids"])
        terms = tokenize(question)
        exact = oracle.top(question)
        fast = index.query(question, 10)
        rankings = {"current": [position[r.chunk.chunk_id] for r in fast]}
        for name, query_terms in (("old_rank_bm25", terms), ("old_idf_unique_terms", sorted(set(terms)))):
            scores = old.get_scores(query_terms)
            rankings[name] = sorted(range(len(chunks)), key=lambda i: (-scores[i], chunks[i].chunk_id))[:10]
        a, b = [i for i, _ in exact], rankings["current"]
        rows.append({
            "question_id": case["question_id"],
            "overlap_at_10": len(set(a) & set(b)) / len(a) if a else float(not b),
            "identical_order": a == b,
            "max_score_delta": max((abs(x[1] - y.score) for x, y in zip(exact, fast)), default=0.0),
            "hit": {k: any(chunks[i].document_id in expected for i in v) for k, v in rankings.items()},
        })
        if expected:
            scored += 1
            hits.update(k for k, hit in rows[-1]["hit"].items() if hit)
        if number % 10 == 0 or number == len(cases):
            print(f"compared {number}/{len(cases)}", flush=True)

    del index, oracle, old  # free memory before building the scaling indexes
    scaling = []
    sample = [c["question"] for c in cases[:30]]
    for size in sorted({min(10_000, len(chunks)), min(50_000, len(chunks)), len(chunks)}):
        subset = chunks[:size]
        for name, scorer in (("exhaustive", Exhaustive(subset)), ("inverted", BM25SearchIndex(ListStore(subset)))):
            run = scorer.top if name == "exhaustive" else (lambda q: scorer.query(q, 10))
            for question in sample[:3]:
                run(question)
            times = []
            for question in sample:
                started = perf_counter()
                run(question)
                times.append((perf_counter() - started) * 1000)
            times.sort()
            scaling.append({"chunks": size, "scorer": name, "n": len(times),
                            "median_ms": statistics.median(times),
                            "p95_ms": times[math.ceil(0.95 * len(times)) - 1]})
            print(scaling[-1], flush=True)

    summary = {
        "queries": len(rows), "answerable_scored": scored,
        "hits_at_10": dict(hits),
        "parity": {"mean_overlap_at_10": statistics.fmean(r["overlap_at_10"] for r in rows),
                   "identical_top10": sum(r["identical_order"] for r in rows),
                   "max_score_delta": max(r["max_score_delta"] for r in rows)},
        "scaling": scaling,
    }
    (out / "bm25_comparison.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out / "bm25_per_question.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
