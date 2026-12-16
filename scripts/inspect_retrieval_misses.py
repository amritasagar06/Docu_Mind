from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _doc_ranks(retrieved_ids: list[str], expected_ids: list[str]) -> dict[str, int | None]:
    ranks: dict[str, int | None] = {}
    for exp_id in expected_ids:
        try:
            ranks[exp_id] = retrieved_ids.index(exp_id) + 1
        except ValueError:
            ranks[exp_id] = None
    return ranks


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect fusion/cutoff and both-missed retrieval cases.")
    parser.add_argument(
        "--miss-analysis",
        type=Path,
        default=Path("data/eval/results/techqa_hybrid_miss_analysis.json"),
    )
    parser.add_argument(
        "--retrieval-cases",
        type=Path,
        default=Path("data/eval/results/techqa_retrieval_cases.jsonl"),
    )
    parser.add_argument(
        "--benchmark-cases",
        type=Path,
        default=Path("data/processed/techqa_benchmark_cases.jsonl"),
    )
    args = parser.parse_args()

    miss_report = json.loads(args.miss_analysis.read_text(encoding="utf-8"))
    retrieval_rows = _load_jsonl(args.retrieval_cases)
    benchmark_rows = _load_jsonl(args.benchmark_cases)

    bench_by_qid = {str(r["question_id"]): r for r in benchmark_rows}
    ret_by_qid_mode = {
        (str(r.get("question_id")), str(r.get("mode"))): r for r in retrieval_rows
    }

    print("=== CONFIRMED KEYS ===")
    print("miss_report keys:", sorted(miss_report.keys()))
    if miss_report.get("cases"):
        print("miss_report.cases[0] keys:", sorted(miss_report["cases"][0].keys()))
    if retrieval_rows:
        print("retrieval_cases[0] keys:", sorted(retrieval_rows[0].keys()))
    if benchmark_rows:
        print("benchmark_cases[0] keys:", sorted(benchmark_rows[0].keys()))

    fusion_cases = [c for c in miss_report.get("cases", []) if c.get("category") == "rank_fusion_or_cutoff_loss"]
    both_missed_cases = [c for c in miss_report.get("cases", []) if c.get("category") == "both_dense_and_sparse_missed"]

    print(f"\n=== 1. RANK_FUSION_OR_CUTOFF_LOSS CASES ({len(fusion_cases)}) ===")
    for idx, case in enumerate(fusion_cases, start=1):
        qid = str(case["question_id"])
        full_q = bench_by_qid.get(qid, {}).get("question") or case.get("question_preview", "")
        expected_ids = [str(x) for x in (case.get("expected_document_ids") or [])]

        dense_ids = [str(x) for x in (ret_by_qid_mode.get((qid, "dense"), {}).get("retrieved_document_ids_at_10") or [])]
        sparse_ids = [str(x) for x in (ret_by_qid_mode.get((qid, "sparse"), {}).get("retrieved_document_ids_at_10") or [])]
        hybrid_ids = [str(x) for x in (ret_by_qid_mode.get((qid, "hybrid"), {}).get("retrieved_document_ids_at_10") or [])]

        print(f"[{idx}] question_id: {qid}")
        print(f"    question: {full_q}")
        print(f"    expected_document_ids: {expected_ids}")
        print(f"    dense_rank: {_doc_ranks(dense_ids, expected_ids)}")
        print(f"    sparse_rank: {_doc_ranks(sparse_ids, expected_ids)}")
        print(f"    fused_rank (hybrid@10): {_doc_ranks(hybrid_ids, expected_ids)}")

    print(f"\n=== 2. BOTH_DENSE_AND_SPARSE_MISSED CASES ({len(both_missed_cases)}) ===")
    for idx, case in enumerate(both_missed_cases, start=1):
        qid = str(case["question_id"])
        full_q = bench_by_qid.get(qid, {}).get("question") or case.get("question_preview", "")
        expected_ids = [str(x) for x in (case.get("expected_document_ids") or [])]

        dense_top3 = [str(x) for x in (ret_by_qid_mode.get((qid, "dense"), {}).get("retrieved_document_ids_at_10") or [])[:3]]
        sparse_top3 = [str(x) for x in (ret_by_qid_mode.get((qid, "sparse"), {}).get("retrieved_document_ids_at_10") or [])[:3]]
        hybrid_top3 = [str(x) for x in (ret_by_qid_mode.get((qid, "hybrid"), {}).get("retrieved_document_ids_at_10") or [])[:3]]

        print(f"[{idx}] question_id: {qid}")
        print(f"    question: {full_q}")
        print(f"    expected_document_ids: {expected_ids}")
        print(f"    dense_top3:  {dense_top3}")
        print(f"    sparse_top3: {sparse_top3}")
        print(f"    hybrid_top3: {hybrid_top3}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
