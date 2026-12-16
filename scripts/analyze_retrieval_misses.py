from __future__ import annotations

import argparse
import json
from collections import Counter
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


def _classify_miss(
    expected_doc_ids: list[str],
    doc_map: dict[str, dict[str, Any]],
    dense_hit: bool,
    sparse_hit: bool,
) -> tuple[str, list[str]]:
    missing_from_corpus = [doc_id for doc_id in expected_doc_ids if doc_id not in doc_map]
    if missing_from_corpus:
        return "missing_expected_doc_in_corpus", missing_from_corpus

    empty_or_short_docs = [
        doc_id
        for doc_id in expected_doc_ids
        if len((doc_map[doc_id].get("text") or "").strip()) < 100
    ]
    if empty_or_short_docs:
        return "short_or_empty_target_doc", empty_or_short_docs

    if dense_hit or sparse_hit:
        return "rank_fusion_or_cutoff_loss", []

    return "both_dense_and_sparse_missed", []


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze hybrid retrieval misses on answerable cases.")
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
    parser.add_argument(
        "--documents",
        type=Path,
        default=Path("data/processed/techqa_documents.jsonl"),
    )
    parser.add_argument(
        "--split",
        type=str,
        default="evaluation",
        help="Target local_split in benchmark cases (default: evaluation).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="hybrid",
        help="Primary retrieval mode to inspect for misses (default: hybrid).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/eval/results/techqa_hybrid_miss_analysis.json"),
    )
    args = parser.parse_args()

    benchmark_rows = _load_jsonl(args.benchmark_cases)
    retrieval_rows = _load_jsonl(args.retrieval_cases)
    doc_rows = _load_jsonl(args.documents)

    bench_by_qid: dict[str, dict[str, Any]] = {
        row["question_id"]: row
        for row in benchmark_rows
        if row.get("local_split") == args.split and row.get("is_answerable") is True
    }

    doc_map: dict[str, dict[str, Any]] = {}
    for row in doc_rows:
        doc_id = row.get("document_id") or row.get("id")
        if doc_id:
            doc_map[str(doc_id)] = row

    by_qid_mode: dict[tuple[str, str], dict[str, Any]] = {
        (str(row.get("question_id")), str(row.get("mode"))): row
        for row in retrieval_rows
    }

    evaluated_qids: list[str] = []
    missed_cases: list[dict[str, Any]] = []
    full_miss_count = 0
    partial_miss_count = 0
    category_counts: Counter[str] = Counter()

    for qid, bench in bench_by_qid.items():
        primary = by_qid_mode.get((qid, args.mode))
        if primary is None:
            continue
        evaluated_qids.append(qid)

        recall_10 = float(primary.get("recall_at_10") or 0.0)
        if recall_10 >= 1.0:
            continue

        expected_ids = [str(x) for x in (bench.get("expected_document_ids") or [])]
        retrieved_10 = [str(x) for x in (primary.get("retrieved_document_ids_at_10") or [])]
        matched_10 = [doc_id for doc_id in expected_ids if doc_id in set(retrieved_10)]
        unmatched_10 = [doc_id for doc_id in expected_ids if doc_id not in set(retrieved_10)]

        if recall_10 == 0.0 or len(matched_10) == 0:
            miss_type = "full_miss"
            full_miss_count += 1
        else:
            miss_type = "partial_miss"
            partial_miss_count += 1

        dense_row = by_qid_mode.get((qid, "dense"), {})
        sparse_row = by_qid_mode.get((qid, "sparse"), {})
        dense_ret = set(str(x) for x in (dense_row.get("retrieved_document_ids_at_10") or []))
        sparse_ret = set(str(x) for x in (sparse_row.get("retrieved_document_ids_at_10") or []))

        dense_hit = any(doc_id in dense_ret for doc_id in expected_ids)
        sparse_hit = any(doc_id in sparse_ret for doc_id in expected_ids)

        category, extra_ids = _classify_miss(expected_ids, doc_map, dense_hit, sparse_hit)
        category_counts[category] += 1

        doc_lengths = {
            doc_id: len((doc_map[doc_id].get("text") or ""))
            for doc_id in expected_ids
            if doc_id in doc_map
        }
        doc_warnings = {
            doc_id: (doc_map[doc_id].get("warnings") or [])
            for doc_id in expected_ids
            if doc_id in doc_map and (doc_map[doc_id].get("warnings") or [])
        }

        missed_cases.append(
            {
                "question_id": qid,
                "miss_type": miss_type,
                "category": category,
                "recall_at_5": primary.get("recall_at_5"),
                "recall_at_10": recall_10,
                "reciprocal_rank_at_10": primary.get("reciprocal_rank_at_10"),
                "expected_document_count": len(expected_ids),
                "expected_document_ids": expected_ids,
                "matched_in_top10": matched_10,
                "unmatched_in_top10": unmatched_10,
                "missing_from_corpus": extra_ids if category == "missing_expected_doc_in_corpus" else [],
                "dense_recall_at_10": dense_row.get("recall_at_10"),
                "sparse_recall_at_10": sparse_row.get("recall_at_10"),
                "expected_doc_char_lengths": doc_lengths,
                "expected_doc_warnings": doc_warnings,
                "question_preview": (bench.get("question") or "")[:180],
            }
        )

    report = {
        "split": args.split,
        "mode": args.mode,
        "answerable_cases_in_split": len(bench_by_qid),
        "cases_with_mode_results": len(evaluated_qids),
        "total_misses_recall_at_10_lt_1": len(missed_cases),
        "full_misses": full_miss_count,
        "partial_misses": partial_miss_count,
        "category_counts": dict(category_counts),
        "cases": missed_cases,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Split: {args.split} | Mode: {args.mode}")
    print(f"Answerable benchmark cases: {len(bench_by_qid)} | Cases with {args.mode} rows: {len(evaluated_qids)}")
    print(f"Total misses (recall@10 < 1.0): {len(missed_cases)} (full={full_miss_count}, partial={partial_miss_count})")
    print("Category breakdown:", dict(category_counts))
    print(f"Saved report to: {args.output}")
    print("\nFirst 5 missed cases:")
    for item in missed_cases[:5]:
        print(
            f"  - {item['question_id']} [{item['miss_type']} / {item['category']}]: "
            f"recall@10={item['recall_at_10']}, dense={item['dense_recall_at_10']}, "
            f"sparse={item['sparse_recall_at_10']}, lens={item['expected_doc_char_lengths']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
