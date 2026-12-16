"""Compare dense, sparse, and RRF hybrid retrieval on held-out TechQA cases.

Only question text is supplied to search. Expected document IDs and labels are
used after retrieval to compute metrics, and reference answers are never read.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import hashlib
from importlib import metadata
import json
import math
import platform
from pathlib import Path
import statistics
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from documind.embeddings.sentence_transformers import (  # noqa: E402
    DEFAULT_MODEL_NAME,
    DEFAULT_MODEL_REVISION,
    SentenceTransformerEmbedder,
)
from documind.retrieval import LocalIndexManager  # noqa: E402
from documind.retrieval.abstention import (  # noqa: E402
    calibrate_abstention_config,
    compute_abstention_metrics,
    decide_abstention,
)
from documind.retrieval.stats import (  # noqa: E402
    bootstrap_metric_ci,
    paired_bootstrap_comparison,
)


BENCHMARK = ROOT / "data/processed/techqa_benchmark_cases.jsonl"
SOURCE_MANIFEST = ROOT / "data/manifests/techqa.json"
INDEX_DIR = ROOT / "data/indexes/techqa"
RESULTS_DIR = ROOT / "data/eval/results"
MODES = ("dense", "sparse", "hybrid")
METRICS = ("recall_at_5", "recall_at_10", "reciprocal_rank_at_10")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def _serialize_stat(obj: object) -> object:
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    return obj


def _extract_scores_and_texts(results: list[object]) -> tuple[list[float], list[str]]:
    scores: list[float] = []
    texts: list[str] = []
    for item in results:
        score = getattr(item, "score", None)
        if score is not None:
            scores.append(float(score))
        chunk = getattr(item, "chunk", None)
        chunk_text = getattr(chunk, "text", None) if chunk is not None else getattr(item, "text", None)
        if isinstance(chunk_text, str):
            texts.append(chunk_text)
    return scores, texts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=3, help="development questions per mode for warm-up")
    parser.add_argument("--dense-k", type=int, default=10, help="dense candidates retrieved before fusion")
    parser.add_argument("--sparse-k", type=int, default=10, help="sparse candidates retrieved before fusion")
    parser.add_argument("--rrf-constant", type=int, default=60, help="reciprocal rank fusion k constant")
    parser.add_argument("--bootstrap-resamples", type=int, default=2000, help="paired bootstrap resamples")
    parser.add_argument("--seed", type=int, default=42, help="random seed for bootstrap and calibration")
    parser.add_argument(
        "--calibration-limit",
        type=int,
        default=100,
        help="max development cases for abstention calibration (0 skips calibration)",
    )
    parser.add_argument("--skip-abstention", action="store_true", help="skip abstention calibration and evaluation")

    args = parser.parse_args()
    if args.warmup < 0:
        raise SystemExit("--warmup cannot be negative")
    if args.dense_k < 1 or args.sparse_k < 1:
        raise SystemExit("--dense-k and --sparse-k must be at least 1")
    if args.rrf_constant < 1:
        raise SystemExit("--rrf-constant must be at least 1")
    if args.bootstrap_resamples < 100:
        raise SystemExit("--bootstrap-resamples must be at least 100")
    if args.calibration_limit < 0:
        raise SystemExit("--calibration-limit cannot be negative")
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
    evaluation = [row for row in rows if row["local_split"] == "evaluation"]
    development = [row for row in rows if row["local_split"] == "development"]
    eligible = [row for row in evaluation if row["is_answerable"] and row["expected_document_ids"]]
    no_target = [row for row in evaluation if row["is_answerable"] and not row["expected_document_ids"]]
    unanswerable = [row for row in evaluation if not row["is_answerable"]]
    if not eligible:
        raise SystemExit("No answerable evaluation cases with expected document IDs")

    manager = LocalIndexManager(
        INDEX_DIR,
        SentenceTransformerEmbedder(device="cpu"),
        collection_name="techqa_chunks",
        rrf_constant=args.rrf_constant,
    )
    if manager.vector_store.count != manager.keyword_index.count or not manager.vector_store.count:
        raise SystemExit("Dense and sparse indexes are missing or inconsistent; run scripts/index_techqa.py")

    # Warm only with development questions. No labels or answers enter search.
    warmups = development[: args.warmup]
    for row in warmups:
        for mode in MODES:
            manager.search(
                row["question"],
                mode=mode,
                top_k=10,
                dense_k=args.dense_k,
                sparse_k=args.sparse_k,
            )

    # Calibrate abstention thresholds strictly on a bounded slice of the development partition.
    dev_observations: list[tuple[bool, float, float]] = []
    abstention_cfg = None
    if not args.skip_abstention and args.calibration_limit > 0:
        calibration_rows = development[: args.calibration_limit]
        for idx, row in enumerate(calibration_rows, start=1):
            dev_results = manager.search(
                row["question"],
                mode="hybrid",
                top_k=10,
                dense_k=args.dense_k,
                sparse_k=args.sparse_k,
            )
            dev_scores, dev_texts = _extract_scores_and_texts(dev_results)
            top_score = max(dev_scores) if dev_scores else 0.0
            probe = decide_abstention(
                question=row["question"],
                top_scores=[float("inf")] if dev_scores else [],
                top_passage_texts=dev_texts,
                config=calibrate_abstention_config([(True, 1.0, 0.0)]),
            )
            dev_observations.append((bool(row["is_answerable"]), top_score, probe.support_overlap))
            if idx % 25 == 0 or idx == len(calibration_rows):
                print(f"Calibrated abstention on {idx}/{len(calibration_rows)} dev cases", flush=True)

        abstention_cfg = calibrate_abstention_config(
            dev_observations,
            max_false_abstention_rate=0.15,
        )

    timings: dict[str, list[float]] = {mode: [] for mode in MODES}
    records: list[dict[str, object]] = []
    per_mode_metric_vectors: dict[str, dict[str, list[float]]] = {
        mode: {metric: [] for metric in METRICS} for mode in MODES
    }
    hybrid_results_by_qid: dict[str, list[object]] = {}

    for case_index, row in enumerate(eligible):
        expected = set(row["expected_document_ids"])
        # Rotate which algorithm runs first to reduce systematic order effects.
        order = MODES[case_index % len(MODES) :] + MODES[: case_index % len(MODES)]
        results_by_mode = {}
        for mode in order:
            started = perf_counter()
            results = manager.search(
                row["question"],
                mode=mode,
                top_k=10,
                dense_k=args.dense_k,
                sparse_k=args.sparse_k,
            )
            elapsed_ms = (perf_counter() - started) * 1000
            timings[mode].append(elapsed_ms)
            results_by_mode[mode] = results
        hybrid_results_by_qid[str(row["question_id"])] = results_by_mode["hybrid"]
        for mode in MODES:
            results = results_by_mode[mode]
            ranked_doc_ids = [result.chunk.document_id for result in results]
            relevant_ranks = [rank for rank, document_id in enumerate(ranked_doc_ids, start=1) if document_id in expected]
            hit_docs_5 = set(ranked_doc_ids[:5]) & expected
            hit_docs_10 = set(ranked_doc_ids[:10]) & expected
            r5 = len(hit_docs_5) / len(expected)
            r10 = len(hit_docs_10) / len(expected)
            mrr10 = 1.0 / relevant_ranks[0] if relevant_ranks else 0.0
            per_mode_metric_vectors[mode]["recall_at_5"].append(r5)
            per_mode_metric_vectors[mode]["recall_at_10"].append(r10)
            per_mode_metric_vectors[mode]["reciprocal_rank_at_10"].append(mrr10)
            records.append({
                "question_id": row["question_id"],
                "mode": mode,
                "expected_document_count": len(expected),
                "retrieved_document_ids_at_10": ranked_doc_ids,
                "recall_at_5": r5,
                "recall_at_10": r10,
                "reciprocal_rank_at_10": mrr10,
                "latency_ms": timings[mode][-1],
            })
        if (case_index + 1) % 10 == 0 or case_index + 1 == len(eligible):
            print(f"Evaluated {case_index + 1}/{len(eligible)} eligible held-out questions", flush=True)

    abstention_section: dict[str, object]
    abstention_decisions: list[dict[str, object]] = []
    if abstention_cfg is not None:
        eval_abstention_rows = eligible + unanswerable
        is_answerable_flags: list[bool] = []
        predicted_abstained_flags: list[bool] = []
        for row in eval_abstention_rows:
            qid = str(row["question_id"])
            hybrid_res = hybrid_results_by_qid.get(qid)
            if hybrid_res is None:
                hybrid_res = manager.search(
                    row["question"],
                    mode="hybrid",
                    top_k=10,
                    dense_k=args.dense_k,
                    sparse_k=args.sparse_k,
                )
            scores, texts = _extract_scores_and_texts(hybrid_res)
            decision = decide_abstention(
                question=row["question"],
                top_scores=scores,
                top_passage_texts=texts,
                config=abstention_cfg,
            )
            ans_flag = bool(row["is_answerable"])
            is_answerable_flags.append(ans_flag)
            predicted_abstained_flags.append(decision.abstained)
            abstention_decisions.append({
                "question_id": qid,
                "is_answerable": ans_flag,
                "abstained": decision.abstained,
                "reason": decision.reason,
                "top_score": decision.top_score,
                "support_overlap": decision.support_overlap,
            })

        abstention_metrics = compute_abstention_metrics(
            is_answerable=is_answerable_flags,
            predicted_abstained=predicted_abstained_flags,
            answered_correct=[None] * len(eval_abstention_rows),
        )
        abstention_section = {
            "calibration_split": "development",
            "calibration_cases": len(dev_observations),
            "calibrated_config": {
                "min_top_score": abstention_cfg.min_top_score,
                "min_support_overlap": abstention_cfg.min_support_overlap,
            },
            "evaluation_cases_evaluated": len(eval_abstention_rows),
            "metrics": abstention_metrics,
        }
    else:
        abstention_section = {
            "skipped": True,
            "calibration_cases": 0,
        }

    # Paired bootstrap confidence intervals and comparisons.
    bootstrap_cis: dict[str, dict[str, object]] = {}
    paired_comparisons: dict[str, dict[str, object]] = {}
    for metric in METRICS:
        bootstrap_cis[metric] = {
            mode: _serialize_stat(
                bootstrap_metric_ci(
                    per_mode_metric_vectors[mode][metric],
                    n_resamples=args.bootstrap_resamples,
                    seed=args.seed,
                )
            )
            for mode in MODES
        }
        paired_comparisons[metric] = {
            "hybrid_vs_dense": _serialize_stat(
                paired_bootstrap_comparison(
                    per_mode_metric_vectors["hybrid"][metric],
                    per_mode_metric_vectors["dense"][metric],
                    mode_a="hybrid",
                    mode_b="dense",
                    metric=metric,
                    n_resamples=args.bootstrap_resamples,
                    seed=args.seed,
                )
            ),
            "hybrid_vs_sparse": _serialize_stat(
                paired_bootstrap_comparison(
                    per_mode_metric_vectors["hybrid"][metric],
                    per_mode_metric_vectors["sparse"][metric],
                    mode_a="hybrid",
                    mode_b="sparse",
                    metric=metric,
                    n_resamples=args.bootstrap_resamples,
                    seed=args.seed,
                )
            ),
        }

    summary = {
        "dataset_id": source_manifest["dataset_id"],
        "dataset_revision": source_manifest["revision"],
        "benchmark_sha256": _sha256(BENCHMARK),
        "normalized_documents_sha256": source_manifest["normalized_files"]["techqa_documents.jsonl"]["sha256"],
        "evaluation_split": "evaluation",
        "evaluation_split_seed": source_manifest["normalization"]["stats"]["local_split_seed"],
        "evaluated_answerable_with_targets": len(eligible),
        "excluded_unanswerable": len(unanswerable),
        "excluded_answerable_without_targets": len(no_target),
        "evaluation_cases_total": len(evaluation),
        "warmup_development_questions_per_mode": len(warmups),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "chromadb": metadata.version("chromadb"),
            "sentence_transformers": metadata.version("sentence-transformers"),
            "rank_bm25": metadata.version("rank-bm25"),
        },
        "indexed_chunk_count": manager.vector_store.count,
        "indexed_document_count": len({chunk.document_id for chunk in manager.chunks()}),
        "retrieval_configuration": {
            "chunk_strategy": index_config["chunking"],
            "embedding_model": index_config["embedding_model"],
            "embedding_revision": index_config["embedding_revision"],
            "device": "cpu",
            "dense_k": args.dense_k,
            "sparse_k": args.sparse_k,
            "returned_top_k": 10,
            "rrf_constant": args.rrf_constant,
        },
        "metrics_definition": {
            "recall_at_k": "Macro mean across eligible questions of distinct expected documents found among the top k returned chunks divided by expected document count.",
            "mrr_at_10": "Macro mean reciprocal rank of the first chunk whose canonical document ID is expected; zero when none appears in top 10.",
            "latency": "Retrieval call wall time per question; excludes model loading via development warm-up, index build, and evaluation I/O.",
        },
        "results": {},
        "statistical_comparison": {
            "bootstrap_resamples": args.bootstrap_resamples,
            "seed": args.seed,
            "per_mode_bootstrap_ci": bootstrap_cis,
            "paired_comparisons": paired_comparisons,
        },
        "abstention_evaluation": abstention_section,
        "limitations": [
            "TechQA evaluation questions and expected context documents originate from the same source corpus; this measures recovery of known evidence, not generalization to unseen organizations or documents.",
            "Unanswerable and answerable-without-target cases are excluded from recall and MRR because no expected document set exists; this report does not measure abstention quality.",
            "Chunk ranking is mapped to document IDs; retrieving several chunks from one document counts once toward recall.",
            "Latency is local CPU measurements and depends on hardware, cache state, and background load; hybrid performs both dense and BM25 retrieval.",
            "This compares retrieval only; it does not measure answer correctness, faithfulness, or citation quality.",
        ],
    }
    for mode in MODES:
        mode_rows = [record for record in records if record["mode"] == mode]
        latency = timings[mode]
        summary["results"][mode] = {
            "n": len(mode_rows),
            "recall_at_5": statistics.fmean(record["recall_at_5"] for record in mode_rows),
            "recall_at_10": statistics.fmean(record["recall_at_10"] for record in mode_rows),
            "mrr_at_10": statistics.fmean(record["reciprocal_rank_at_10"] for record in mode_rows),
            "latency_ms_mean": statistics.fmean(latency),
            "latency_ms_median": statistics.median(latency),
            "latency_ms_p95": _percentile(latency, 0.95),
        }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    records_path = RESULTS_DIR / "techqa_retrieval_cases.jsonl"
    with records_path.open("w", encoding="utf-8", newline="\n") as output:
        for record in sorted(records, key=lambda item: (str(item["question_id"]), str(item["mode"]))):
            output.write(json.dumps(record, sort_keys=True) + "\n")
    if abstention_decisions:
        abstention_path = RESULTS_DIR / "techqa_abstention_cases.jsonl"
        with abstention_path.open("w", encoding="utf-8", newline="\n") as output:
            for item in sorted(abstention_decisions, key=lambda row_item: str(row_item["question_id"])):
                output.write(json.dumps(item, sort_keys=True) + "\n")
        summary["abstention_evaluation"]["per_case_results"] = str(abstention_path.relative_to(ROOT)).replace("\\", "/")

    summary["per_case_results"] = str(records_path.relative_to(ROOT)).replace("\\", "/")
    (RESULTS_DIR / "techqa_retrieval_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Saved results to {RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())