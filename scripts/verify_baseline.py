"""Recompute headline retrieval numbers from the frozen per-question outputs."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from documind.metrics import recall_at_k, reciprocal_rank_at_k  # noqa: E402


def main(folder: Path) -> int:
    summary = json.loads((folder / "techqa_retrieval_summary.json").read_text(encoding="utf-8"))
    lines = (folder / "techqa_retrieval_cases.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line]
    benchmark = ROOT / "data/processed/techqa_benchmark_cases.jsonl"
    expected = {c["question_id"]: set(c["expected_document_ids"]) for c in
                (json.loads(x) for x in benchmark.read_text(encoding="utf-8").splitlines() if x)}
    ok = True
    for mode, reported in summary["results"].items():
        group = [r for r in rows if r["mode"] == mode]
        # Recomputed from the retrieved IDs and the benchmark labels, not from saved scores.
        pairs = [(r["retrieved_document_ids_at_10"], expected[r["question_id"]]) for r in group]
        values = {f"recall_at_{k}": sum(recall_at_k(i, e, k) for i, e in pairs) / len(pairs)
                  for k in (5, 10)}
        values["mrr_at_10"] = sum(reciprocal_rank_at_k(i, e) for i, e in pairs) / len(pairs)
        for name, value in values.items():
            match = abs(value - reported[name]) < 1e-9 and len(group) == reported["n"]
            ok &= match
            print(f"{mode:7}{name:14}{value:.4f}  n={len(group)}  {'OK' if match else 'MISMATCH'}")
    return 0 if ok else 1


if __name__ == "__main__":
    default = ROOT / "reports/baseline/k10_2026-12-16"
    raise SystemExit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else default))
