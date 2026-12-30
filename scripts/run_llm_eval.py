"""Retrieve evidence for fixed case IDs, then either write a labelling sheet or run Ollama."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from documind.generation import EvidenceBlock  # noqa: E402
from documind.llm_run import build_manifest, make_client, run_case, run_row  # noqa: E402

BENCHMARK = ROOT / "data/processed/techqa_benchmark_cases.jsonl"
INDEX_DIR = ROOT / "data/indexes/techqa"


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


CASE_COLUMNS = ("case_id", "category", "question", "passage", "should_answer", "key_facts")


def load_cases(path: Path) -> list[dict]:
    """Read hand-written cases; stop on any blank or invalid field."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not set(CASE_COLUMNS) <= set(rows[0]):
        raise SystemExit(f"{path} needs the columns: {', '.join(CASE_COLUMNS)}")
    problems, seen = [], set()
    for line, row in enumerate(rows, start=2):
        case = {k: (row[k] or "").strip() for k in CASE_COLUMNS}
        row.update(case)
        if not (case["case_id"] and case["question"] and case["passage"]):
            problems.append(f"row {line}: case_id, question and passage are required")
        if case["case_id"] in seen:
            problems.append(f"row {line}: duplicate case_id")
        seen.add(case["case_id"])
        if case["category"] not in ("partial", "ambiguous"):
            problems.append(f"row {line}: category must be partial or ambiguous")
        if case["should_answer"] not in ("yes", "no"):
            problems.append(f"row {line}: should_answer must be yes or no")
    if problems:
        raise SystemExit("\n".join(problems))
    return rows


def run_cases(path: Path, out: Path, *, client, digest, model: str, llm: str,
              timeout: float) -> int:
    """Run hand-written passages without retrieval. Labels never reach the prompt."""
    cases = load_cases(path)
    out.mkdir(parents=True)
    manifest = build_manifest(root=ROOT, llm=llm, model=model, digest=digest,
                              dataset_revision="hand-authored",
                              settings={"timeout": timeout, "cases_file": path.name,
                                        "cases_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    records = []
    with (out / "cases.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for number, case in enumerate(cases, start=1):
            qid = case["case_id"]
            evidence = [EvidenceBlock(index=1, chunk_id=f"{qid}-p1", document_id=qid,
                                      text=case["passage"])]
            record = run_case(qid, case["question"], evidence, client=client, model=model, llm=llm)
            records.append(record)
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            print(f"{number}/{len(cases)} {qid} {record['seconds']}s "
                  f"{record['error'] or ('abstained' if record['abstained'] else 'answered')}", flush=True)
    manifest["ended_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["status"] = "complete"
    pairs = [(c, r) for c, r in zip(cases, records) if not r["error"]]
    tally = {"cases": len(records), "errors": len(records) - len(pairs)}
    for name in ("partial", "ambiguous"):
        group = [(c, r) for c, r in pairs if c["category"] == name]
        tally[name] = {
            "completed": len(group),
            "answered_but_should_not": sum(c["should_answer"] == "no" and not r["abstained"]
                                           for c, r in group),
            "abstained_but_should_not": sum(c["should_answer"] == "yes" and r["abstained"]
                                            for c, r in group),
        }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out / "tally.json").write_text(json.dumps(tally, indent=2) + "\n", encoding="utf-8")
    write_csv(out / "review.csv", [{
        **{k: c[k] for k in CASE_COLUMNS},
        "answer": r.get("answer", r["error"]), "abstained": r.get("abstained"),
        "citations": r.get("citations"),
        "correctness_0_2": "", "support_0_2": "", "citation_quality_0_2": "",
        "decision_ok": "", "error_tags": "",
    } for c, r in zip(cases, records)])
    print(json.dumps(tally, indent=2))
    return 1 if tally["errors"] else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ids", type=Path, help="benchmark question IDs (JSON)")
    source.add_argument("--cases-file", type=Path, help="hand-written cases (CSV)")
    parser.add_argument("--name", required=True, help="new folder under reports/")
    parser.add_argument("--retrieve-only", action="store_true", help="write the labelling sheet")
    parser.add_argument("--llm", default="ollama", choices=("ollama", "stub"))
    parser.add_argument("--allow-stub", action="store_true")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()

    if args.cases_file and args.retrieve_only:
        parser.error("--retrieve-only works with --ids only")

    out = ROOT / "reports" / args.name
    if out.exists():
        raise SystemExit(f"{out} already exists; choose a new --name so nothing is overwritten")
    if args.cases_file:
        load_cases(args.cases_file)  # fail before contacting the model
        client, digest = make_client(args.llm, allow_stub=args.allow_stub, model=args.model,
                                     base_url=args.ollama_url, timeout=args.timeout)
        return run_cases(args.cases_file, out, client=client, digest=digest, model=args.model,
                         llm=args.llm, timeout=args.timeout)
    ids = json.loads(args.ids.read_text(encoding="utf-8"))
    rows = {r["question_id"]: r for r in
            (json.loads(x) for x in BENCHMARK.read_text(encoding="utf-8").splitlines() if x)}
    missing = [i for i in ids if i not in rows]
    if missing:
        raise SystemExit(f"Unknown question IDs: {missing[:5]}")
    client = digest = None
    if not args.retrieve_only:  # check the model before the slow index load
        client, digest = make_client(args.llm, allow_stub=args.allow_stub, model=args.model,
                                     base_url=args.ollama_url, timeout=args.timeout)

    from documind.embeddings.sentence_transformers import SentenceTransformerEmbedder
    from documind.retrieval import LocalIndexManager

    manager = LocalIndexManager(INDEX_DIR, SentenceTransformerEmbedder(device="cpu"),
                                collection_name="techqa_chunks", rrf_constant=60)
    evidence, found = {}, {}
    for qid in ids:
        hits = manager.search(rows[qid]["question"], mode="hybrid", top_k=5,
                              dense_k=10, sparse_k=10)
        found[qid] = hits
        evidence[qid] = [EvidenceBlock(index=n, chunk_id=h.chunk.chunk_id,
                                       document_id=h.chunk.document_id, text=h.chunk.text)
                         for n, h in enumerate(hits, start=1)]
    out.mkdir(parents=True)

    if args.retrieve_only:
        write_csv(out / "labels.csv", [{
            "question_id": q, "question": rows[q]["question"],
            "evidence": "\n\n".join(f"[{b.index}] {b.text}" for b in evidence[q]),
            "should_answer": "", "key_facts": "",
        } for q in ids])
        print(f"Label sheet: {out / 'labels.csv'}")
        return 0

    revision = rows[ids[0]]["dataset_revision"]
    manifest = build_manifest(root=ROOT, llm=args.llm, model=args.model, digest=digest,
                              dataset_revision=revision,
                              settings={"top_k": 5, "dense_k": 10, "sparse_k": 10, "rrf": 60,
                                        "timeout": args.timeout, "ids_file": args.ids.name})
    records = []
    manifest["status"] = "running"
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    with (out / "cases.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for number, qid in enumerate(ids, start=1):
            record = run_row(rows[qid], found[qid], client=client, model=args.model, llm=args.llm)
            records.append(record)
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            print(f"{number}/{len(ids)} {qid} {record['seconds']}s "
                  f"{record['error'] or ('abstained' if record['abstained'] else 'answered')}", flush=True)
    manifest["ended_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["status"] = "complete"
    ok = [r for r in records if not r["error"]]
    answerable = {q: rows[q]["is_answerable"] for q in ids}
    tally = {
        "cases": len(records), "errors": len(records) - len(ok),
        "malformed_output": sum(r["abstention_reason"] == "malformed_model_output" for r in ok),
        "missing_citations": sum(r["abstention_reason"] == "missing_valid_citations" for r in ok),
        "answered_unanswerable": sum(not r["abstained"] and not answerable[r["question_id"]] for r in ok),
        "unanswerable_completed": sum(not answerable[r["question_id"]] for r in ok),
        "abstained_answerable": sum(r["abstained"] and answerable[r["question_id"]] for r in ok),
        "answerable_completed": sum(answerable[r["question_id"]] for r in ok),
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out / "tally.json").write_text(json.dumps(tally, indent=2) + "\n", encoding="utf-8")
    write_csv(out / "review.csv", [{
        "question_id": r["question_id"], "answer": r.get("answer", r["error"]),
        "abstained": r.get("abstained"), "citations": r.get("citations"),
        "correctness_0_2": "", "support_0_2": "", "citation_quality_0_2": "",
        "decision_ok": "", "error_tags": "",
    } for r in records])
    print(json.dumps(tally, indent=2))
    return 1 if tally["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())