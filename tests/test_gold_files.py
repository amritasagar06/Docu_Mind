import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT / "data/review" / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def test_gold_dev_is_complete():
    rows = read("gold_dev.csv")
    ids = json.loads((ROOT / "data/splits/gold_dev_ids.json").read_text(encoding="utf-8"))
    assert [r["question_id"] for r in rows] == ids
    for row in rows:
        assert row["should_answer"] in ("yes", "no")
        assert bool(row["key_facts"].strip()) == (row["should_answer"] == "yes")
        assert row["decision_ok"] in ("yes", "no")
        assert all(row[k] in ("0", "1", "2", "") for k in
                   ("correctness_0_2", "support_0_2", "citation_quality_0_2"))


def test_challenge_scores_match_cases():
    assert [r["case_id"] for r in read("gold_challenge.csv")] == [
        r["case_id"] for r in read("gold_challenge_scores.csv")]
