"""Fix the case IDs for tuning (development split) and held-out reporting (evaluation split)."""
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "data/processed/techqa_benchmark_cases.jsonl"
OUT = ROOT / "data/splits"


def build(rows: list[dict], seed: int = 42, gold: int = 30, smoke: int = 12) -> dict[str, list[str]]:
    rng = random.Random(seed)
    dev_ids: list[str] = []
    smoke_ids: list[str] = []
    for flag in (True, False):
        pool = sorted(r["question_id"] for r in rows
                      if r["local_split"] == "development" and r["is_answerable"] is flag)
        picked = rng.sample(pool, gold)
        dev_ids += picked
        smoke_ids += picked[:smoke]
    heldout = sorted(r["question_id"] for r in rows if r["local_split"] == "evaluation")
    return {"gold_dev_ids": sorted(dev_ids), "smoke_ids": sorted(smoke_ids), "heldout_ids": heldout}


def main() -> None:
    rows = [json.loads(line) for line in BENCHMARK.read_text(encoding="utf-8").splitlines() if line]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, ids in build(rows).items():
        (OUT / f"{name}.json").write_text(json.dumps(ids, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(name, len(ids))


if __name__ == "__main__":
    main()
