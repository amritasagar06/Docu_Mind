import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "run_llm_eval", Path(__file__).resolve().parents[1] / "scripts/run_llm_eval.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)

HEADER = ",".join(runner.CASE_COLUMNS)


def test_valid_case_loads(tmp_path):
    path = tmp_path / "c.csv"
    path.write_text(f"{HEADER}\nCH01,partial,Q?,Passage.,no,\n", encoding="utf-8-sig")
    assert runner.load_cases(path)[0]["case_id"] == "CH01"


@pytest.mark.parametrize("row", ["CH01,partial,,Passage.,no,", "CH01,other,Q?,P.,no,",
                                 "CH01,partial,Q?,P.,maybe,"])
def test_invalid_case_is_rejected(tmp_path, row):
    path = tmp_path / "c.csv"
    path.write_text(f"{HEADER}\n{row}\n", encoding="utf-8-sig")
    with pytest.raises(SystemExit):
        runner.load_cases(path)
