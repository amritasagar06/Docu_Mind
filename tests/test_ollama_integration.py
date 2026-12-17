import os

import pytest

from documind.generation import EvidenceBlock
from documind.llm_run import make_client, run_case


@pytest.mark.skipif(os.getenv("DOCUMIND_OLLAMA") != "1", reason="needs a local Ollama")
def test_real_ollama_round_trip():
    client, digest = make_client("ollama", allow_stub=False, model="qwen2.5:3b",
                                 base_url="http://localhost:11434", timeout=300)
    evidence = [EvidenceBlock(index=1, chunk_id="c1", document_id="d1",
                              text="Restart the server after changing the pool size.")]
    record = run_case("q1", "What must I do after changing the pool size?", evidence,
                      client=client, model="qwen2.5:3b", llm="ollama")
    assert digest and record["error"] is None and record["llm"] == "ollama"
