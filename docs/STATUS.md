# Status (2026-12-16)

| Component | Label |
|---|---|
| Dense, BM25, hybrid retrieval | verified (saved per-question outputs, `reports/baseline/`) |
| BM25 parity with exhaustive scoring | verified on a fixture corpus; full corpus needs-verification |
| Old vs current BM25 difference | needs-verification (`scripts/bm25_compare.py`) |
| Dataset counts and hashes | verified |
| Ollama generation and citations | implemented-not-validated |
| Abstention | implemented, failing |
| Gold set | in-progress (labels not written) |
| FastAPI, Streamlit, SQLite, Docker | planned |

BM25 has no candidate pruning: it scores every posting of each query term.

Open: README still says `rank-bm25` and links a removed `PROJECT_GUIDE.md`.

Layout: existing modules stay where they are. New code: `metrics.py`, `llm_run.py`.
