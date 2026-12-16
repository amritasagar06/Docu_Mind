# Evaluation definitions

- **Unit:** documents. Retrieved chunks are mapped to their document ID.
- **Recall@K:** share of a question's expected documents found in the top K chunks, averaged over questions. Every TechQA answerable question has one expected document, so here it is a hit rate. It is not answer accuracy.
- **MRR@10:** mean of 1/rank of the first chunk from the expected document; 0 if absent from the top 10.
- **Scope:** 111 answerable evaluation questions. The 71 unanswerable ones have no expected document and are excluded.
- **Latency:** wall time of one retrieval call, warm, on a local CPU. It excludes model and index loading and generation.
- **Splits:** `data/splits/gold_dev_ids.json` (30 answerable, 30 unanswerable, from the 728 development cases) is for tuning. `smoke_ids.json` is 12 + 12 of those. `heldout_ids.json` (182) is for final reporting only.
- **Candidate depth:** `dense_k = sparse_k = 10`, returned top 10, RRF constant 60.
