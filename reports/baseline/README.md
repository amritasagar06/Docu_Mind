# Retrieval baseline (k=10)
- Run: 2026-12-16, code commit 1ff9a51
- Dataset: nvidia/TechQA-RAG-Eval @ 0b5bbc84b7f07d6d09d063130e90b716d8d4a32a
- Benchmark SHA-256: 0b6fd1f6512ec4bb899375efa8b8a8de871e129a0477eda093032526c28c51a2
- Split: local evaluation, seed 42; 111 answerable scored, 71 unanswerable excluded
- Chunking: fixed 1000/150; embedder all-MiniLM-L6-v2 @ 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
- dense_k=10, sparse_k=10, RRF=60, BM25 k1=1.5 b=0.75
- Recall@K is a hit rate (one expected document per question)
- Limitation: k=10 vs 20 was compared on these evaluation questions
- k=20 results in reports/historical are kept for reference, not headline numbers
