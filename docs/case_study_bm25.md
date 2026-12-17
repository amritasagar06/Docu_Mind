# BM25: old vs current

- Parity: current inverted index gives the same top 10 as exhaustive scoring on 182/182 queries (max score difference about 1e-13).
- Hits@10 over 111 answerable questions: old rank_bm25 75; old IDF with unique query terms 74; current 77.
- Cause of 75 to 77: unique query terms (-1), then the new IDF formula (+3).
- Speed: about 2.4x faster than exhaustive at 133,450 chunks (median, 30 queries, one pass). Preliminary.
- There is no candidate pruning.
