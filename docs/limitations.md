# Limitations

- `k = 10` was chosen over `k = 20` by comparing on the 182 evaluation questions, so retrieval results on them are not untouched held-out results.
- Subset experiments (~90%) force every evaluation target document into a 1,105-document corpus. They are exploratory only.
- Hybrid vs BM25 at Recall@10 differs on 8 questions (7 wins, 1 loss). The bootstrap interval excludes zero, an exact McNemar test gives p of about 0.07.
- Abstention does not work yet. The RRF score gate cannot fire, and the 10-case model run answered everything.
- The claim verifier is a lexical heuristic and has not been audited.
- Gold labels will come from a single reviewer.
- One earlier benchmark rerun stopped inside BM25 without an error message. It did not recur; the cause is unknown.
