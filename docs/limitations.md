# Limitations

- `k = 10` was chosen over `k = 20` by comparing on the 182 evaluation questions, so retrieval results on them are not untouched held-out results.
- Subset experiments (~90%) force every evaluation target document into a 1,105-document corpus. They are exploratory only.
- Hybrid vs BM25 at Recall@10 differs on 8 questions (7 wins, 1 loss). The bootstrap interval excludes zero, an exact McNemar test gives p of about 0.07.
- Abstention does not work yet. The RRF score gate cannot fire, and the 10-case model run answered everything.
- The claim verifier is a lexical heuristic and has not been audited.
- Gold labels and scores come from a single reviewer. Blind re-labelling of 12 cases agreed on 9/12 (kappa 0.50), so borderline answerability calls are unstable.
- The assistant used for coding flagged vague key facts, possible missed evidence, uniform scores and challenge-case labels; the reviewer revised them. Challenge labels were revised before the model run, gold scores after it.
- Whether any AI tool drafted labels, key facts, scores or challenge cases is not confirmed.
- One earlier benchmark rerun stopped inside BM25 without an error message. It did not recur; the cause is unknown.
- On the 60 gold dev cases the model answered all 43 labelled as should-refuse. On the 10 challenge cases it answered all 7 such cases.
- The challenge set is small (10 cases) and reported separately.
- Both Day 5 runs record `git_dirty: true`; the challenge run used a runner that was not yet committed.
- Timings from the 60-case run are not usable: two cases took far longer than the rest, probably because the laptop slept.
