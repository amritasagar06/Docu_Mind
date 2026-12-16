# Review rubric

Fill `should_answer` (yes/no) and `key_facts` in labels.csv BEFORE opening any model output.

- correctness_0_2: 0 materially wrong, 1 partial, 2 correct
- support_0_2: 0 unsupported, 1 partial, 2 all claims supported by the evidence
- citation_quality_0_2: 0 missing or invalid, 1 weakly mapped, 2 directly supports
- decision_ok: yes/no, did it answer or abstain as your label says
- error_tags: hallucination, retrieval_miss, partial_evidence, citation_mismatch, malformed_output, over_abstention
- For abstentions, leave the three 0-2 columns blank.

Challenge cases (10, written by you) are separate: 5 partially supported, 5 ambiguous.
After 48 hours, re-label 12 of the 60 without looking at the first labels and record agreement.
