# Prompts

One folder per LLM step, `system.txt` and `user.txt` in each, added with the stage that uses them:

| Folder | Stage | Step |
|---|---|---|
| `reference_extract/` | reference | quote the expectation y_hat from a pre-T1 document |
| `reference_verify/` | reference | check that the quote states the value (no access to y) |
| `leakage_judge/` | corpus | score a pre-T0 page 0–4 for outcome or cause disclosure |
| `cause_extract/` | causes | the developments that explain y ≠ y_hat, from post-T0 documents |
| `cause_knowable/` | causes | could the development be observed at T0? |
| `relevance_cause/` | relevance | r(d, k), blind |
| `relevance_question/` | relevance | Task 1: does d help predict y? |
