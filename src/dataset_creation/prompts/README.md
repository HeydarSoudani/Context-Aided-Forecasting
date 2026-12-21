# Prompts

One folder per LLM step, `system.txt` and `user.txt` in each, added with the stage that uses them. Placeholders are `$name` (`prompts/__init__.py`, `messages(step, **values)`):

| Folder | Stage | Step |
|---|---|---|
| `reference_extract/` | reference | quote the expectation y_hat from a pre-T1 document |
| `reference_verify/` | reference | check that the quote states the value, as an expectation, about this question (no access to y) |
| `reference_same_entity/` | reference | whether y and y_hat name the same entity (entity answers only; the one call that sees y) |
| `cause_extract/` | causes | the developments that explain y ≠ y_hat, from post-T0 documents |
| `cause_knowable/` | causes | could the development be observed at T0? |
| `relevance_cause/` | relevance | r(d, k), blind |
| `leak_judge/` | filter | does a pre-T0 pooled page reveal the outcome? |
