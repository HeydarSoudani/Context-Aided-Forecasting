# Prompts

One folder per LLM step, `system.txt` and `user.txt` in each, added with the stage that uses them. Placeholders are `$name` (`prompts/__init__.py`, `messages(step, **values)`):

| Folder | Stage | Step |
|---|---|---|
| `reference_judge_<dataset>/` | reference | the closed question a dataset's judge asks (never sees y); defined per dataset, none yet |
| `cause_extract/` | causes | the developments that explain y ≠ y_hat, from post-T0 documents |
| `cause_knowable/` | causes | could the development be observed at T0? |
| `relevance_cause/` | relevance | r(d, k), blind |
| `leak_judge/` | filter | does a pre-T0 pooled page reveal the outcome? |
