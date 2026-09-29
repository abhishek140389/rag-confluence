# evals
Scores retrieval and answers. Pure and deterministic: reads contract-defined files and never calls the services themselves.

## Retrieval scoring
- `data/golden.jsonl` (contract `contracts/golden.v1.schema.json`): one question per line, `{id, question, expected_page_ids, notes?}`. Write 30-50 real questions from your own space. Private, gitignored. Format example: `services/evals/golden.example.jsonl`.
- `data/retrieval/results.jsonl` (contract `contracts/retrieval_result.v2.schema.json`): written by `retrieve run`, one line per golden question, `ranked` best first (chunks, pages may repeat), plus `principal_ref` and `snapshot_synced_at` recording which principal and ACL snapshot the run used.
- Metrics: recall@k = share of questions with an expected page in the top k pages; MRR = mean of 1/rank of the first expected page (0 if absent). Ranks are per page: repeated chunks of a page use one rank.

Run (from repo root, DATA_DIR defaults to `data`):
- `uv run --package rag-evals python -m evals check`: golden vs corpus (duplicate ids, expected pages missing from `data/chunks` or with no chunks, invalid answer_golden.jsonl). Exit 1 on problems.
- `uv run --package rag-evals python -m evals score [--k 5] [--min-recall 0.85]`: prints misses and `eval questions=N recall@5=... mrr=... PASS|FAIL`, writes `data/evals/report.json`. Flag ranges: `--k` integer >= 1; `--min-recall`, `--min-answered`, `--min-citation`, `--min-refused` finite, 0 to 1 (else exit 2, nothing written). Exit 0 pass, 1 below threshold, 2 unusable input (missing file, bad line, question without result, result without question, empty golden set).

After every retrieval or chunking change: run `score` and record the recall@5 and MRR before and after the change, so the effect is measured.

## Answer scoring
- `data/answer_golden.jsonl` (contract `contracts/answer_golden.v1.schema.json`): one question per line with expected answerable/unanswerable classification and for answerable questions, the expected page ids and a reference answer. Private, gitignored. Example: `services/evals/answer_golden.example.jsonl`. Needs at least one answerable and one unanswerable question (exit 2 otherwise); keep them roughly balanced. Typically 30 answerable (21 from golden.v1 plus real-world pages), 10 unanswerable (plausible but not in the index).
- `data/answers/results.jsonl` (contract `contracts/answer_response.v1.schema.json`): written by `answer run`, one line per golden question with the model's answer, citations, and refusal status.

Metrics:
- answerable_answered: of answerable questions, share that got an answer instead of a refusal.
- citation_hit: of answered answerable questions, share that cited at least one expected page.
- citation_precision: of answered answerable questions, share of cited pages that were expected (reported, not gated; a model that cites every block it was sent will max this out).
- unanswerable_refused: of unanswerable questions, share that were refused.
- refusal_reasons breakdown: why each refusal happened (weak_retrieval, model_declined, no_citation).

Run (from repo root):
- `uv run --package rag-answer python -m answer run` (reads answer_golden.jsonl, writes answers/results.jsonl; needs the online stack running: `bash scripts/local_stack.sh start`).
- `uv run --package rag-evals python -m evals answer-score [--min-answered 0.85] [--min-citation 0.85] [--min-refused 0.80]`: joins on id, prints metrics and pass/fail, writes `data/evals/answer_report.json`. Exit 0 pass, 1 below a threshold, 2 unusable input.

Test: `cd services/evals && uv run pytest` (both retrieval and answer scoring, no network).

Known gaps: no LLM judge for faithfulness or answer correctness; page-level only (no graded relevance, chunk-level correctness or nDCG); pass marks are plan targets, not tuned.

## Access check (leak eval)
Proves the permissions rule actually holds on a run, for one named principal, without needing a golden file of "who may see what".

- Reads `data/retrieval/results.jsonl` (contract `contracts/retrieval_result.v2.schema.json`, same file `score` reads) and `data/acl/acl.json` (contract `contracts/acl_snapshot.v1.schema.json`). Reuses `rag_common.acl.allowed_pages`, the same rule `retrieve` enforces before ranking, so a leak here and a filter bug there are checked against one rule, not two.
- Checks a results file against the current ACL snapshot for the exact principal and snapshot it was produced with, not any past run: every line must carry the same `principal_ref` and `snapshot_synced_at`, that `principal_ref` must match `--principal`, and that `snapshot_synced_at` must match the snapshot on disk right now. A file from a different principal or an older/newer snapshot is rejected (exit 2) rather than silently graded against the wrong context. So run it right after the matching `retrieve run`.
- Why files, not a live call: `retrieve` already enforces the ACL before and after ranking (`services/retrieve/tests/test_acl.py`); this eval is the independent proof that a results file a retriever wrote does not leak.
- For each ranked page of each question: if the principal cannot read it (denied by the snapshot, or the page is missing from the snapshot entirely), it is a leak. If the principal can read it but `open` (an unauthenticated licensed user) cannot, it counts as `restricted_served`, so a run for a real principal can show "this really did return something only that principal may see" even with no golden file.

Run (from repo root, DATA_DIR defaults to `data`):
- `uv run --package rag-evals python -m evals access-check --principal account:<accountId>` (or `--principal open`). `--results` defaults to `data/retrieval/results.jsonl`; `--acl-max-age-s` defaults to 3600 (matching retrieve's default). Needs `ACL_PSEUDONYM_KEY` set for a non-open principal, same variable `retrieve` uses.
- Prints up to 10 `LEAK <question_id>: page <page_id>` lines, then `eval access principal_ref=<ref> questions=N ranked_pages=N restricted_served=N leaks=N PASS|FAIL`. Never prints or writes the account id: logs and the report carry `principal_ref` (the HMAC pseudonym from `rag_common.acl.principal_ref`), never the raw principal.
- Writes `data/evals/access_report.json`: `{principal_ref, snapshot_synced_at, results_snapshot_synced_at, acl_max_age_s, questions, ranked_pages, restricted_served, leaks, leak_page_ids, leak_items, passed}`.
- Exit 0 zero leaks, 1 leaks found, 2 unusable input (missing `--principal`, bad principal, missing/stale/invalid snapshot, empty results file, duplicate `question_id`, results mixing more than one principal or snapshot, results produced for a different principal than `--principal`, or against a different snapshot than the one on disk). Unusable input never writes a report (and deletes a stale one if present).
