# evals
Scores retrieval and answers. `check`/`score`/`answer-score`/`access-check` are pure and deterministic: they read contract-defined files and never call the services themselves. `judge` (faithfulness) and `correctness` are the exceptions: they call `services/llm`, isolated in `evals/judge.py` so the rest of this module stays that way.

## Retrieval scoring
- `data/golden.jsonl` (contract `contracts/golden.v1.schema.json`): one question per line, `{id, question, expected_page_ids, notes?}`. Write 30-50 real questions from your own space. Current file: 41 lines (`wc -l`, 2026-10-28). Private, gitignored. Format example: `services/evals/golden.example.jsonl`.
- `data/retrieval/results.jsonl` (contract `contracts/retrieval_result.v2.schema.json`): written by `retrieve run`, one line per golden question, `ranked` best first (chunks, pages may repeat), plus `principal_ref` and `snapshot_synced_at` recording which principal and ACL snapshot the run used.
- Metrics: recall@k = share of questions with an expected page in the top k pages; MRR = mean of 1/rank of the first expected page (0 if absent). Ranks are per page: repeated chunks of a page use one rank.

Run (from repo root, DATA_DIR defaults to `data`):
- `uv run --package rag-evals python -m evals check`: golden vs corpus (duplicate ids, expected pages missing from `data/chunks` or with no chunks, invalid answer_golden.jsonl). Exit 1 on problems.
- `uv run --package rag-evals python -m evals score [--k 5] [--min-recall 0.85]`: prints misses and `eval questions=N recall@5=... mrr=... PASS|FAIL`, writes `data/evals/report.json`. Flag ranges: `--k` integer >= 1; `--min-recall`, `--min-answered`, `--min-citation`, `--min-refused` finite, 0 to 1 (else exit 2, nothing written). Exit 0 pass, 1 below threshold, 2 unusable input (missing file, bad line, question without result, result without question, empty golden set).

After every retrieval or chunking change: run `score` and record the recall@5 and MRR before and after the change, so the effect is measured.

## Answer scoring
- `data/answer_golden.jsonl` (contract `contracts/answer_golden.v1.schema.json`): one question per line with expected answerable/unanswerable classification and for answerable questions, the expected page ids and a reference answer. Private, gitignored. Example: `services/evals/answer_golden.example.jsonl`. Needs at least one answerable and one unanswerable question (exit 2 otherwise); keep them roughly balanced. Current file: 50 lines (`wc -l`, 2026-10-28). The first 40 were written by the assistant from the pages; 10 real-style ones were added 2026-09-26 (see plan.md Results). The answerable/unanswerable split is not restated here.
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

Known gaps: the correctness judge is built but its pass mark and judge agreement are unmeasured on a live run; page-level only (no graded relevance, chunk-level correctness or nDCG); pass marks are plan targets, not tuned.

## Faithfulness judge (`evals judge`)
Checks whether an answer only claims things its own cited sources back up -- not correctness against a reference answer (see "Correctness judge" below), and not against everything retrieve returned, only against the blocks the answer actually cited. This matches `answer.v2`'s own prompt rule ("cite every claim with the number of the block it came from"): a claim that is only true because of an uncited block still breaks that promise.

How it works: for each answered (non-refused) result in `data/answers/results.jsonl`, rebuild the numbered source blocks from its citations plus `data/chunks/<page_id>.jsonl` (no contract change: citations already carry `chunk_id` and `title`), send `{sources, question, answer}` to `services/llm` with `purpose=judge`, and ask the model to split the answer into atomic claims and mark each `supported` or not against the sources only. `faithful` = every claim supported. A reply that doesn't parse into that exact shape (see below) fails closed: not faithful, and counted separately in `unparsed` so a judge-format problem is never mistaken for an answer-quality regression. No retry (temperature 0 means a retry repeats the same output).

**Drift guard, run right after `answer run`, nothing else in between.** For every citation of every judged result, `evals judge` checks `data/chunks/<page_id>.jsonl` still has a line with that `chunk_id`, and that its `title` still matches the citation's `title`; either mismatch exits 2 with no report (`re-run answer run`). Residual gap: a chunk whose TEXT changed under the same `chunk_id` and `title` since the answer run is undetected (no mtime check either -- `chunk` rewrites every file on every run regardless of change, so mtime would false-positive constantly). The rule above is the whole mitigation.

Commands (from repo root, needs the online stack: `bash scripts/local_stack.sh start`):
- `uv run --package rag-evals python -m evals judge [--results data/answers/results.jsonl] [--labels PATH] [--limit N] [--min-faithful 0.85] [--min-agreement 0.80]`
- Judges every answered result (`refused == false`), in golden order. `--limit N` judges only the first N eligible (cheap dev iteration): a limited run applies no gate (`passed: null`, `limit: N` in the report, summary ends `DEV (limit N, no gate)`, exit 0 regardless of score).
- Writes `data/evals/judge_report.json`: `prompt_version`, `judge_model_ids`, `answer_model_ids`, `judge_is_answer_model`, `questions_judged`, `faithful_rate`, `claim_support` (supported/total claims pooled), `unparsed`, `unparsed_ids`, `per_question` (`{id, answerable, faithful, parsed, claims, supported, answer_sha256, unsupported}`), `agreement` (null unless `--labels` given), `thresholds`, `failed`, `passed`, `limit`, `usage`.
- stdout: up to 10 `UNFAITHFUL <id>: <n> of <n> claims unsupported` / `UNPARSED <id>` lines, then `judge-eval judged=N faithful=... claim_support=... unparsed=K agreement=...|- judge_model=<id> same_as_answer=<bool> PASS|FAIL <...>|DEV (limit N, no gate)`.
- Exit codes: 0 pass (or a `--limit` dev run), 1 below a bar (non-limited run only), 2 unusable input (missing/empty golden or results, a citation drift guard, no eligible results) or an upstream `services/llm` failure (aborts the whole run, deletes any existing report).
- Bars: `MIN_FAITHFUL = 0.85`, `MIN_AGREEMENT = 0.80` (only gates when `--labels` is given), both set before any real measurement, same as the other thresholds. A bar changes only with a stated reason recorded in `plan.md` "Results", never silently after seeing a score.
- Same-family limitation: `services/llm`'s judge model defaults to the answer model (Sonnet is gated on this AWS account), so the judge often grades its own model family. `judge_is_answer_model` records this on every run so the report is never read as an independent second opinion when it isn't one.

### Judge-agreement check (owner workflow)
Proves the judge itself is trustworthy by comparing it to a human on a handful of answers, including deliberately seeded unfaithful ones (an all-faithful sample can't show the judge catching anything). One-time-per-cycle steps:
1. `evals judge` once, ungated, on a real `answers/results.jsonl`.
2. Copy that results file. Hand-edit at least 3 of its answers to insert an invented unsupported claim (keep the `[n]` markers).
3. Re-run `evals judge --results <copy>` to get each edited answer's fresh `answer_sha256`.
4. Hand-label at least 10 ids (a mix of edited and unedited) into `data/judge_labels.jsonl` (contract `contracts/judge_label.v1.schema.json`, private, gitignored): `{id, answer_sha256, faithful, notes?}`. `answer_sha256` must be the hash from step 3 -- a label pins one specific answer text, and a stale hash (the answer text changed since) is skipped, never scored, and counted in `stale_labels`.
5. `evals judge --results <copy> --labels data/judge_labels.jsonl [--min-agreement 0.80]`.

`agreement` report block: `{labelled, stale_labels, agree, agreement, judge_yes_human_no, judge_no_human_yes}`. Gate: `agreement >= --min-agreement AND judge_yes_human_no == 0` (a judge that calls an unfaithful answer faithful is the dangerous direction -- one such case fails the gate even if the aggregate `agreement` number would pass). A label id not present in the judged run's `per_question` is a usage error, not a stale label: exit 2.

Test: `cd services/evals && uv run pytest` (fully offline, mocked `complete`). One opt-in live test makes a real Bedrock call through a running `services/llm`: `uv run pytest -m live`, skipped by default.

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

## Correctness judge (`evals correctness`)
Checks whether an answer says what the golden `reference_answer` says. Faithfulness asks "is every claim backed by the cited sources"; correctness asks "does the answer contain the right facts". An answer can be faithful and still wrong or incomplete, so both are needed.

How it works: for each answerable, non-refused result, send `{question, reference, answer}` to `services/llm` with `purpose=judge`. The model only lists the reference's atomic facts, marks each `covered` or not, and sets one `contradicts` flag. The script decides the verdict, not the model: `incorrect` if `contradicts` or no fact is covered, `correct` if every fact is covered, else `partial`. Three levels because "right but missing a step" is a different failure from "wrong". `[n]` citation markers are ignored, and extra correct detail is not penalized. A reply that does not parse into the exact shape (facts non-empty, real bools) fails closed: verdict `incorrect`, `parsed: false`, counted in `unparsed` and `unparsed_ids`, no retry.

**No sources, no drift guard.** The judge never sees the retrieved blocks, so there is no chunk loading and no drift gap: only the question, reference and answer reach the model (each with data-wrapper tags neutralized, including `</reference>`).

**Refusals.** Unanswerable questions are excluded. A refused answerable question is not sent to the judge (`answer-score` already gates answerable-answered), but it is reported deterministically: `refused_answerable`, `refused_answerable_ids`, and the ungated `correct_of_answerable` = correct / (judged + refused answerable) = correct / all answerable on a full run (on a `--limit` run the denominator is the judged N plus refused answerable, so it stays a dev number), so a model that refuses its way to a high `correct_rate` is visible. Nothing eligible exits 2 (`no answered answerable results to judge`).

- `uv run --package rag-evals python -m evals correctness [--results data/answers/results.jsonl] [--labels data/correctness_labels.jsonl] [--limit N] [--min-correct 0.70] [--min-agreement 0.80]`
- `--limit N` judges the first N eligible: no gate (`passed: null`, summary ends `DEV (limit N, no gate)`, exit 0).
- Writes `data/evals/correctness_report.json`: `prompt_version`, `judge_model_ids`, `answer_model_ids`, `judge_is_answer_model`, `questions_judged`, `correct_rate`, `partial_rate`, `incorrect_rate`, `fact_coverage` (covered/total facts pooled), `contradictions`, `unparsed`, `unparsed_ids`, `refused_answerable`, `refused_answerable_ids`, `correct_of_answerable`, `per_question` (`{id, verdict, parsed, facts, covered, contradicts, answer_sha256, missing}`) (`missing` holds the judge's paraphrases of reference-answer facts, lives only in gitignored `data/`, and never reaches traces), `agreement` (null without `--labels`), `thresholds`, `failed`, `passed`, `limit`, `usage`. An upstream error exits 2 and deletes the report.
- stdout: up to 10 `INCORRECT <id>` / `PARTIAL <id>: k of n facts missing` / `UNPARSED <id>` lines, then `correctness-eval judged=N correct=... partial=... fact_coverage=... unparsed=K refused_answerable=R agreement=...|- judge_model=<id> same_as_answer=<bool> PASS|FAIL <...>|DEV (...)`.
- Bar: `MIN_CORRECT = 0.70`, chosen before any score. It is lower than the 0.85 faithful bar because the per-question test is stricter (every reference fact covered and no contradiction). Changes only with a reason recorded in `plan.md` "Results".
- Labels: `data/correctness_labels.jsonl`, contract `contracts/correctness_label.v1.schema.json`, `{id, answer_sha256, verdict (correct|partial|incorrect), notes?}`, same stale-hash rule as the faithfulness labels. `agreement` block: `{labelled, stale_labels, agree, agreement, judge_over_human, judge_under_human}` on the order incorrect < partial < correct. Gate: `agreement >= --min-agreement AND judge_over_human == 0` (a judge more generous than the human is the dangerous direction), and at least one non-stale label.
- Same-family limitation as the faithfulness judge: `judge_is_answer_model` is recorded on every run.
