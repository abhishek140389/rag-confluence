# evals
Scores retrieval and answers. Pure and deterministic: reads contract-defined files and never calls the services themselves.

## Retrieval scoring
- `data/golden.jsonl` (contract `contracts/golden.v1.schema.json`): one question per line, `{id, question, expected_page_ids, notes?}`. Write 30-50 real questions from your own space. Private, gitignored. Format example: `services/evals/golden.example.jsonl`.
- `data/retrieval/results.jsonl` (contract `contracts/retrieval_result.v1.schema.json`): written by `retrieve run`, one line per golden question, `ranked` best first (chunks, pages may repeat).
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
