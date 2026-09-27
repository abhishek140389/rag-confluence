# refresh

The worker that keeps the index fresh: schedules `ingest`, `parse`, `extract`, `chunk` and `embed`
through their public CLIs (never their internals), keeps `data/refresh/state.json` (internal, not a
contract), and serves `index_status.v1` (contract in `contracts/index_status.v1.schema.json`). It is
the only server that reads `CONFLUENCE_*` (B1 allowlist, `scripts/local_stack.sh`): the token stays
out of retrieve, llm, answer and chat-ui.

## Jobs
| Job | Stages | When |
|---|---|---|
| acl | `ingest acl` | first on start (before anything else); every `REFRESH_ACL_INTERVAL_S` (300); drift-triggered |
| delta | `ingest delta` -> (skip downstream if quiet-clean, see below) -> parse -> extract -> chunk -> `embed` -> `ingest acl` | every `REFRESH_DELTA_INTERVAL_S` (300), offset `REFRESH_DELTA_OFFSET_S` (150); pending_delta (drift)-triggered |
| reindex | `ingest pages ...` -> parse -> extract -> chunk -> `embed` -> `ingest acl` | spool (`data/refresh/requests/`) polled every 5s (fixed). Never skipped. |
| reconcile | `ingest acl` -> `ingest full [--allow-mass-delete]` -> parse -> extract -> chunk -> `embed --verify` | `REFRESH_RECONCILE_AT` (03:00 local), plus catch-up if `reconciled_at` is missing or older than 86400s (fixed). A failed reconcile is never retried until the next scheduled time or a worker restart. |
| rebuild | `ingest acl` -> `ingest full` -> parse -> extract -> chunk -> `embed --rebuild --yes-drop-table` | human only (`refresh rebuild --yes-drop-table`) |

A job stops at its first failing stage; the "advancing" fields (`jobs.*.last_ok_at`,
`content_watermark`, `reconciled_at`, `counts`, `lag`) only change after a job fully succeeds.
"Bookkeeping" fields (`last_run_at`, `consecutive_failures`, `last_failure`, `backoff`,
`auth_failed_since`, `current`, `dirty`, `reindex_pending`) change on every run. A stage that exits 0
without a valid, matching `stage_report.v1` counts as a failure too (`report_missing`/
`report_invalid`; parse/extract/chunk have no report at all, so exit 0 alone is ok for them).
`acl_synced_at` is never cached: it is re-read fresh from `data/acl/acl.json` on every status write.

### Dirty flag (exact rules)
`data/refresh/state.json`'s `dirty` is set to `true` (persisted immediately, before the child is
spawned) the moment a job is about to run `ingest delta`, `ingest pages` or `ingest full` (any
content-changing ingest mode), not merely "before the first downstream stage": so a
rate-limited-mid-run ingest that already wrote raw files still leaves `dirty=true`. It is cleared
only right after `embed` exits 0 with a valid `ok` report in the *same* job; a later failure of that
job's closing `ingest acl` does not re-set it. A quiet, clean delta (the `ingest delta` report says
`changed=false`, **and** `dirty` was already `false` before this ingest call, not just "this call
said unchanged") skips parse through the closing acl entirely (`refresh.skip reason=unchanged
job=delta`), and the job still counts as a success. `ingest acl` (run as its own job) never touches
`dirty` at all.

### Env allowlist per child (never the worker's own environ passed through)
Each stage child gets a from-scratch environment: `CHILD_BASE` (base keys, `scripts/local_stack.sh`'s
own `BASE_KEYS` minus `UV_PROJECT_ENVIRONMENT`) plus that stage's own list
(`services/refresh/src/refresh/__init__.py` `CHILD_KEYS`). `ingest` is the only child that sees
`CONFLUENCE_*`; `embed` is the only one that sees the local-model `MODEL_KEYS`/`DATABASE_URL`.
`RAG_CONTRACTS_DIR` is forwarded to every child. `VIRTUAL_ENV` and `UV_PROJECT_ENVIRONMENT` are
always actively stripped from every child, even if somehow set in the worker's own process env.
`DATA_DIR` is always injected as the worker's own resolved absolute value, overriding whatever the
worker's own env happens to hold. The worker never forwards `INGEST_ALLOW_*`-style overrides or
`EMBED_ALLOW_EMPTY`: the mass-delete override reaches ingest only through
`refresh run-once --job reconcile --allow-mass-delete`.

## Locking
`fcntl.flock(LOCK_EX|LOCK_NB)` on `$DATA_DIR/refresh/.lock`, opened `O_RDWR|O_CREAT|O_CLOEXEC, 0o600`.
The lock is acquired **per job** (at job start) and released at job end, not held for the worker's
whole lifetime, so `run-once` can always run between two scheduler ticks. The lock fd is passed to
every stage child (`Popen(..., pass_fds=(fd,))`) and released only by closing it, after the child has
been reaped (never `fcntl.flock(fd, LOCK_UN)`: that would release it for the child sharing the fd
too). If the worker process dies mid-stage, the running child still holds the fd open, so a second
worker cannot start a conflicting job until that child exits. `run-once`, `reindex --inline` and
`rebuild` all take the same lock, so a scenario run against its own `DATA_DIR` never collides with
the live worker, and two invocations against the same `DATA_DIR` never race (the loser logs
`refresh.skip reason=locked`).

## CLI
- `refresh serve [--port N]` (default 8005): runs the scheduler forever. The HTTP server binds and
  `GET /health` answers immediately on the main thread; the scheduler thread's first action is the
  `acl` job. `GET /status` returns `index_status.v1`.
- `refresh run-once --job acl|delta|reconcile [--allow-mass-delete]`: runs one job to completion (or
  first failure) and exits. `reindex` and `rebuild` are their own separate subcommands (below), not
  reachable through `run-once --job`, so `rebuild`'s table-drop can never happen without the
  `--yes-drop-table` confirmation `refresh rebuild` requires. `--allow-mass-delete` is refused
  (exit 2) unless `--job reconcile`. `run-once`/`reindex --inline`/`rebuild` all ignore the
  auth_failed/backoff latch (explicit operator intent), but still update the backoff state from
  their own outcome afterward.
- `refresh reindex --page ID [--page ID ...] | --space ID [--wait] [--inline]`: writes a request into
  the spool (`data/refresh/requests/<time_ns>-<pid>-<6hex>.json`), no lock needed. The worker
  coalesces all pending requests into one job per poll (a `space` request wins outright; otherwise
  the sorted union of ids, capped at 100). `--wait` polls `requests/done/<request_id>.json` every 1s
  up to 3600s (exit 0 ok, 1 failed/timeout, 3 auth_failed). `--inline` runs the same job synchronously
  under the lock, no spool file at all.
- `refresh status [--pages | --json | --slo --days N]` (mutually exclusive): exit 0 ok, 1
  stale/failing/SLO-fail, 3 `auth_failed`. `--pages` lists Confluence version, indexed version and
  open/restricted/absent per page id (ids only), unioned from the acl snapshot and `data/chunks/*.jsonl`.
  `--slo` reads `data/refresh/history.jsonl` and prints
  `eval freshness p50_s= p95_s= max_s= pages=N PASS|FAIL|NODATA` (`NODATA`, exit 0, when there is no
  history in the window yet).
- `refresh rebuild --yes-drop-table`: runs reconcile with `embed --rebuild --yes-drop-table`, then
  prints "restart retrieve". Refused (exit 2, nothing dropped) without `--yes-drop-table`.

Every command except `status` refuses to start (exit 2) unless `CONFLUENCE_SPACE_ID` is set to a
numeric id.

## Recovery (auth_failed or a stale/missing ACL snapshot)
1. `refresh status` (exit 3 means `auth_failed`; shows `acl_synced_at` and `jobs.*.last_failure`).
2. Fix the cause. For `auth_failed`: rotate `CONFLUENCE_API_TOKEN` in `.env` and restart the stack
   (the worker's very first lock acquisition after boot unconditionally clears `auth_failed_since`
   and both backoff families, on the assumption the operator just fixed the underlying problem).
3. `refresh run-once --job acl`.
4. The next retrieve request reloads the snapshot by mtime; retrieve needs no restart.

## Boundary
Never imports `ingest`, `parse`, `extract`, `rag_chunk`, `embed`, `rag_store` or `retrieve`, and never
reads their internal files (`_state.json`, `_crawl.json`, `_drift.json`, the embed manifest,
`_failed.jsonl`) or talks to Postgres directly. Reads only the `stage_report.v1` files it asked for
(`data/refresh/runs/<run_id>/<NN>-<stage>-<mode>.json`, `NN` = `01`, `02`, ... per job: delta and
reconcile/rebuild run `ingest` twice in one job), `data/acl/acl.json`, and `data/chunks/*.jsonl` file
names (for `status --pages`). `index_status.v1` counts come only from `stage_report.v1.counts`.

## Known limits
- The scheduler loop (`serve`)'s real-time behaviour (ticking, `/health` before the startup acl job,
  SIGTERM killing the currently running stage's process group) is exercised by a small number of
  subprocess-level gate tests, not the full matrix; most correctness (job order, dirty flag,
  classify(), backoff, env allowlist, `derive_state()`, the scheduler's pure `due_jobs()` decision) is
  covered by fast, in-process tests against a fake `uv` on `PATH` (`tests/fake_uv.py`).
- `refresh.skip reason=backoff|auth_failed job=` is logged once per continuous blocked period by a
  simple in-process flag inside the scheduler loop; it is not itself persisted, so a worker restart
  during a blocked period logs it again on the first tick after restart.
