"""services/refresh: the one process that schedules ingest/parse/extract/chunk/embed through their
public CLIs, keeps data/refresh/state.json, and serves index_status.v1. Never imports ingest, parse,
extract, rag_chunk, embed, rag_store or retrieve, and never reads their internal files
(_state.json, _crawl.json, _drift.json, the embed manifest, _failed.jsonl); it only reads
stage_report.v1 files it asked for, data/acl/acl.json, and data/chunks/*.jsonl file names.

Frozen CLI surface (contracts/stage_report.v1 description; do not change without a contract bump):
  ingest full|acl|delta|pages --report PATH [--allow-mass-delete] [--id ID ...|--space ID]
  embed --report PATH [--verify] [--rebuild --yes-drop-table]
  parse / extract / rag_chunk: no flags, exit code only, no report.
Exit codes shared by every stage CLI: 0 ok, 1 failed, 2 usage/config error, 3 auth_failed.
"""
import os
from pathlib import Path

EXIT_OK, EXIT_FAILED, EXIT_CONFIG, EXIT_AUTH = 0, 1, 2, 3

# Base env every child may see, if set: scripts/local_stack.sh's BASE_KEYS minus UV_PROJECT_ENVIRONMENT
# (ruling 5). Architect-literal name: CHILD_BASE.
CHILD_BASE = (
    "PATH HOME USER LOGNAME SHELL TMPDIR LANG LC_ALL LC_CTYPE TERM UV_CACHE_DIR UV_PYTHON "
    "XDG_CACHE_HOME XDG_DATA_HOME XDG_CONFIG_HOME UV_PYTHON_INSTALL_DIR UV_INDEX_URL "
    "UV_EXTRA_INDEX_URL UV_NATIVE_TLS UV_OFFLINE SSL_CERT_FILE REQUESTS_CA_BUNDLE "
    "HTTPS_PROXY HTTP_PROXY NO_PROXY https_proxy http_proxy no_proxy"
).split()
BASE_KEYS = CHILD_BASE  # kept as an alias: some modules/tests refer to it by this name

# Local embedding model env, literal list, never a glob, never HF_TOKEN (ruling 3).
MODEL_KEYS = (
    "HF_HOME HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_HUB_CACHE SENTENCE_TRANSFORMERS_HOME "
    "TRANSFORMERS_CACHE TOKENIZERS_PARALLELISM PYTORCH_ENABLE_MPS_FALLBACK"
).split()

# B1 allowlist: the refresh worker's own env (what it reads from os.environ). No LANGSMITH_*, no
# AWS_*, no INGEST_ALLOW_PERSONAL_SPACE (removed entirely, ruling 2), no EMBED_ALLOW_EMPTY.
# Must be a superset of every per-stage CHILD_KEYS entry (worker_env() is what build_child_env()
# further filters per stage): MODEL_KEYS is included here so embed's child actually receives
# HF_HOME/HF_HUB_OFFLINE/etc when set in the worker's own env, not just when hand-built in a test.
WORKER_KEYS = (
    "CONFLUENCE_BASE_URL CONFLUENCE_EMAIL CONFLUENCE_API_TOKEN CONFLUENCE_SPACE_ID DATA_DIR DATABASE_URL "
    "INGEST_DELTA_OVERLAP_S RAG_CONTRACTS_DIR RAG_ROOT"
).split() + MODEL_KEYS
WORKER_PREFIXES = ("REFRESH_",)

# B1 allowlist: per-stage child env keys, besides CHILD_BASE. RAG_CONTRACTS_DIR forwarded to every
# child (ruling 4). Never EMBED_ALLOW_EMPTY or any INGEST_ALLOW_*-style override: the worker never
# forwards those from its own env.
CHILD_KEYS = {
    "ingest": "CONFLUENCE_BASE_URL CONFLUENCE_EMAIL CONFLUENCE_API_TOKEN CONFLUENCE_SPACE_ID "
              "DATA_DIR INGEST_DELTA_OVERLAP_S RAG_CONTRACTS_DIR".split(),
    "parse": ["DATA_DIR", "RAG_CONTRACTS_DIR"],
    "extract": ["DATA_DIR", "RAG_CONTRACTS_DIR"],
    "chunk": ["DATA_DIR", "RAG_CONTRACTS_DIR"],
    "embed": ["DATA_DIR", "DATABASE_URL", "RAG_CONTRACTS_DIR", *MODEL_KEYS],
}

# Per-stage timeout in seconds (exact stage table). A dict, not a constant, so tests can
# monkeypatch it to keep the gate suite fast.
TIMEOUTS = {"ingest": 900, "parse": 300, "extract": 1800, "chunk": 300, "embed": 1800}
KILL_GRACE_S = 10

# Job definitions: ordered list of stage names. "ingest"/"embed" steps carry their mode after ":".
# "delta" is the only job whose downstream (parse..embed..closing acl) can be skipped (quiet-clean).
JOBS = {
    "acl": ["ingest:acl"],
    "delta": ["ingest:delta", "parse", "extract", "chunk", "embed:run", "ingest:acl"],
    "reindex": ["ingest:pages", "parse", "extract", "chunk", "embed:run", "ingest:acl"],
    "reconcile": ["ingest:acl", "ingest:full", "parse", "extract", "chunk", "embed:verify"],
    "rebuild": ["ingest:acl", "ingest:full", "parse", "extract", "chunk", "embed:rebuild"],
}
JOB_NAMES = ("acl", "delta", "reindex", "reconcile", "rebuild")
CONTENT_INGEST_MODES = {"delta", "pages", "full"}  # spawning any of these sets the dirty flag
DRIFT_DELTA_MIN_GAP_S = 60  # hardcoded, not env-configurable (ruling 12)
REINDEX_POLL_S = 5  # hardcoded, not env-configurable
DEFAULT_PORT = 8005

# REFRESH_* env vars: (default, caster). Validated once at worker start; a bad value refuses to
# start. Spool poll, stage timeouts and DRIFT_DELTA_MIN_GAP_S are NOT env-configurable.
REFRESH_DEFAULTS = {
    "REFRESH_ACL_INTERVAL_S": (300, int),
    "REFRESH_DELTA_INTERVAL_S": (300, int),
    "REFRESH_DELTA_OFFSET_S": (150, int),
    "REFRESH_RECONCILE_AT": ("03:00", str),
    "REFRESH_SLO_P95_S": (600, int),
}


def root_dir(explicit: str | None = None) -> Path:
    """--root, else RAG_ROOT, else parents[4] of this file (services/refresh/src/refresh/__init__.py
    -> repo root)."""
    if explicit:
        return Path(explicit).resolve()
    if env := os.environ.get("RAG_ROOT"):
        return Path(env).resolve()
    return Path(__file__).resolve().parents[4]


def data_dir() -> Path:
    """DATA_DIR, always resolved to an absolute path (a relative one would point elsewhere once a
    stage's cwd changes, e.g. services/embed)."""
    d = os.environ.get("DATA_DIR", "data")
    p = Path(d)
    return p if p.is_absolute() else Path.cwd() / p
