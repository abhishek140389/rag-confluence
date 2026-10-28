#!/usr/bin/env bash
# Local answer stack: pgvector, then retrieve/llm/answer servers, the chat UI and the refresh worker on 127.0.0.1.
#   scripts/local_stack.sh [start]   start everything, wait for /health, stop on Ctrl-C
#   scripts/local_stack.sh stop      stop what a previous start left behind
#   scripts/local_stack.sh --dry-run print the plan (no processes, no docker), then exit
# Reads .env as plain KEY=VALUE lines (never sourced, so nothing in it is executed). Prints no values except URLs.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CMD="start"; DRY=0
for a in "$@"; do
  case "$a" in
    start|stop) CMD="$a" ;;
    --dry-run) DRY=1 ;;
    *) echo "usage: $0 [start|stop|--dry-run]" >&2; exit 64 ;;
  esac
done

load_env() {  # KEY=VALUE lines only; skips comments/blank/invalid keys; does not override the caller's environment
  local file="$1" line key val
  [[ -f "$file" ]] || return 0
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%$'\r'}"
    [[ "$line" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    key="${BASH_REMATCH[1]}"; val="${BASH_REMATCH[2]}"
    if [[ "$val" =~ ^\"(.*)\"$ || "$val" =~ ^\'(.*)\'$ ]]; then val="${BASH_REMATCH[1]}"; fi
    [[ -z "${!key+x}" ]] && export "$key=$val"
  done < "$file"
  return 0
}
load_env "$ROOT/.env"

# DATA_DIR must be absolute: services run from their own folders, so a relative path would point elsewhere.
DATA_DIR="${DATA_DIR:-data}"
[[ "$DATA_DIR" = /* ]] || DATA_DIR="$ROOT/$DATA_DIR"
export DATA_DIR

RETRIEVE_URL="${RETRIEVE_URL:-http://127.0.0.1:8001}"
LLM_URL="${LLM_URL:-http://127.0.0.1:8002}"
ANSWER_URL="${ANSWER_URL:-http://127.0.0.1:8003}"
CHAT_UI_URL="${CHAT_UI_URL:-http://127.0.0.1:8004}"
REFRESH_URL="${REFRESH_URL:-http://127.0.0.1:8005}"
export RETRIEVE_URL LLM_URL ANSWER_URL CHAT_UI_URL REFRESH_URL
# The reranker score is the only relevance signal the gate can use, so a threshold implies rerank mode.
RETRIEVE_MODE="${RETRIEVE_MODE:-$([[ -n "${ANSWER_MIN_SCORE:-}" ]] && echo hybrid+rerank || echo hybrid)}"
case "$RETRIEVE_MODE" in  # same list as MODES in retrieve/__main__.py; also keeps `|` out of the SVC fields below
  vector|keyword|hybrid|hybrid+rerank) ;;
  *) echo "refusing RETRIEVE_MODE: must be vector, keyword, hybrid or hybrid+rerank" >&2; exit 64 ;;
esac
[[ "$ROOT" != *"|"* ]] || { echo "refusing repo path containing '|' (used as a field separator)" >&2; exit 64; }
WAIT_SECS="${WAIT_SECS:-180}"
LOGS="$DATA_DIR/logs"; PIDS="$DATA_DIR/logs/stack.pids"

port_of() {  # loopback only: refuse anything that would expose an unauthenticated server
  [[ "$1" =~ ^http://127\.0\.0\.1:([0-9]{2,5})$ ]] || { echo "refusing $1: must be http://127.0.0.1:<port>" >&2; exit 64; }
  echo "${BASH_REMATCH[1]}"
}
RP="$(port_of "$RETRIEVE_URL")"; LP="$(port_of "$LLM_URL")"; AP="$(port_of "$ANSWER_URL")"; CP="$(port_of "$CHAT_UI_URL")"
FP="$(port_of "$REFRESH_URL")"

# Each child starts with an environment built from scratch (env -i): base keys plus its own list, only if set.
# Nothing else in .env or the caller's shell reaches a server. CONFLUENCE_API_TOKEN and CONFLUENCE_EMAIL are on
# only one list on purpose: the refresh worker (services/refresh), which passes them on only to its own ingest child.
# To give a service another key, add it to that service's list below (and to the README note).
BASE_KEYS="PATH HOME USER LOGNAME SHELL TMPDIR LANG LC_ALL LC_CTYPE TERM UV_CACHE_DIR UV_PYTHON XDG_CACHE_HOME XDG_DATA_HOME XDG_CONFIG_HOME UV_PROJECT_ENVIRONMENT UV_PYTHON_INSTALL_DIR UV_INDEX_URL UV_EXTRA_INDEX_URL UV_NATIVE_TLS UV_OFFLINE SSL_CERT_FILE REQUESTS_CA_BUNDLE HTTPS_PROXY HTTP_PROXY NO_PROXY https_proxy http_proxy no_proxy"
LS_KEYS="LANGSMITH_TRACING LANGSMITH_PAYLOAD LANGSMITH_API_KEY LANGSMITH_PROJECT LANGSMITH_ENDPOINT LANGSMITH_WORKSPACE_ID"
HF_KEYS="HF_HOME HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_HUB_CACHE SENTENCE_TRANSFORMERS_HOME TRANSFORMERS_CACHE TOKENIZERS_PARALLELISM PYTORCH_ENABLE_MPS_FALLBACK"
# REFRESH_* config (services/refresh/src/refresh/__init__.py REFRESH_DEFAULTS): the worker's own knobs, never a secret.
REFRESH_KEYS="REFRESH_ACL_INTERVAL_S REFRESH_DELTA_INTERVAL_S REFRESH_DELTA_OFFSET_S REFRESH_RECONCILE_AT REFRESH_SLO_P95_S"
# name|directory|command|extra env keys
# keep `--port N` LAST in the command: is_ours matches " serve " and a command line ending in `--port N`
SVC=(
  "retrieve|$ROOT/services/retrieve|uv run python -m retrieve serve --mode $RETRIEVE_MODE --port $RP|DATA_DIR DATABASE_URL RETRIEVE_PRINCIPAL RETRIEVE_ACL_MAX_AGE_S ACL_PSEUDONYM_KEY $LS_KEYS $HF_KEYS RAG_CONTRACTS_DIR"
  "llm|$ROOT|uv run --package rag-llm python -m llm serve --port $LP|AWS_PROFILE AWS_REGION BEDROCK_MODEL_ID BEDROCK_MODEL_ID_JUDGE LLM_ALLOW_NON_EU AWS_CONFIG_FILE AWS_SHARED_CREDENTIALS_FILE AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_CA_BUNDLE AWS_EC2_METADATA_DISABLED AWS_ROLE_ARN AWS_WEB_IDENTITY_TOKEN_FILE AWS_ROLE_SESSION_NAME $LS_KEYS RAG_CONTRACTS_DIR"
  "answer|$ROOT|uv run --package rag-answer python -m answer serve --port $AP|RETRIEVE_URL LLM_URL ANSWER_MIN_SCORE ANSWER_TOP ANSWER_CONTEXT_CHARS ANSWER_MAX_TOKENS ANSWER_RETRIEVE_TIMEOUT_S ANSWER_LLM_TIMEOUT_S DATA_DIR $LS_KEYS RAG_CONTRACTS_DIR"
  "chat-ui|$ROOT|uv run --package rag-chat python -m chat serve --port $CP|ANSWER_URL CHAT_USER_REF CONFLUENCE_BASE_URL RAG_CONTRACTS_DIR"
  "refresh|$ROOT|uv run --package rag-refresh python -m refresh serve --port $FP|CONFLUENCE_BASE_URL CONFLUENCE_EMAIL CONFLUENCE_API_TOKEN CONFLUENCE_SPACE_ID DATA_DIR DATABASE_URL INGEST_DELTA_OVERLAP_S RAG_CONTRACTS_DIR RAG_ROOT $REFRESH_KEYS $HF_KEYS"
)
URLS=("$RETRIEVE_URL" "$LLM_URL" "$ANSWER_URL" "$CHAT_UI_URL" "$REFRESH_URL")

set_keys() {  # sets ENVARGS to KEY=VALUE for each listed key that is set (bash 3.2: no associative arrays)
  local k; ENVARGS=()
  for k in $1; do [[ -n "${!k+x}" ]] && ENVARGS+=("$k=${!k}"); done
  return 0
}
key_names() {  # the names that would be passed, never the values
  local a; set_keys "$1"
  for a in ${ENVARGS[@]+"${ENVARGS[@]}"}; do printf '%s ' "${a%%=*}"; done
}

if [[ $DRY == 1 ]]; then
  echo "DATA_DIR=$DATA_DIR  logs=$LOGS"
  echo "docker compose -f $ROOT/infra/docker-compose.yml up -d"
  for i in "${!SVC[@]}"; do IFS='|' read -r n d c k <<< "${SVC[$i]}"; echo "[$n] (cd $d) $c  -> ${URLS[$i]}/health"; echo "[$n] env keys: $(key_names "$BASE_KEYS $k")"; done
  exit 0
fi

cmd_of() { ps -p "$1" -o command= 2>/dev/null || true; }
alive() { [[ "$1" =~ ^[0-9]+$ ]] && kill -0 "$1" 2>/dev/null; }
owner_alive() {  # the start process is alive AND still this script (PIDs get reused)
  local o; o="$(head -n1 "$PIDS" 2>/dev/null || true)"
  alive "$o" && [[ "$(cmd_of "$o")" == *local_stack.sh* ]]
}
is_ours() {  # the PID is still a `... serve ... --port <port>` command (retrieve has `--mode M` between the two)
  local c; c="$(cmd_of "$1")"
  [[ "$c" == *" serve "* && "$c" == *"--port $2" ]]
}
kill_tree() {  # children first (`uv run` leaves its python child running when uv alone is killed), then the parent
  local k
  for k in $(pgrep -P "$1" 2>/dev/null || true); do kill_tree "$k"; done
  kill "$1" 2>/dev/null || true
}
kill_children() {  # lines 2+ are "pid port"; only kill a PID whose command is still a serve on <port>
  local pid port
  [[ -f "$PIDS" ]] || return 0
  while read -r pid port; do
    [[ "$pid" =~ ^[0-9]+$ && -n "${port:-}" ]] || continue
    if is_ours "$pid" "$port"; then kill_tree "$pid"; fi
  done < <(tail -n +2 "$PIDS")
  return 0
}
stop_cmd() {
  [[ -f "$PIDS" ]] || { echo "nothing to stop"; return 0; }
  if owner_alive; then  # let the start process run its own trap (kills children and its sleep, removes the PID file)
    kill -TERM "$(head -n1 "$PIDS")" 2>/dev/null || true
    for _ in $(seq 1 150); do [[ -f "$PIDS" ]] || break; sleep 0.1; done
  fi
  kill_children; rm -f "$PIDS"
  echo "stack stopped (pgvector left running: docker compose -f infra/docker-compose.yml down to stop it)"
}
if [[ "$CMD" == stop ]]; then stop_cmd; exit 0; fi

command -v curl >/dev/null 2>&1 || { echo "curl is required (used for /health checks) but was not found on PATH" >&2; exit 69; }
mkdir -p "$LOGS"
if [[ -f "$PIDS" ]]; then
  if owner_alive; then echo "already started (pid $(head -n1 "$PIDS"), see $PIDS); run: $0 stop" >&2; exit 1; fi
  echo "stale PID file $PIDS (its start process is gone)." >&2
  ans=""; read -r -p "clear it and continue? [y/N] " ans || true
  [[ "$ans" =~ ^[Yy] ]] || { echo "left in place; run: $0 stop" >&2; exit 1; }
  kill_children; rm -f "$PIDS"
fi
( set -o noclobber; echo "$$" > "$PIDS" ) 2>/dev/null || { echo "another start won the race for $PIDS" >&2; exit 1; }

SLEEP_PID=""; CLEANED=0
cleanup() {
  (( CLEANED )) && return 0; CLEANED=1
  [[ -n "$SLEEP_PID" ]] && kill "$SLEEP_PID" 2>/dev/null || true
  kill_children; rm -f "$PIDS"
  echo "stack stopped (pgvector left running: docker compose -f infra/docker-compose.yml down to stop it)"
}
trap 'exit 130' INT
trap 'exit 143' TERM
trap cleanup EXIT

docker compose -f "$ROOT/infra/docker-compose.yml" up -d
pg_ok=0
for _ in $(seq 1 30); do
  if docker compose -f "$ROOT/infra/docker-compose.yml" exec -T pgvector pg_isready -U rag >/dev/null 2>&1; then pg_ok=1; break; fi
  sleep 1
done
(( pg_ok )) || echo "warning: pgvector did not report ready within 30s; retrieve may fail" >&2

CHILDREN=()
for i in "${!SVC[@]}"; do
  IFS='|' read -r n d c k <<< "${SVC[$i]}"
  if curl -sS -o /dev/null --max-time 2 "${URLS[$i]}/health" 2>/dev/null; then
    echo "$n: something already answers at ${URLS[$i]}/health; stop it first (or run: $0 stop)" >&2; exit 1
  fi
  set_keys "$BASE_KEYS $k"
  # shellcheck disable=SC2086  # $c is a fixed command line, word splitting is intended
  # values sit in argv for a few ms (ps -o command): fine on macOS (other uids cannot read it), would matter on Linux (/proc/<pid>/cmdline is world-readable)
  (cd "$d" && exec env -i ${ENVARGS[@]+"${ENVARGS[@]}"} $c) >"$LOGS/$n.log" 2>&1 &
  pid=$!; CHILDREN+=("$pid")
  echo "$pid ${URLS[$i]##*:}" >> "$PIDS"
  end=$((SECONDS + WAIT_SECS))
  until curl -fsS -o /dev/null "${URLS[$i]}/health" 2>/dev/null; do
    kill -0 "$pid" 2>/dev/null || { echo "$n exited, see $LOGS/$n.log" >&2; exit 1; }
    (( SECONDS < end )) || { echo "$n not healthy after ${WAIT_SECS}s, see $LOGS/$n.log" >&2; exit 1; }
    sleep 1
  done
  echo "$n up: ${URLS[$i]}"
done
echo "ready. chat UI: $CHAT_UI_URL   or: cd services/chat && uv run python -m chat ask \"...\"   (Ctrl-C to stop)"
while true; do
  for pid in "${CHILDREN[@]}"; do
    kill -0 "$pid" 2>/dev/null || { echo "a service exited (pid $pid), see $LOGS/*.log; stopping" >&2; exit 1; }
  done
  sleep 2 & SLEEP_PID=$!; wait "$SLEEP_PID" || true
done
