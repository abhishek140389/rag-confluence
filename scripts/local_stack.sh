#!/usr/bin/env bash
# Local answer stack: pgvector, then retrieve/llm/answer servers and the chat UI on 127.0.0.1.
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
export RETRIEVE_URL LLM_URL ANSWER_URL CHAT_UI_URL
# The reranker score is the only relevance signal the gate can use, so a threshold implies rerank mode.
RETRIEVE_MODE="${RETRIEVE_MODE:-$([[ -n "${ANSWER_MIN_SCORE:-}" ]] && echo hybrid+rerank || echo hybrid)}"
WAIT_SECS="${WAIT_SECS:-180}"
LOGS="$DATA_DIR/logs"; PIDS="$DATA_DIR/logs/stack.pids"

port_of() {  # loopback only: refuse anything that would expose an unauthenticated server
  [[ "$1" =~ ^http://127\.0\.0\.1:([0-9]{2,5})$ ]] || { echo "refusing $1: must be http://127.0.0.1:<port>" >&2; exit 64; }
  echo "${BASH_REMATCH[1]}"
}
RP="$(port_of "$RETRIEVE_URL")"; LP="$(port_of "$LLM_URL")"; AP="$(port_of "$ANSWER_URL")"; CP="$(port_of "$CHAT_UI_URL")"

# name|directory|command
SVC=(
  "retrieve|$ROOT/services/retrieve|uv run python -m retrieve serve --mode $RETRIEVE_MODE --port $RP"
  "llm|$ROOT|uv run --package rag-llm python -m llm serve --port $LP"
  "answer|$ROOT|uv run --package rag-answer python -m answer serve --port $AP"
  # keep `--port N` LAST: is_ours matches " serve " and a command line ending in `--port N`
  "chat-ui|$ROOT|uv run --package rag-chat python -m chat serve --port $CP"
)
URLS=("$RETRIEVE_URL" "$LLM_URL" "$ANSWER_URL" "$CHAT_UI_URL")

if [[ $DRY == 1 ]]; then
  echo "DATA_DIR=$DATA_DIR  logs=$LOGS"
  echo "docker compose -f $ROOT/infra/docker-compose.yml up -d"
  for i in "${!SVC[@]}"; do IFS='|' read -r n d c <<< "${SVC[$i]}"; echo "[$n] (cd $d) $c  -> ${URLS[$i]}/health"; done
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
  IFS='|' read -r n d c <<< "${SVC[$i]}"
  if curl -sS -o /dev/null --max-time 2 "${URLS[$i]}/health" 2>/dev/null; then
    echo "$n: something already answers at ${URLS[$i]}/health; stop it first (or run: $0 stop)" >&2; exit 1
  fi
  # shellcheck disable=SC2086  # $c is a fixed command line, word splitting is intended
  (cd "$d" && exec $c) >"$LOGS/$n.log" 2>&1 &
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
