# rag-confluence

A RAG system over Confluence Cloud pages. Ask questions in a browser or terminal and get answers with citations from your own Confluence pages and attachments.

**What you can do:**
- Ask questions in a web browser or CLI and get answers grounded in your Confluence site
- Receive citations showing which pages answered your question
- Get refusals when your Confluence pages do not cover the topic
- Extract and search text from attachments (PDF, Office formats, images via OCR)

**What it is not:**
- Not multi-turn: each question is independent, no conversation history
- Not a login system: runs on localhost only (127.0.0.1)
- Not real-time: builds an index once, then serves it
- Not multilingual: tested on English pages (OCR also handles Finnish)

## How it works

The pipeline has two paths: ingest-time (build the index once) and online (answer questions).

### Ingest-time flow

```mermaid
flowchart LR
    A["Confluence Cloud"] -->|"REST API"| B["ingest"]
    B -->|raw_page.v1| C["parse"]
    B -->|raw_attachment.v1| D["extract"]
    C -->|parsed_page.v1| E["chunk"]
    D -->|extracted_attachment.v2| E
    E -->|chunk.v1| F["embed"]
    F -->|vectors| G["pgvector"]
```

Download pages and attachments from Confluence, parse to markdown and redact secrets, split into overlapping chunks, vectorize with sentence-transformers, and store in pgvector with keyword index.

### Online query flow

```mermaid
sequenceDiagram
    participant U as Browser<br/>or CLI
    participant C as chat<br/>:8004
    participant A as answer<br/>:8003
    participant R as retrieve<br/>:8001
    participant L as llm<br/>:8002
    participant B as AWS<br/>Bedrock
    U->>C: ask question
    C->>A: POST /answer<br/>answer_request.v1
    A->>R: POST /search<br/>search_request.v1
    R-->>A: search_response.v1<br/>ranked chunks
    alt weak retrieval or min score below threshold
        A-->>C: answer_response.v1<br/>refused
    else chunks found
        A->>L: POST /complete<br/>llm_request.v1
        L->>B: InvokeModel
        B-->>L: response
        L-->>A: llm_response.v1
        A-->>C: answer_response.v1<br/>answer with citations, or refused<br/>(model_declined or no_citation)
    end
    C-->>U: render
```

The chat UI (or CLI) sends the question to answer. Answer asks retrieve for ranked chunks and refuses right away if they are weak. Otherwise it sends the chunks to the LLM through Bedrock, checks the reply, and returns an answer with citations, or a refusal with a reason. The web UI reaches chat through its own `POST /api/ask` route.

**Pipeline stages (one service per box):**
- `ingest`: Confluence Cloud REST v2 API → pages and attachments
- `parse`: Storage format → markdown sections, redact credentials
- `extract`: Binary attachments (PDF, Office, images) → markdown sections
- `chunk`: Sections → overlapping chunks (1200 chars, no heading crosses)
- `embed`: Chunks → pgvector table (bge-small embeddings + keyword index)
- `retrieve`: Question → ranked chunks (hybrid: vector + keyword RRF, optional rerank)
- `llm`: System text + messages → AWS Bedrock Converse API
- `answer`: Question → grounded answer with citations or refusal
- `chat`: Web UI and CLI for the answer service

**Contract and data flow:**
Services talk only through versioned JSON schemas in `contracts/`. Each schema is immutable; a change creates a new `vN` file. Both producer and consumer are updated together in one commit. Data flows through `data/` (gitignored, treated as sensitive).

**Privacy and security:**
- Embeddings and retrieval run locally (no LLM calls during search)
- Secrets (tokens, keys, passwords) are redacted from pages (during parse) and attachments (during extract) before storage
- External calls only to Confluence (to ingest) and AWS Bedrock (to generate answers)
- All servers bind to 127.0.0.1 only (no network exposure)
- LangSmith tracing is off by default; when on, only ids and timings are sent (turn off `LANGSMITH_PAYLOAD` to avoid sending question text)

## Prerequisites

**Python 3.12** and **uv** (Python package manager):
```bash
# macOS (Homebrew)
brew install python@3.12 uv

# Debian/Ubuntu
sudo apt-get install python3.12 python3.12-venv python3-pip
pip3 install uv
```

**Docker** (for pgvector database):
```bash
# macOS: use Docker Desktop
# Debian/Ubuntu: Docker Engine with compose plugin
sudo apt-get install docker.io
sudo apt-get install docker-compose-plugin
sudo usermod -aG docker $USER  # run docker without sudo
# Or use Docker Desktop instead of the above steps
```

**Tesseract** (for image OCR, English and Finnish):
```bash
# macOS
brew install tesseract tesseract-lang

# Debian/Ubuntu
sudo apt-get install tesseract-ocr tesseract-ocr-eng tesseract-ocr-fin

# Alpine (if running in Docker later)
apk add tesseract-ocr tesseract-ocr-data-eng tesseract-ocr-data-fin
```

**Confluence Cloud site** (https://your-site.atlassian.net):
- Create an API token: Log in to Confluence, go to your account settings (top right), select Security, create an API token
- Save the token (shown once): you will not see it again
- The token needs read access to your space

**AWS account** with Bedrock access:
- Create an AWS account and enable Bedrock in your chosen EU region (eu-west-1 or eu-central-1)
- Enable Claude model access in the AWS Bedrock console (free tier may have limited models; test each model in the Bedrock Playground first if unsure)
- Create IAM credentials with these permissions only:
  ```json
  {
    "Version": "2012-10-17",
    "Statement": [
      {
        "Effect": "Allow",
        "Action": [
          "bedrock:InvokeModel",
          "bedrock:InvokeModelWithResponseStream"
        ],
        "Resource": "*"
      }
    ]
  }
  ```
  (An `eu.` inference profile routes across several EU regions, so a tighter policy must allow the inference-profile ARN and the foundation-model ARNs in every destination region; this has not been tested here.)
- Never put credentials in `.env`: use `aws configure --profile <name>` to store them in `~/.aws/credentials`
- Get your Bedrock model ID from the console (e.g., `eu.anthropic.claude-haiku-4-5-20251001-v1:0`)
- Note: EU inference profiles enforce that data stays in the EU (required for Finnish pages)

## Setup, step by step

### 1. Clone and install dependencies
```bash
git clone https://github.com/your-org/rag-confluence.git
cd rag-confluence
uv sync --all-packages
```

### 2. Configure environment variables
```bash
cp .env.example .env
```

Edit `.env` with your values:

| Variable | Meaning | Example or default |
|----------|---------|-------------------|
| `CONFLUENCE_BASE_URL` | Your Confluence site | `https://your-site.atlassian.net` |
| `CONFLUENCE_EMAIL` | Your Atlassian account email | `you@example.com` |
| `CONFLUENCE_API_TOKEN` | API token (from account settings > security) | (paste the token here, nothing else) |
| `CONFLUENCE_SPACE_ID` | Optional: restrict to one space (numeric id) | (leave blank for all spaces) |
| `DATA_DIR` | Where to store pipeline artifacts | `data` (relative to repo root, made absolute by scripts) |
| `DATABASE_URL` | Postgres connection (pgvector) | `postgresql+asyncpg://rag:rag@localhost:5432/rag` |
| `LANGSMITH_TRACING` | Enable observability (off unless you need it) | `false` |
| `LANGSMITH_API_KEY` | LangSmith API token (if tracing) | (leave blank) |
| `LANGSMITH_PAYLOAD` | What LangSmith records when tracing is on | `ids` (or `full` to include question text, slower) |
| `AWS_PROFILE` | AWS credentials profile name (from `aws configure --profile <name>`) | `default` or your profile name |
| `AWS_REGION` | AWS region for Bedrock | `eu-west-1` or `eu-central-1` |
| `BEDROCK_MODEL_ID` | Bedrock inference profile (from AWS console) | `eu.anthropic.claude-haiku-4-5-20251001-v1:0` |
| `BEDROCK_MODEL_ID_JUDGE` | Optional: model for future evals (defaults to `BEDROCK_MODEL_ID`) | (leave blank) |
| `LLM_ALLOW_NON_EU` | Only set to `1` if you override the EU guard | (leave blank) |
| `RETRIEVE_URL` | URL of retrieve service | `http://127.0.0.1:8001` |
| `LLM_URL` | URL of llm service | `http://127.0.0.1:8002` |
| `ANSWER_URL` | URL of answer service | `http://127.0.0.1:8003` |
| `CHAT_UI_URL` | URL of chat web UI | `http://127.0.0.1:8004` |
| `ANSWER_MIN_SCORE` | Refusal threshold for reranker (only with `--mode hybrid+rerank`) | (leave blank) |
| `ANSWER_TOP` | Max chunks to use for context (1-20) | `8` |
| `ANSWER_MAX_TOKENS` | Max tokens in answer (1-4096) | `1024` |
| `ANSWER_CONTEXT_CHARS` | Max chars of context to send to LLM | `12000` |
| `ANSWER_RETRIEVE_TIMEOUT_S` | Timeout for retrieve service (seconds) | `60` |
| `ANSWER_LLM_TIMEOUT_S` | Timeout for llm service (seconds) | `120` |
| `LANGSMITH_PROJECT` | Project name in LangSmith (if tracing) | `rag-confluence-dev` |
| `LANGSMITH_ENDPOINT` | LangSmith endpoint for EU region (optional) | (leave blank for US; set to `https://eu.api.smith.langchain.com` for EU) |
| `CHAT_USER_REF` | User identifier for logs (opaque, not email) | `local` |

**Important: `DATA_DIR` must be absolute** when you use the per-service commands below (because services run from their own folders). If you keep the default `data`, the stack script makes it absolute for you; if you set a relative path and run embed or retrieve from `services/embed`, it will fail. Either:
- Use an absolute path in `.env`, or
- Run everything via `bash scripts/local_stack.sh` (recommended), or
- Set `DATA_DIR` inline: `DATA_DIR=/absolute/path uv run python -m embed`

### 3. Start the database
```bash
docker compose -f infra/docker-compose.yml up -d
```

Postgres is now running on localhost:5432 (user `rag`, password `rag`, database `rag`). The port is published on 127.0.0.1 only, so other machines on your network cannot reach it: it holds your indexed page text and the password is the default `rag`. Check it:
```bash
docker compose -f infra/docker-compose.yml exec pgvector pg_isready -U rag
```

## Build the index

Run each stage in order. Each writes to `data/` and takes a few minutes on a small space.

### Stage 1: ingest (download from Confluence)
```bash
uv run --package rag-ingest python -m ingest
```
Writes: `data/raw/<page_id>.json` (pages), `data/raw/attachments/<att_id>.json` and `.bin` (attachments)  
Log lines:
  - `sync changed=N deleted=N unchanged=N`
  - `attachments listed=N kept=N downloaded=N unchanged=N skipped_type=N skipped_size=N skipped_unknown_page=N deleted=N`

### Stage 2: parse (pages to markdown)
```bash
uv run --package rag-parse python -m parse
```
Writes: `data/parsed/<page_id>.json` (markdown sections)  
Log lines: `redacted=N kinds=[...] page=<id>` (per page); `parsed=N removed=N` (overall)

### Stage 3: extract (attachments to markdown)
```bash
uv run --package rag-extract python -m extract
```
Writes: `data/extracted/att<att_id>.json` (PDF, DOCX, XLSX, PPTX, images via OCR)  
Log lines: `redacted=N kinds=[...] attachment=<id>` (per attachment with redactions); `extract extracted=N failed=N skipped=N cached=N truncated=N removed=N` (overall)

Important: PDF extraction has a 60 second timeout per file. Images via OCR also have a 60 second timeout. Zip bombs (DOCX, XLSX, PPTX) are rejected if uncompressed size > 50 MB or > 10,000 members. Individual attachments are capped at 25 MB download.

### Stage 4: chunk (split into overlapping pieces)
```bash
uv run --package rag-chunk python -m rag_chunk
```
(Package is `rag_chunk` because Python 3.12 has a stdlib module named `chunk`.)

Writes: `data/chunks/<page_id>.jsonl` (one chunk per line)  
Log: `chunk chunks=N pages=N removed=N avg_chars=N max_chars=N attachment_chunks=N orphan_attachments=N`

### Stage 5: embed (vectorize and store in pgvector)
```bash
cd services/embed
DATA_DIR=../../data uv run python -m embed
cd ../..
```

Run from the `services/embed` folder because it has its own venv (the embedding model libraries would slow every other service's tests).

Writes: `data/embed/manifest.json` (cache of which pages were embedded)  
Log: `embed pages_embedded=N skipped=N deleted=N chunks=N over_limit=N max_tokens=N model=...`  
Time: 2-10 min (depends on chunk count; first run downloads the model ~130 MB)

## Ask questions

Once the index is built, start the online stack:

```bash
bash scripts/local_stack.sh start
```

This starts pgvector (via docker compose) and five services on 127.0.0.1:
- 8001: retrieve (search, ACL-filtered)
- 8002: llm (Bedrock wrapper)
- 8003: answer (orchestrates retrieve + llm)
- 8004: chat (web UI and CLI)
- 8005: refresh (scheduler for ingest/parse/extract/chunk/embed, serves index status)

First start loads the embedding model and (if ANSWER_MIN_SCORE is set) the reranker, which can take up to a few minutes.

### Web UI
Open your browser to http://127.0.0.1:8004 and type your question.

### CLI
```bash
cd services/chat
uv run python -m chat ask "What is the company onboarding process?"
```

Example output:
```
The onboarding process includes orientation, security training, and access provisioning.

Sources:
[1] Onboarding Guide - https://your-site.atlassian.net/wiki/spaces/YOUR/pages/123456
[2] Security Training - https://your-site.atlassian.net/wiki/spaces/YOUR/pages/234567
```

### Refusal
If your pages do not cover the question, you get:
```
I can't answer that from the indexed pages.
Reason: no page matched the question well enough | the pages found do not contain the answer | the draft answer could not be tied to a page
```

### Sources format
- `[n]` is the rank (1-8 by default, set `ANSWER_TOP` to change)
- Page numbers are deduplicated by first appearance
- Title is always the page title (not the section heading)
- URL is always the page URL (not a link to the specific section)

Each server starts with only the keys it needs, not your whole `.env` or shell: retrieve gets `DATA_DIR`, `DATABASE_URL`, LangSmith and HF keys; llm gets the AWS and Bedrock keys and LangSmith; answer gets its URLs, thresholds, `DATA_DIR` and LangSmith; chat-ui gets `ANSWER_URL`, `CHAT_USER_REF`, `CONFLUENCE_BASE_URL`. `CONFLUENCE_API_TOKEN` and `CONFLUENCE_EMAIL` reach only the refresh worker, which passes them to its ingest child. To give a service another key, add its name to that service's list in `SVC` in `scripts/local_stack.sh`; `--dry-run` prints the key names per service, never values.

### Stop the stack
```bash
bash scripts/local_stack.sh stop
```

pgvector stays running (stop it separately with `docker compose down` if needed).

### Dry run
```bash
bash scripts/local_stack.sh --dry-run
```

Shows the commands that would run without starting anything.

## Tests and quality checks

### Retrieval service tests
```bash
cd services/retrieve
uv run pytest
```
Mocked database, no Confluence/Bedrock calls.

### Shared library tests
```bash
cd services/retrieve
uv run pytest ../../libs/rag_store/tests
```
Chunk store tests (used by both embed and retrieve).

### Other service tests
Each service has tests. Run from its folder:
```bash
cd services/chunk
uv run pytest

cd services/parse
uv run pytest

cd services/extract
uv run pytest
# ... and so on for ingest, answer, chat, llm, evals
```

### Retrieval evals (recall, MRR)
First, write your own golden questions:

1. Create `data/golden.jsonl` with one question per line:
   ```json
   {"id": "q1", "question": "What is the deployment process?", "expected_page_ids": ["123456", "234567"]}
   {"id": "q2", "question": "How do I reset my password?", "expected_page_ids": ["345678"]}
   ```
   See `services/evals/golden.example.jsonl` for format.

2. Run retrieval and score:
   ```bash
   cd services/retrieve
   DATA_DIR=../../data uv run python -m retrieve run --mode hybrid
   cd ../..
   uv run --package rag-evals python -m evals score
   ```

   Output:
   ```
   MISS q5: expected [page_id] got [other_page]
   eval questions=40 recall@5=0.850 mrr=0.612 PASS
   ```

3. Gate: pass threshold is 0.85 recall@5 (configured in code, not `.env`). Exit code 0 = pass, 1 = fail.

### Answer evals (refusal, citation accuracy)
Golden file has expected pages and answerable/unanswerable:

1. Create `data/answer_golden.jsonl` with at least one answerable and one unanswerable question:
   ```json
   {"id": "a1", "question": "How do I rotate the staging database password?", "answerable": true, "expected_page_ids": ["123456"], "reference_answer": "Run the rotation job from the runbook, then restart the staging app."}
   {"id": "u1", "question": "What is the office wifi password in Berlin?", "answerable": false, "expected_page_ids": []}
   ```
   See `services/evals/answer_golden.example.jsonl` for format.

2. Run answer stage and score (the stack must be running: `bash scripts/local_stack.sh start`):
   ```bash
   uv run --package rag-answer python -m answer run
   uv run --package rag-evals python -m evals answer-score
   ```
   Writes: `data/answers/results.jsonl` (one answer per question), `data/answers/errors.jsonl` (failures if any)

   Output:
   ```
   MISS a5: refused_answerable
   answer-eval questions=40 answered=0.850 citation_hit=0.850 precision=0.900 refused=0.800 PASS
   ```

3. Gate: three independent marks: 0.85 answered, 0.85 citation hit, 0.80 refused (on unanswerable). Exit code 0 = pass, 1 = fail.

### Golden set validation
Before scoring, validate:
```bash
uv run --package rag-evals python -m evals check
```

Checks: no duplicate question ids, expected pages exist in the corpus and have chunks.

## Configuration and safety notes

### Redaction (best effort)
Redaction runs during parse (pages) and extract (attachments) to remove credentials:
- URL credentials (`https://user:pass@host`)
- Cloud API tokens (AWS, GitHub, Slack, SonarQube)
- SSH private keys (PEM, OpenSSH, PKCS8)
- JWT tokens
- `password=` style assignments

**Important:** Redaction is best effort. Secrets already in Confluence must be rotated in place (redacted text shows `[REDACTED:kind]` in stored chunks, but the live page still exposes them). The indexed data is treated as sensitive: `data/` is gitignored.

### Server security (loopback only, no login)
All servers bind to 127.0.0.1 only; they will refuse any request from another machine.

**Chat web UI defenses:**
- Host header check (blocks DNS rebinding)
- Content-Type validation (JSON only for POST)
- Origin check (must match the Host header)
- Strict Content-Security-Policy (no inline scripts, no external loads)
- No HTML parsing of model output (tags render as plain text)
- Links only to the configured Confluence site (checked against `CONFLUENCE_BASE_URL`)

**Logging:** no question or answer text is logged; ids, status, and timings only.

### Data storage
- `data/raw/`: pages and attachments downloaded from Confluence (treat as sensitive)
- `data/parsed/`: pages converted to markdown and redacted
- `data/extracted/`: attachments converted to markdown and redacted
- `data/chunks/`: sections split into overlapping chunks
- `data/embed/manifest.json`: cache of embedded pages (schema version, hash, chunk ids)
- `data/retrieval/results.jsonl`: ranked chunks from retrieve (one line per golden question)
- `data/answers/results.jsonl`: answer service output (one answer_response per question)
- `data/answers/errors.jsonl`: answer service failures (if any)
- `data/evals/report.json`: retrieval metrics (questions, recall@k, mrr, pass/fail)
- `data/evals/answer_report.json`: answer metrics (answered rate, citation hit, refusal rate, pass/fail)
- `data/logs/`: service startup logs

All of `data/` is gitignored.

### LangSmith tracing (off by default)
When `LANGSMITH_TRACING=true`:
- `LANGSMITH_PAYLOAD=ids` (default): only ids, scores, timings, settings
- `LANGSMITH_PAYLOAD=questions`: also the user's question text
- `LANGSMITH_PAYLOAD=full`: also chunk text

Set `LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com` for EU region (defaults to US). Leave payload at `ids` for real data. Turn off tracing entirely if you do not need observability.

## Repository layout

```
rag-confluence/
  contracts/              JSON schemas (v1, v2 in filename); services talk through these
  data/                   Pipeline artifacts (gitignored, sensitive)
  infra/                  Docker compose (pgvector)
  libs/
    rag_common/           Shared utilities (redaction, JSONL, tracing)
    rag_store/            Chunk table schema (pgvector, used by embed and retrieve)
  services/
    ingest/               Confluence Cloud API -> raw pages/attachments
    parse/                Raw pages -> markdown sections, redact
    extract/              Attachments -> markdown sections (PDF, OCR, Office)
    chunk/                Sections -> overlapping chunks
    embed/                Chunks -> pgvector vectors (own venv)
    retrieve/             Search: vector + keyword, RRF, optional rerank (own venv); ACL filtering
    llm/                  AWS Bedrock wrapper (errors, EU guard)
    answer/               Question -> grounded answer with citations
    chat/                 CLI and web UI for answer
    refresh/              Scheduler: keeps index fresh via ingest/parse/extract/chunk/embed; serves index status
    evals/                Retrieval and answer metrics (deterministic)
  scripts/
    local_stack.sh        Start/stop all five online services
  pyproject.toml          Root workspace (Python 3.12, uv)
  .env.example            Template for .env (all variables documented)
  README.md               This file
```

**Services outside the root workspace** (have their own venvs):
- `services/embed/`: sentence-transformers (heavy, would slow other tests)
- `services/retrieve/`: model libraries (heavy)

**Contracts (versioned, immutable):**
Changes create a new `vN` file. Both producer and consumer are updated in the same commit. Never edit an old contract; copy it if you need to.

Examples:
- `contracts/chunk.v1.schema.json`: output of chunking (input to embed and evals)
- `contracts/extracted_attachment.v1.schema.json` and `v2`: extract output (v2 has `truncated` flag)
- `contracts/llm_request.v1.schema.json` and `llm_response.v1.schema.json`: llm service interface
- `contracts/answer_response.v1.schema.json`: answer service output (includes citations and refusal reason)

## Troubleshooting

| Problem | Cause | Fix |
|---------|-------|-----|
| Confluence 404/401 on a call that worked before | API token expired | Rotate the token in Atlassian account settings, copy to `.env`, re-run `ingest` |
| Confluence 401 immediately | Wrong email or token | Check `CONFLUENCE_EMAIL` and `CONFLUENCE_API_TOKEN` in `.env`; paste the token in full (it is long) |
| Bedrock `AccessDeniedException` | Model not enabled for your account | Enable model access in AWS console (free tier has limited models) or use a different model |
| Bedrock "not available for this account" | Model gated, wrong region, or wrong model id form | Check AWS Bedrock console; model id must start with `eu.` (EU inference profile); use the exact id shown in console |
| Bedrock `SignatureDoesNotMatch` | Bad AWS secret key | Check `~/.aws/credentials` (not `.env`): `aws configure --profile <name>` and paste both key and secret exactly |
| Bedrock `NoCredentialsError` or "profile not found" | AWS profile not configured | Run `aws configure --profile <name>` first, then set `AWS_PROFILE=<name>` in `.env` |
| Retrieve/embed hangs or times out | Memory pressure (especially with reranker on 8 GB) | Leave `ANSWER_MIN_SCORE` empty (disables rerank); raise `ANSWER_RETRIEVE_TIMEOUT_S` to 120 (default 60) |
| Chat not responding at http://127.0.0.1:8004 | Port 8004 already in use | Run `lsof -i :8004` to find the process; `bash scripts/local_stack.sh stop` to stop the stack; or kill the process by PID |
| Stale process after stop | `lsof -i :8001-8004` still shows PIDs | Run `bash scripts/local_stack.sh stop`, then `lsof -i :8001 -i :8002 -i :8003 -i :8004`; kill a leftover by its PID with `kill <pid>` |
| Tesseract not found (extract fails) | Tesseract not installed | `brew install tesseract tesseract-lang` (macOS) or `apt-get install tesseract-ocr tesseract-ocr-eng tesseract-ocr-fin` (Debian/Ubuntu) |
| pgvector not ready | Postgres failed to start | Check `docker compose -f infra/docker-compose.yml logs pgvector`; ensure Docker is running |
| "connection refused" to Postgres | DATABASE_URL wrong | Default is `postgresql+asyncpg://rag:rag@localhost:5432/rag`; check it matches the docker-compose user/password/db |
| Chunks not found in embed | DATA_DIR is relative | Use an absolute path in `.env`, or set inline: `DATA_DIR=/absolute/path uv run python -m embed` |
| Bedrock model "not available for this account" | Free plan or gated model | Larger models can be gated on AWS Free tier accounts; test each model in the Bedrock Playground first; a smaller model (e.g., Haiku 4.5) may work |

## Deployment shape

Everything above runs locally: `scripts/local_stack.sh` starts five processes on loopback ports, and Postgres runs in `infra/docker-compose.yml`. This section reasons about the shape and cost of running the same system on AWS. `infra/aws/*.tf` has the real Terraform and `infra/aws/README.md` has the apply steps -- written, `terraform validate` passing, but not applied (no resources created, no state file; see that README before running it). Scope: today's single-tenant system (one Confluence space, one owner). The org-wide, multi-user version is a separate, later phase (see `plan.md`).

**Service to infrastructure:**

| Service | Shape | Why |
|---|---|---|
| `retrieve`, `llm`, `answer` | ECS Fargate service, auto-scaled | Stateless HTTP, short requests, the standard fit for this shape of workload |
| `chat` | ECS Fargate, or Lambda + API Gateway | Short request/response; a good Lambda candidate if traffic stays low, since there's no model to keep warm |
| `refresh` (owns `embed`) | ECS Fargate service, `desired_count` pinned at 1, never auto-scaled, EFS-backed `DATA_DIR` | `refresh` already drives `embed` as a subprocess stage on its own internal schedule (`services/refresh/src/refresh/orchestrator.py`'s `CHILD_KEYS`), same as it does locally -- a separate EventBridge-scheduled `embed` task would race it, so there isn't one. Holds a local file lock (`fcntl.flock`) that only works with exactly one instance; the upgrade path if this ever needs to scale is swapping that lock for the Postgres advisory lock `libs/rag_store` already has (`try_advisory_lock`, built for U6/U7), done *before* raising `desired_count`, not after. EFS persists `data/raw`, `data/parsed`, `data/chunks`, `data/acl/acl.json` across restarts -- Fargate's own ephemeral storage doesn't survive a redeploy, which would otherwise force a full re-ingest every time. Loads a ~130MB sentence-transformers model for the embed stage; skips the load entirely when nothing changed (U6) |
| Postgres + pgvector | RDS for PostgreSQL, `pgvector` extension | See `decisions.md` for why pgvector over a dedicated vector database, and the RDS-specific notes below |

**pgvector on RDS, two things U7 already settled:**
- RDS ships `pgvector` as a built-in extension (`CREATE EXTENSION vector`); pick an RDS Postgres engine version whose bundled pgvector is >= 0.8, since `hnsw.iterative_scan` (U7) needs it.
- The app's database role won't own the database on RDS (the RDS master user does). U7 already tested this exact constraint locally: `ALTER DATABASE ... SET` needs ownership and fails; the per-connection `SET hnsw.iterative_scan = relaxed_order` that `libs/rag_store`'s `open_store()` actually uses does not need it and works unchanged. No RDS-specific code path needed.

**Secrets and credentials:**
- `CONFLUENCE_API_TOKEN` and the database URL go into AWS Secrets Manager, injected as ECS task secrets. Only the `refresh` task gets the Confluence secret, the same allowlist principle `scripts/local_stack.sh`'s per-service env list already enforces locally, just moved to the network/IAM layer.
- Bedrock access needs no secret at all: boto3's default credential chain (already how `services/llm` authenticates locally, see `decisions.md` C2) picks up the `llm` task's IAM role automatically, so the code path is identical to a local `AWS_PROFILE`.
- RDS sits in a private subnet; its security group allows inbound only from the ECS tasks' security group, mirroring the "loopback only" rule `scripts/local_stack.sh`'s `port_of()` enforces locally.

**Rough monthly cost at today's corpus size** (one Confluence space, dozens of pages, ~150 chunks; EU region, on-demand pricing, no reserved capacity: a ballpark for reasoning about the shape, not a quote). Rightsized for a learning project, not an enterprise deployment: every task uses the smallest viable Fargate cpu/memory combination, no auto-scaling (fixed `desired_count=1` everywhere), RDS on `db.t4g.micro`:

| Item | Estimate |
|---|---|
| RDS `db.t4g.micro` (2 vCPU burstable / 1 GB), 20GB gp3 storage | ~$13-15/mo |
| ECS Fargate: `retrieve` + `llm` + `answer` + `chat` (256 cpu / 512 MB each) + `refresh` (512 cpu / 1024 MB, owns `embed`), all running continuously, no auto-scaling | ~$50-55/mo total |
| NAT gateway (single, for outbound to Confluence/Bedrock) | ~$35-37/mo -- **the single largest fixed cost, and now bigger than RDS** |
| EFS (refresh's `DATA_DIR`), Secrets Manager (2 secrets), ECR, CloudWatch Logs | ~$2-4/mo combined |
| Bedrock (Haiku 4.5) usage | Pay-per-token, scales with question volume, not fixed |
| **Total, excluding Bedrock usage** | **roughly $100-115/mo** |

Rightsizing (RDS `micro` instead of `small`, no auto-scaling, minimum Fargate cpu/memory) saves roughly $25-30/mo versus the original sketch, mostly off RDS. It does **not** move the total by much, because the NAT gateway and 24/7 Fargate uptime are fixed costs that don't shrink with task size -- smaller tasks cost less per task, but there are still 5 of them running all day regardless of traffic. If cost needs to come down further, the actual lever is fewer always-on things, not smaller ones: collapsing to a single EC2 instance running the same containers via docker-compose (no ECS, no NAT, no RDS -- Postgres in a container on the same box) would land around $15-20/mo total, at the cost of the ECS/Fargate/Service-Connect story for an interview. Not built here; flagged as the next thing to reach for if this stays a personal project rather than something anyone else depends on.

## Known limits and roadmap

**Current limits:**
- Single-turn only: each question is independent, no conversation history
- Loopback only (127.0.0.1): no web-facing interface or user authentication (ACL filtering runs server-side, requiring a secrets manager or similar on deployment)
- English and Finnish OCR only (tested on English pages, OCR on English + Finnish)
- Citation shows page, not the specific section (section heading is in the chunk but not returned to the UI)
- Reranker provisionally configured: 0.10 threshold fitted to 40 questions on 8 GB machine under memory pressure; needs recalibration on larger corpora
- Refusal threshold tuned on hand-written eval set (40 questions); not validated on diverse domains
- Golden eval sets are small (30-50 questions): expand them for your use case
- Page-level permissions via Confluence access control rules: retrieve enforces them on every request (open principal sees pages readable by all; named principal sees pages readable by that account); requires periodic `refresh acl` or the scheduled refresh worker

**Future work:**
- Multi-turn conversation (history, context carryover)
- Web-facing deployment (behind a reverse proxy with auth)
- Multi-user login: named principals select their own principal_ref at runtime (today: single principal per index, set in `.env`)
- Graded relevance evals (nDCG, chunk-level correctness)
- LLM judge for answer faithfulness
- Heading-level citations (v2 contract for answer_response)
- Truncated flag propagation (chunk.v1 to answer)
- Reranker tuning for production scales

## License

Awaiting LICENSE file. To use this code, ask the maintainer to add a LICENSE to the repository.

For questions or issues, check the service README.md files (each has known gaps and architecture notes) and the `contracts/` directory for data flow details.
