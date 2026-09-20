# rag-confluence

RAG over Confluence Cloud pages. Python 3.12, uv workspace, pgvector. Also a learning project for RAG interviews: explain every choice in the service README.

## Layout
- `services/<name>/`: code, tests, README. Services talk only through `contracts/*.v<N>.schema.json`.
- `data/`: pipeline artifacts, gitignored. `infra/`: docker compose.
- Stage status and next steps: `plan.md`. Why each choice was made (plain English): `decisions.md`.

## Commands
- Setup: `uv sync --all-packages`
- Test one service: `cd services/<name> && uv run pytest`
- Run a stage: `uv run --package rag-<name> python -m <name>` (env from `.env`, see `.env.example`)
- DB: `docker compose -f infra/docker-compose.yml up -d`

## Project rules
- Contract change = new `vN` file, update producer and consumer in the same commit.
- Retrieval stages use no LLM. Embeddings are local (sentence-transformers). LLM calls go only through `services/llm`.
- Every retrieval or prompt change must record an eval delta (recall@5, MRR) in `plan.md` "Results".
- Gate tests use mocked HTTP and tmp dirs. Never hit Confluence or Postgres in gate tests.
- Never log or commit the API token. Only `.env` holds it.

## Code economy
- Before writing anything, ask if it is necessary. Add no file that an existing one can hold.
- Reuse existing code. Shared logic goes in one util, not copied per service. Fewer files and less duplication means fewer tokens.
- `decisions.md` stays plain English for someone new to AI engineering: justify every decision, avoid jargon, define terms.
