# rag-confluence
Confluence -> parse -> chunk -> embed (pgvector) -> hybrid retrieve -> rerank -> answer with citations. See per-service READMEs.

Plan and stage status: `plan.md`. Agent rules: `CLAUDE.md`.
Contracts: `contracts/*.schema.json` (versioned in filename). Data flows through `data/` (gitignored).
Postgres: `docker compose -f infra/docker-compose.yml up -d`
Setup: `cp .env.example .env`, fill token, `uv sync --all-packages`.
