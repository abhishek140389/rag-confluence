# infra/aws

Real, applyable Terraform for running rag-confluence on AWS. See the root `README.md`
"Deployment shape" section for the reasoning (why ECS Fargate, why RDS, cost table) and
`decisions.md` for the pgvector-vs-alternatives and HNSW notes. This directory is the code;
those docs are the why.

**Scope:** today's single-tenant system only (one Confluence space, one owner principal), same as
the rest of the repo today. The org-wide, multi-user version is a separate later phase -- see
`plan.md` "Org-wide roadmap" before extending this module for that.

**Not yet applied.** `terraform validate` passes (no AWS credentials needed for that), but nothing
has been created and there is no state file. Follow the steps below in an account you're prepared
to pay for -- see the root README's cost table (roughly $100-140/mo excluding Bedrock usage at
today's corpus size).

## One deviation from the original design sketch

The original design note (now superseded by this code) proposed `embed` as its own
EventBridge-scheduled ECS task, separate from `refresh`. That doesn't match what
`services/refresh/src/refresh/orchestrator.py` actually does: `refresh` already drives `embed` as
a subprocess stage (`CHILD_KEYS` includes `embed`) on its own internal schedule
(`REFRESH_DELTA_INTERVAL_S`, `REFRESH_ACL_INTERVAL_S`, `REFRESH_RECONCILE_AT`). Building a second,
independent scheduled task for `embed` would race the one `refresh` already runs. This module
deploys `refresh` as the single Fargate service that owns the whole ingest -> parse -> extract ->
chunk -> embed pipeline, matching `scripts/local_stack.sh` exactly, with no separate embed task.

That also means `refresh`'s local working directory (`DATA_DIR`: `data/raw`, `data/parsed`,
`data/chunks`, `data/acl/acl.json`) has to survive a task restart or redeploy, or every deploy
would force a full re-ingest. `storage.tf` adds an EFS file system mounted at `/data` for exactly
this reason -- the one piece of state that isn't in Postgres.

## Steps to apply

1. Install Terraform (`brew install hashicorp/tap/terraform`) and configure AWS credentials
   (`aws configure` or an SSO profile) for the account you're deploying into.
2. `cp terraform.tfvars.example terraform.tfvars`, fill in the Confluence and Bedrock values.
   Confirm the exact Bedrock cross-region inference profile id in the AWS Bedrock console (Model
   access page) -- `bedrock_model_id` in the example is illustrative, not necessarily current.
3. `./validate.sh` -- runs `terraform fmt -check` and `terraform validate`, no credentials or
   resources touched.
4. `terraform init` (creates local state by default; move to an S3 backend before this is anything
   but a solo experiment -- not configured here, add a `backend "s3" {}` block once you decide on
   a bucket).
5. `TF_VAR_confluence_api_token='...' terraform plan` -- read it. Nothing should surprise you;
   every resource here is described in the root README's "Deployment shape" table.
6. Build and push each service's image before the first apply that creates ECS services, or the
   tasks will fail to start (ImagePullBackOff-equivalent). `terraform apply` creates the ECR repos
   (`ecr.tf`) but does not build or push images -- that's this repo's own CI/Docker step, not
   built here yet. Each service's image is a thin wrapper around its existing
   `uv run --package rag-<name> python -m <name> serve --port N` command (or, for `refresh`, its
   scheduler entrypoint) -- no new entrypoint logic needed.
7. `TF_VAR_confluence_api_token='...' terraform apply`.
8. Read `terraform output ecr_repository_urls` if you skipped step 6 and need the exact push
   targets; check `cloudwatch_log_groups` for each service's log group once tasks are running.

## What this does not build

- **No public ingress.** No ALB, no API Gateway. Services reach each other over ECS Service
  Connect inside the VPC only, the same "loopback only" posture `scripts/local_stack.sh` enforces
  locally, just moved to the network layer. The root README's "Known limits" section still lists
  "no web-facing interface or user authentication" as an open gap -- this module does not close
  it, on purpose, since there's no login (Atlassian OAuth) yet to put behind a public endpoint.
- **No CI/CD.** Nothing here builds or pushes images, or runs `terraform apply` automatically.
- **No remote state backend.** Local state by default; add one before this stops being a solo
  experiment.
- **No S3/VPC endpoints for Secrets Manager or Bedrock.** The NAT gateway is already the largest
  fixed cost at this scale (see root README) and Confluence Cloud still needs public internet
  egress regardless, so endpoints wouldn't let you drop the NAT -- noted as a future optimization
  in the root README, not built here.

## Gate check

`./validate.sh` is the only "test" this directory has (Terraform, not Python -- not picked up by
`uv run pytest`). Run it after any change to these files, and before every `terraform plan`.
