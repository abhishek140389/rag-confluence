# Scope: today's single-tenant system only (one Confluence space, one owner principal). The
# org-wide, multi-user, login-required version is a separate later phase (see plan.md "Org-wide
# roadmap") and would change several assumptions here (RETRIEVE_PRINCIPAL becomes per-request,
# the ACL snapshot moves out of a single JSON file into Postgres, etc.) -- do not extend this
# module for that without re-reading that section first.

variable "region" {
  description = "Match the Bedrock EU guard already in services/llm (LLM_ALLOW_NON_EU) -- keep this and Bedrock in the same region."
  type        = string
  default     = "eu-north-1"
}

# --- Confluence (refresh's ingest credentials; the only task that gets these) -------------------

variable "confluence_base_url" {
  description = "e.g. https://your-site.atlassian.net -- matches CONFLUENCE_BASE_URL in .env.example"
  type        = string
}

variable "confluence_email" {
  description = "Account email paired with the API token, matches CONFLUENCE_EMAIL"
  type        = string
}

variable "confluence_space_id" {
  description = "Numeric space id, matches CONFLUENCE_SPACE_ID. ingest refuses to run without it (never syncs the whole site)."
  type        = string
}

variable "confluence_api_token" {
  description = "Supplied at apply time (TF_VAR_confluence_api_token or an interactive prompt), never in a committed tfvars file."
  type        = string
  sensitive   = true
}

# --- Bedrock (llm's model selection) -------------------------------------------------------------

variable "bedrock_model_id" {
  description = "Cross-region inference profile id, e.g. eu.anthropic.claude-haiku-4-5-... Confirm the exact id in the Bedrock console (Model access page) before applying."
  type        = string
}

variable "bedrock_model_id_judge" {
  description = "Optional judge model id (BEDROCK_MODEL_ID_JUDGE). Empty means llm falls back to bedrock_model_id, per services/llm/src/llm/__main__.py."
  type        = string
  default     = ""
}

# --- Per-request principal (single-tenant today; see plan.md before making this per-request) -----

variable "retrieve_principal" {
  description = "RETRIEVE_PRINCIPAL, e.g. account:<owner accountId>. Single principal for the whole index until real login exists."
  type        = string
}

variable "confluence_base_url_for_links" {
  description = "CONFLUENCE_BASE_URL as read by chat for building page links. Usually the same as confluence_base_url."
  type        = string
  default     = ""
}

# --- Extra, non-secret env overrides ---------------------------------------------------------------
# Anything not covered above (ANSWER_TOP, REFRESH_DELTA_INTERVAL_S, LANGSMITH_*, ...) has a working
# default baked into the code (services/*/src/*/__main__.py, refresh's REFRESH_DEFAULTS). Only set
# entries here to override one; an empty map means every service runs on its own code defaults,
# same as an unset var locally.
variable "extra_env" {
  description = "Per-service non-secret env var overrides, e.g. { answer = { ANSWER_TOP = \"8\" } }"
  type        = map(map(string))
  default     = {}
}

# --- Image tags -------------------------------------------------------------------------------
variable "image_tag" {
  description = "Tag to deploy from each service's ECR repo (aws_ecr_repository.svc). Push with this tag before terraform apply -- Terraform does not build or push images."
  type        = string
  default     = "latest"
}
