variable "region" {
  description = "AWS region. Must be an EU region unless LLM_ALLOW_NON_EU=1 (page text includes Finnish content)."
  type        = string
  default     = "eu-west-1"
}

variable "instance_type" {
  description = "Single box running Postgres + all 5 services via Docker Compose. t4g.medium (4GB) is the default: retrieve (torch + bge-small) and refresh's embed child can run at the same time, and t4g.small's 2GB risks an OOM-kill under that overlap even with the swapfile user_data adds. t4g.small works if you accept that risk; never go below it (see decisions.md on the 1GB t4g.micro rejection)."
  type        = string
  default     = "t4g.medium"
}

variable "key_name" {
  description = "Existing EC2 key pair name for SSH access. No key is created or stored by this config."
  type        = string
}

variable "ssh_allowed_cidr" {
  description = "CIDR allowed to reach port 22. Set to your own IP/32."
  type        = string
  validation {
    condition     = var.ssh_allowed_cidr != "0.0.0.0/0"
    error_message = "ssh_allowed_cidr must not be 0.0.0.0/0 -- this security group is the only access control (no login yet)."
  }
}

variable "chat_allowed_cidr" {
  description = "CIDR allowed to reach the chat UI port (8004). Set to your own IP/32 for a single-owner deployment; this project has no login yet (plan.md org-wide roadmap, step 3), so this security group rule is the only access control until then."
  type        = string
  validation {
    condition     = var.chat_allowed_cidr != "0.0.0.0/0"
    error_message = "chat_allowed_cidr must not be 0.0.0.0/0 -- this security group is the only access control (no login yet)."
  }
}

variable "root_volume_gb" {
  description = "gp3 root volume: OS + 4 source-built Docker images (retrieve and refresh each carry a torch install, roughly 8-10GB apiece uncompressed with the uv cache still in the layer) + Postgres data + DATA_DIR. 60GB covers today's corpus with headroom for a few redeploys before `docker image prune` is needed; 30GB fills up within a handful of rebuilds."
  type        = number
  default     = 60
}

variable "bedrock_model_arns" {
  description = "Bedrock ARNs the instance role may invoke. services/llm refuses any model id not starting with eu. (EU cross-region inference profile only, see services/llm/src/llm/__main__.py), so this must include the inference-profile ARN itself (arn:aws:bedrock:<region>:<account-id>:inference-profile/eu.anthropic...) AND the underlying foundation-model ARN in every EU region that profile routes calls to (arn:aws:bedrock:<region>::foundation-model/anthropic...) -- an inference-profile ARN alone gives AccessDeniedException. Include BEDROCK_MODEL_ID_JUDGE's profile too if set. Never \"*\" in a real account."
  type        = list(string)
}
