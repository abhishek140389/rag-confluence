# Single-box deployment: one EC2 instance runs pgvector (the same infra/docker-compose.yml image) plus
# all 5 app services (retrieve, llm, answer, chat, refresh) via Docker Compose, built from the per-service
# Dockerfiles in docker/ (depends on PR #52 merging first: RAG_BIND_HOST + Dockerfile.workspace-service,
# Dockerfile.retrieve, Dockerfile.refresh -- without RAG_BIND_HOST, a container-networked service can't be
# reached from any other container, see that PR's commit message).
#
# Deliberately NOT this shape: no ECS, no Fargate, no RDS, no ALB, no NAT gateway, no EFS. Those are designed
# and Terraform-validated in infra/aws/ (issue #41, PR #51) as a later phase for when multi-instance scaling
# or managed-service operational burden actually matters. See decisions.md "Why EC2 first, ECS/RDS later"
# for the full cost/ops tradeoff. No AWS resources are created by writing this file; `terraform apply` is a
# manual, explicit step the owner runs themselves.

terraform {
  required_version = ">= 1.5"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.region
}

# SSM's own published parameter, not a name-filtered search: al2023-ami-*-arm64 also matches the
# minimal and ECS-optimized variants, so most_recent on a wildcard filter can silently pick the wrong
# one. This parameter always resolves to the standard, non-minimal AL2023 ARM64 AMI.
data "aws_ssm_parameter" "al2023_arm" {
  name = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-arm64"
}

data "aws_vpc" "default" {
  default = true
}

# default-for-az (not an unordered .ids[0]) so re-running plan never shuffles which subnet an existing
# instance would move to.
data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
  filter {
    name   = "default-for-az"
    values = ["true"]
  }
}

resource "aws_security_group" "app" {
  name        = "rag-confluence-ec2"
  description = "SSH (restricted) and chat UI (restricted) only. No ingress open to 0.0.0.0/0 -- this project has no login yet, so the security group IS the access control."
  vpc_id      = data.aws_vpc.default.id

  ingress {
    description = "SSH, operator IP only"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = [var.ssh_allowed_cidr]
  }

  ingress {
    description = "chat UI, owner IP only (single-tenant, no auth yet)"
    from_port   = 8004
    to_port     = 8004
    protocol    = "tcp"
    cidr_blocks = [var.chat_allowed_cidr]
  }

  egress {
    description = "Bedrock (EU), Confluence Cloud, dnf/docker-hub/HF model downloads, the operators manual git clone over SSH"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = { Project = "rag-confluence", ManagedBy = "terraform" }
}

data "aws_iam_policy_document" "instance_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "instance" {
  name               = "rag-confluence-ec2-instance"
  assume_role_policy = data.aws_iam_policy_document.instance_assume.json
  tags               = { Project = "rag-confluence" }
}

# Bedrock only. No S3, no ECR, no Secrets Manager -- images build from source on the box (operator clones
# manually, then docker compose build), and the Confluence token / DATABASE_URL live in a .env file the
# operator places on the instance once (scp), not in any AWS secret store. That's a real tradeoff for a
# single-owner box, documented in decisions.md: rotating the token means re-placing the file, not an API
# call. Note this role is reachable from EVERY container on the box via IMDS (metadata_options below), not
# scoped per-service the way PR #51's ECS task roles are -- acceptable at one box, one owner; revisit if
# this ever runs code you didn't write yourself.
data "aws_iam_policy_document" "bedrock_invoke" {
  statement {
    actions   = ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
    resources = var.bedrock_model_arns
  }
}

resource "aws_iam_role_policy" "bedrock" {
  name   = "bedrock-invoke"
  role   = aws_iam_role.instance.id
  policy = data.aws_iam_policy_document.bedrock_invoke.json
}

resource "aws_iam_instance_profile" "instance" {
  name = "rag-confluence-ec2-instance"
  role = aws_iam_role.instance.name
}

resource "aws_instance" "app" {
  ami                    = data.aws_ssm_parameter.al2023_arm.value
  instance_type          = var.instance_type
  key_name               = var.key_name
  subnet_id              = data.aws_subnets.default.ids[0]
  vpc_security_group_ids = [aws_security_group.app.id]
  iam_instance_profile   = aws_iam_instance_profile.instance.name

  # IMDSv2 required, hop limit 2 (not the instance-only default of 1): a bridge-networked container is
  # one extra network hop from IMDS, and llm's boto3 credential lookup runs inside one. Explicit, not
  # relied on as an AMI default, since an account-level IMDS setting or a different AMI could change it.
  metadata_options {
    http_tokens                 = "required"
    http_put_response_hop_limit = 2
  }

  root_block_device {
    volume_type           = "gp3"
    volume_size           = var.root_volume_gb
    delete_on_termination = true # single box, no snapshot/backup story yet -- see decisions.md known gap
    encrypted             = true
  }

  user_data = file("${path.module}/user_data.sh.tmpl")

  # The AMI is an SSM parameter that moves forward on its own schedule, and user_data is applied only at
  # first boot anyway. Without this, routine plans (e.g. just widening an allowed CIDR) can pick up a
  # newer AMI value and force-replace the instance, deleting pgdata/ragdata/.env with it (root_block_device
  # has delete_on_termination = true, and there's no backup -- see decisions.md known gap). Update the AMI
  # deliberately (remove this line, apply, re-add it) when actually intending to replace the box.
  lifecycle {
    ignore_changes = [ami, user_data]
  }

  tags = { Project = "rag-confluence", ManagedBy = "terraform" }
}

resource "aws_eip" "app" {
  instance = aws_instance.app.id
  domain   = "vpc"
  tags     = { Project = "rag-confluence" }
}

output "public_ip" {
  value       = aws_eip.app.public_ip
  description = "Stable address: chat UI at http://<public_ip>:8004, SSH at <public_ip>:22. No TLS/domain yet -- see decisions.md known gap."
}

output "ssh_command" {
  value = "ssh -i <your-key.pem> ec2-user@${aws_eip.app.public_ip}"
}
