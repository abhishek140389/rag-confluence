resource "aws_ecs_cluster" "this" {
  name = "rag-confluence"

  service_connect_defaults {
    namespace = aws_service_discovery_http_namespace.this.arn
  }
}

# Mirrors scripts/local_stack.sh's SVC array: name, port, cpu/memory, which secrets each one gets.
# Bedrock credentials are NOT listed as a secret anywhere: the boto3 default credential chain
# picks up llm's task IAM role automatically (decisions.md C2).
#
# No auto-scaling: this is a learning-project corpus with near-zero real traffic, so a fixed
# desired_count=1 per service (see aws_ecs_service below) costs less than provisioning for load
# that doesn't exist. cpu/memory are each the smallest Fargate-valid combination that still holds
# the workload: 256 (.25 vCPU) is the Fargate minimum; memory is bumped only where a service
# actually loads a model into it.
locals {
  services = {
    # retrieve loads the bge-small sentence-transformers model (~130MB) to encode queries; 512MB
    # is enough headroom for that plus Python/uvicorn overhead at this cpu tier.
    retrieve = { cpu = 256, memory = 512, port = 8001, secrets = ["database_url"] }
    llm      = { cpu = 256, memory = 512, port = 8002, secrets = [] } # HTTP + boto3 only, no model in-process
    answer   = { cpu = 256, memory = 512, port = 8003, secrets = [] } # HTTP fan-out to retrieve/llm only
    chat     = { cpu = 256, memory = 512, port = 8004, secrets = [] } # candidate for Lambda instead, see README "Deployment shape"
    # refresh sequentially runs ingest, parse, extract, chunk AND embed as subprocesses
    # (services/refresh/src/refresh/orchestrator.py CHILD_KEYS includes "embed"), so it's the one
    # service that needs real headroom: it loads the same embedding model as retrieve, plus
    # extract's OCR/PDF/DOCX parsing, one stage at a time (never concurrently with itself).
    refresh = { cpu = 512, memory = 1024, port = 8005, secrets = ["confluence_token", "database_url"] }
  }

  # Structural env each service needs to find the others / its own config. Anything tunable
  # that already has a working code default (ANSWER_TOP, REFRESH_DELTA_INTERVAL_S, LANGSMITH_*,
  # ...) is deliberately left out here -- set it via var.extra_env instead of hardcoding every
  # knob the code already defaults sensibly.
  base_env = {
    retrieve = {
      RETRIEVE_PRINCIPAL = var.retrieve_principal
    }
    llm = merge(
      {
        AWS_REGION       = var.region
        BEDROCK_MODEL_ID = var.bedrock_model_id
      },
      var.bedrock_model_id_judge != "" ? { BEDROCK_MODEL_ID_JUDGE = var.bedrock_model_id_judge } : {}
    )
    answer = {
      RETRIEVE_URL = "http://retrieve:${local.services["retrieve"].port}"
      LLM_URL      = "http://llm:${local.services["llm"].port}"
    }
    chat = {
      ANSWER_URL          = "http://answer:${local.services["answer"].port}"
      CONFLUENCE_BASE_URL = coalesce(var.confluence_base_url_for_links != "" ? var.confluence_base_url_for_links : null, var.confluence_base_url)
    }
    refresh = {
      CONFLUENCE_BASE_URL = var.confluence_base_url
      CONFLUENCE_EMAIL    = var.confluence_email
      CONFLUENCE_SPACE_ID = var.confluence_space_id
      DATA_DIR            = "/data"
      HF_HOME             = "/data/.cache/huggingface"
    }
  }

  merged_env = { for k, v in local.services : k => merge(local.base_env[k], lookup(var.extra_env, k, {})) }
}

resource "aws_ecs_task_definition" "svc" {
  for_each                 = local.services
  family                   = "rag-confluence-${each.key}"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = each.value.cpu
  memory                   = each.value.memory
  execution_role_arn       = aws_iam_role.ecs_execution[each.key].arn
  task_role_arn            = aws_iam_role.ecs_task[each.key].arn

  dynamic "volume" {
    for_each = each.key == "refresh" ? [1] : []
    content {
      name = "data"
      efs_volume_configuration {
        file_system_id     = aws_efs_file_system.data.id
        transit_encryption = "ENABLED"
        authorization_config {
          access_point_id = aws_efs_access_point.refresh_data.id
          iam             = "ENABLED"
        }
      }
    }
  }

  container_definitions = jsonencode([{
    name = each.key
    # Build and push to this repo before applying: `docker build -t <repo_url>:${var.image_tag} .`
    # then `docker push`. Terraform never builds or pushes images.
    image = "${aws_ecr_repository.svc[each.key].repository_url}:${var.image_tag}"

    portMappings = [{
      containerPort = each.value.port
      protocol      = "tcp"
      name          = each.key # Service Connect's port_name must match this
    }]

    environment = [for k, v in local.merged_env[each.key] : { name = k, value = v }]

    secrets = [
      for s in each.value.secrets : {
        name      = s == "confluence_token" ? "CONFLUENCE_API_TOKEN" : "DATABASE_URL"
        valueFrom = local.secret_arns[s]
      }
    ]

    mountPoints = each.key == "refresh" ? [{
      sourceVolume  = "data"
      containerPath = "/data"
      readOnly      = false
    }] : []

    logConfiguration = {
      logDriver = "awslogs"
      options = {
        "awslogs-group"         = aws_cloudwatch_log_group.svc[each.key].name
        "awslogs-region"        = var.region
        "awslogs-stream-prefix" = each.key
      }
    }
  }])
}

# Every service pinned at desired_count=1, no auto-scaling (see locals.services comment above).
# refresh in particular must never be scaled past 1 regardless: its lock
# (services/refresh/src/refresh's flock-based state file under DATA_DIR) only works with exactly
# one instance. If this project ever needs to scale refresh, swap that lock for libs/rag_store's
# try_advisory_lock (already built and tested in U6/U7) BEFORE raising desired_count, not after.
resource "aws_ecs_service" "svc" {
  for_each        = local.services
  name            = each.key
  cluster         = aws_ecs_cluster.this.id
  task_definition = aws_ecs_task_definition.svc[each.key].arn
  desired_count   = 1
  launch_type     = "FARGATE"

  network_configuration {
    subnets          = module.vpc.private_subnets
    security_groups  = [aws_security_group.ecs_tasks.id]
    assign_public_ip = false
  }

  service_connect_configuration {
    enabled = true
    service {
      port_name      = each.key
      discovery_name = each.key
      client_alias {
        port     = each.value.port
        dns_name = each.key
      }
    }
  }

  deployment_maximum_percent         = each.key == "refresh" ? 100 : 200
  deployment_minimum_healthy_percent = each.key == "refresh" ? 0 : 100
}
