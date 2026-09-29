data "aws_iam_policy_document" "ecs_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
  }
}

# One execution role per service, scoped to exactly the secrets that service's task definition
# resolves -- e.g. `llm` and `answer` get none, `retrieve` gets database_url only, `refresh` gets
# both. This is the "only the refresh task gets the Confluence secret" allowlist rule from
# scripts/local_stack.sh's SVC array, expressed as IAM instead of `env -i`.
resource "aws_iam_role" "ecs_execution" {
  for_each           = local.services
  name               = "rag-confluence-exec-${each.key}"
  assume_role_policy = data.aws_iam_policy_document.ecs_assume.json
}

resource "aws_iam_role_policy_attachment" "ecs_execution_managed" {
  for_each   = local.services
  role       = aws_iam_role.ecs_execution[each.key].name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

locals {
  secret_arns = {
    confluence_token = aws_secretsmanager_secret.confluence_token.arn
    database_url     = aws_secretsmanager_secret.database_url.arn
  }
}

resource "aws_iam_role_policy" "ecs_execution_secrets" {
  for_each = { for k, v in local.services : k => v if length(v.secrets) > 0 }
  name     = "secrets-access"
  role     = aws_iam_role.ecs_execution[each.key].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["secretsmanager:GetSecretValue"]
      Resource = [for s in each.value.secrets : local.secret_arns[s]]
    }]
  })
}

# One task role per service (what the running container's own AWS SDK calls use). Only llm's
# gets bedrock:InvokeModel -- boto3's default credential chain picks this role up automatically
# inside the container, per decisions.md C2: same code path as a local AWS_PROFILE, IAM role
# instead of a profile, no AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY anywhere.
resource "aws_iam_role" "ecs_task" {
  for_each           = local.services
  name               = "rag-confluence-task-${each.key}"
  assume_role_policy = data.aws_iam_policy_document.ecs_assume.json
}

resource "aws_iam_role_policy" "llm_bedrock" {
  name = "bedrock-invoke"
  role = aws_iam_role.ecs_task["llm"].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
      Resource = [
        "arn:aws:bedrock:${var.region}::foundation-model/*",
        "arn:aws:bedrock:${var.region}:${data.aws_caller_identity.current.account_id}:inference-profile/*",
      ]
    }]
  })
}

# refresh mounts EFS with IAM authorization (transit encryption is on, see ecs.tf), so its task
# role needs explicit client mount/write/read permission scoped to this one file system.
resource "aws_iam_role_policy" "refresh_efs" {
  name = "efs-access"
  role = aws_iam_role.ecs_task["refresh"].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["elasticfilesystem:ClientMount", "elasticfilesystem:ClientWrite", "elasticfilesystem:ClientRootAccess"]
      Resource = aws_efs_file_system.data.arn
      Condition = {
        StringEquals = {
          "elasticfilesystem:AccessPointArn" = aws_efs_access_point.refresh_data.arn
        }
      }
    }]
  })
}
