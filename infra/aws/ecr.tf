# One repo per service. Each service's own Dockerfile is a thin wrapper around its existing
# `uv run --package rag-<name> python -m <name> serve --port N` command (or, for refresh, its
# scheduler entrypoint) -- no new entrypoint logic needed, same command local_stack.sh already runs.
# Terraform does not build or push images: `docker build` + `docker push` to these repo URLs is a
# separate, manual (or CI) step before `terraform apply` can reference a real image.
resource "aws_ecr_repository" "svc" {
  for_each             = local.services
  name                 = "rag-confluence/${each.key}"
  image_tag_mutability = "IMMUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "svc" {
  for_each   = local.services
  repository = aws_ecr_repository.svc[each.key].name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep last 10 images"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 10
      }
      action = { type = "expire" }
    }]
  })
}
