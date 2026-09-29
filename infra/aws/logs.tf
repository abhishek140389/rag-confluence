resource "aws_cloudwatch_log_group" "svc" {
  for_each          = local.services
  name              = "/ecs/rag-confluence/${each.key}"
  retention_in_days = 30
}
