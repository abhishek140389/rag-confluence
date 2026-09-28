output "ecr_repository_urls" {
  description = "Push images here (docker push <url>:<image_tag>) before the first apply that creates ECS services can start healthy tasks."
  value       = { for k, v in aws_ecr_repository.svc : k => v.repository_url }
}

output "rds_endpoint" {
  value = aws_db_instance.pgvector.address
}

output "cluster_name" {
  value = aws_ecs_cluster.this.name
}

output "service_connect_namespace" {
  value = aws_service_discovery_http_namespace.this.name
}

output "cloudwatch_log_groups" {
  value = { for k, v in aws_cloudwatch_log_group.svc : k => v.name }
}
