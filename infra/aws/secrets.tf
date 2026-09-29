# Confluence token and the DB password never touch an image, a task definition's plain env, or a
# log line. ECS resolves these into the container's env at start, the same "never in git, never
# logged" rule the local .env.example already documents.
resource "aws_secretsmanager_secret" "confluence_token" {
  name = "rag-confluence/confluence-api-token"
}
resource "aws_secretsmanager_secret_version" "confluence_token" {
  secret_id     = aws_secretsmanager_secret.confluence_token.id
  secret_string = var.confluence_api_token
}

resource "aws_secretsmanager_secret" "database_url" {
  name = "rag-confluence/database-url"
}
resource "aws_secretsmanager_secret_version" "database_url" {
  secret_id     = aws_secretsmanager_secret.database_url.id
  secret_string = "postgresql+asyncpg://rag_app:${random_password.rds_master.result}@${aws_db_instance.pgvector.address}:5432/rag"
}
