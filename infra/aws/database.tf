# RDS for PostgreSQL with pgvector. See decisions.md "Why pgvector, and why RDS" for the
# comparison against a dedicated vector database.
resource "random_password" "rds_master" {
  length  = 32
  special = false # avoid characters that need URL-escaping in DATABASE_URL
}

resource "aws_security_group" "rds" {
  name_prefix = "rag-confluence-rds-"
  vpc_id      = module.vpc.vpc_id

  lifecycle {
    create_before_destroy = true
  }
}

resource "aws_vpc_security_group_ingress_rule" "rds_from_ecs" {
  security_group_id            = aws_security_group.rds.id
  referenced_security_group_id = aws_security_group.ecs_tasks.id
  from_port                    = 5432
  to_port                      = 5432
  ip_protocol                  = "tcp"
  description                  = "Only ECS tasks reach Postgres, never the public internet -- same principle as scripts/local_stack.sh's port_of() loopback guard, enforced at the network layer instead"
}

resource "aws_db_instance" "pgvector" {
  identifier     = "rag-confluence-pgvector"
  engine         = "postgres"
  engine_version = "16.4"         # any RDS Postgres engine version that ships pgvector >= 0.8 works; check the RDS extension support matrix before picking a version -- U7's hnsw.iterative_scan setting needs >= 0.8 (0.8.6 is what's tested locally)
  instance_class = "db.t4g.micro" # 2 vCPU (burstable) / 1 GB; smallest RDS Postgres tier that still runs pgvector, right-sized for a learning-project corpus (dozens of pages, ~150 chunks). Move to db.t4g.small/medium once the corpus or QPS actually grows -- see decisions.md sizing note.

  allocated_storage     = 20
  storage_type          = "gp3"
  max_allocated_storage = 100 # autoscale storage up to 100GB before anyone has to think about it

  db_name  = "rag"
  username = "rag_app" # NOT the RDS master user: this role gets CONNECT + the usual DML grants only, never database ownership -- U7 already confirmed the app role doesn't need ownership for the per-connection `SET hnsw.iterative_scan` libs/rag_store issues.
  password = random_password.rds_master.result

  vpc_security_group_ids = [aws_security_group.rds.id]
  db_subnet_group_name   = module.vpc.database_subnet_group_name

  # pgvector is a built-in RDS extension (CREATE EXTENSION vector) -- no custom parameter group
  # needed to install it. hnsw.iterative_scan is a per-connection SET issued by libs/rag_store's
  # open_store(), not a database-level setting, so no parameter group change is needed for that
  # either (confirmed in U7: ALTER DATABASE ... SET needs ownership and fails on RDS; the
  # per-connection SET the app actually uses does not need it and works unchanged).

  backup_retention_period   = 7
  skip_final_snapshot       = false
  final_snapshot_identifier = "rag-confluence-pgvector-final"
  deletion_protection       = true # this is where the whole index lives; require an explicit `terraform destroy` override before this can be removed

  apply_immediately = false
}
