# EFS for refresh's DATA_DIR. This is the one deviation from the original design sketch, added
# because refresh's own code (services/refresh/src/refresh/orchestrator.py) drives ingest, parse,
# extract, chunk AND embed as subprocesses that hand off state through local files under DATA_DIR
# (data/raw, data/parsed, data/chunks, data/acl/acl.json) -- exactly like scripts/local_stack.sh
# does locally. Fargate's own ephemeral storage does not survive a task restart/redeploy, which
# would silently force a full re-ingest + re-parse + re-extract + re-chunk on every deploy. EFS
# makes refresh's task restartable without losing pipeline state, matching what "the whole index
# lives on this task" implies for a desired_count=1, never-auto-scaled service.
#
# Also holds the sentence-transformers model cache (HF_HOME under the same mount) so embed's model
# load isn't repeated from a cold task -- U6's lazy-load-by-fingerprint logic already skips
# re-embedding unchanged chunks, but the model itself still has to be loaded into memory once
# per process; caching the download avoids re-fetching it from the network each time.
resource "aws_efs_file_system" "data" {
  creation_token = "rag-confluence-refresh-data"
  encrypted      = true

  lifecycle_policy {
    transition_to_ia = "AFTER_30_DAYS"
  }
}

resource "aws_efs_mount_target" "data" {
  for_each        = toset(module.vpc.private_subnets)
  file_system_id  = aws_efs_file_system.data.id
  subnet_id       = each.value
  security_groups = [aws_security_group.efs.id]
}

resource "aws_security_group" "efs" {
  name_prefix = "rag-confluence-efs-"
  vpc_id      = module.vpc.vpc_id

  lifecycle {
    create_before_destroy = true
  }
}

resource "aws_vpc_security_group_ingress_rule" "efs_from_ecs" {
  security_group_id            = aws_security_group.efs.id
  referenced_security_group_id = aws_security_group.ecs_tasks.id
  from_port                    = 2049
  to_port                      = 2049
  ip_protocol                  = "tcp"
  description                  = "Only ECS tasks (in practice, only refresh) mount this filesystem"
}

# Root directory owned by a non-root uid/gid so the refresh container (which should not run as
# root) can write to it; matches the "no secret, no code change" posture elsewhere in this module
# -- refresh's own Dockerfile picks the uid, this just has to agree with it.
resource "aws_efs_access_point" "refresh_data" {
  file_system_id = aws_efs_file_system.data.id

  posix_user {
    uid = 1000
    gid = 1000
  }

  root_directory {
    path = "/data"
    creation_info {
      owner_uid   = 1000
      owner_gid   = 1000
      permissions = "0755"
    }
  }
}
