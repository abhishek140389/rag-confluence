# One VPC. Public subnets exist only for the NAT gateway's IGW route; nothing is deployed
# into them (no public-facing service today -- see README "Known limits", loopback-only still
# holds, just enforced at the network layer here instead of by binding to 127.0.0.1). RDS, EFS
# and every ECS task live in private subnets with no public IP.
module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "~> 5.0"
  name    = "rag-confluence"
  cidr    = "10.20.0.0/16"

  azs             = ["${var.region}a", "${var.region}b"]
  public_subnets  = ["10.20.1.0/24", "10.20.2.0/24"]
  private_subnets = ["10.20.101.0/24", "10.20.102.0/24"]

  create_database_subnet_group = true
  database_subnets             = ["10.20.201.0/24", "10.20.202.0/24"]

  enable_nat_gateway = true # private-subnet tasks need this to reach Confluence Cloud and Bedrock over the internet
  single_nat_gateway = true # one NAT is enough at this traffic level (see README cost table); two AZs of NAT is the first thing to add back if this ever goes multi-region
}

# Service Connect namespace: gives each ECS service a stable internal DNS name
# (e.g. http://retrieve:8001) inside the mesh, replacing the 127.0.0.1:PORT URLs
# scripts/local_stack.sh wires up locally. Same *_URL contract (services/*/src/*/__main__.py
# read RETRIEVE_URL/LLM_URL/ANSWER_URL unchanged), only the value moves from loopback to
# a private DNS name -- no code change on any service.
resource "aws_service_discovery_http_namespace" "this" {
  name        = "rag-confluence"
  description = "ECS Service Connect namespace for rag-confluence"
}

resource "aws_security_group" "ecs_tasks" {
  name_prefix = "rag-confluence-ecs-"
  vpc_id      = module.vpc.vpc_id

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"] # tasks need outbound to Confluence Cloud and Bedrock; a VPC endpoint for Bedrock/Secrets Manager would tighten this but NAT is already paid for regardless (Confluence Cloud is still public internet), so not built here -- see README cost note
  }

  lifecycle {
    create_before_destroy = true
  }
}

# Tasks talk to each other over Service Connect on their own service ports; the mesh proxy
# runs inside each task's network namespace, so intra-mesh traffic doesn't need a separate
# ingress rule here -- only cross-SG traffic (RDS, EFS) does, defined next to those resources.
resource "aws_vpc_security_group_ingress_rule" "ecs_tasks_self" {
  security_group_id            = aws_security_group.ecs_tasks.id
  referenced_security_group_id = aws_security_group.ecs_tasks.id
  ip_protocol                  = "-1"
  description                  = "Allow all traffic between ECS tasks (Service Connect proxy ports are dynamic)"
}
