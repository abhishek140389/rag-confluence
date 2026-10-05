# EC2 deployment (Phase 1: low-cost, single box)

Why this exists alongside `infra/aws/` (ECS/Fargate + RDS, issue #41, PR #51): that design is correct and
Terraform-validated, but its NAT gateway alone is ~$35-37/mo, the single largest fixed cost in that plan and
one that doesn't shrink with rightsizing. This directory is the cheaper alternative for a single-tenant
learning project, kept as Phase 1; the ECS/RDS design is Phase 2, for whenever multi-instance scaling or
offloading Postgres/container operations to managed services actually matters. See `decisions.md` ("Why
EC2 first, ECS/RDS later") for the full reasoning.

**What this is**: one EC2 instance running Postgres (pgvector) plus all 5 app services via Docker Compose,
built from the per-service Dockerfiles in `docker/` (PR #52). No ECS, no RDS, no ALB, no NAT gateway, no
EFS, no Secrets Manager.

**Usage pattern: demo-only, not always-on.** This box is stopped between demos, not running continuously --
EC2 bills compute by the second, so a stopped instance costs nothing beyond storage and the IP (below). Data
on the gp3 volume (Postgres, `DATA_DIR`) survives a stop/start cycle untouched; nothing needs re-ingesting.

**Cost estimate** (eu-west-1, on-demand, 2026-10 pricing, no AWS resources created by this file):
| Item | Monthly |
|---|---|
| gp3 60GB root volume (accrues whether the instance is running or stopped) | ~$4.80 |
| Elastic IP (AWS charges for any public IPv4 since Feb 2024, running or stopped, no way around it with a stable IP) | ~$3.65 |
| `t4g.medium` compute, ~10 demo-hours/mo at ~$0.034/hr on-demand | ~$0.34 |
| **Total, demo-only usage** | **~$9/mo** |
| *(for reference: `t4g.medium` running 24/7 instead)* | *(~$33-35/mo)* |

At this usage pattern the instance-size choice barely affects cost (the small/medium compute-hour
difference is pennies per demo), so `t4g.medium` stays the default for RAM headroom -- `t4g.small` (2GB)
would save essentially nothing here while still risking an OOM-kill if retrieve's embedding model and
refresh's embed child ever overlap mid-demo. `t4g.micro` (1GB) remains rejected outright regardless of
uptime pattern: `bge-small` plus torch alone is tight in 1GB.

## Demo start/stop workflow

`refresh`'s own scheduler (not something built for this) already forces an ACL resync as the very first
job on every start (`services/refresh/src/refresh/orchestrator.py`'s priority order: startup acl > acl's own
grid > reindex > delta), with a content delta following about `REFRESH_DELTA_OFFSET_S` (default 150s) later.
So every stop/start cycle, not just the first ever, re-syncs ACLs and catches up on any Confluence edits that
happened while the box was stopped -- there's nothing demo-specific to build here, just a wait before the
demo starts:

```
# before a demo
aws ec2 start-instances --instance-ids <id>
ssh ec2-user@<public_ip> 'cloud-init status --wait'   # only matters on true first boot
# wait for refresh to settle (systemd unit + the stack come up automatically on instance boot)
until ssh ec2-user@<public_ip> \
    'docker compose -f /opt/rag-confluence/repo/infra/aws-ec2/docker-compose.ec2.yml --env-file /opt/rag-confluence/.env exec -T refresh curl -s http://localhost:8005/status' \
    | grep -q '"state": *"ok"'; do sleep 10; done
# demo

# after a demo
aws ec2 stop-instances --instance-ids <id>
```

A stopped instance keeps its public IP only if it's an Elastic IP (as configured here) -- a plain
auto-assigned public IP is released on stop and a new one is assigned on the next start, which would also
still be billed the same way per the Feb 2024 pricing change, so there's no cost reason to prefer one over
the other; the EIP is kept here purely so the address doesn't change between demos.

## Apply steps

1. `terraform init`
2. Look up the Bedrock ARNs you need (console, or `aws bedrock list-inference-profiles` /
   `list-foundation-models`) and your own public IP (`curl ifconfig.me`). `services/llm` refuses any model
   id not starting with `eu.` (an EU cross-region inference profile), so Bedrock calls always go through
   one -- you need BOTH ARNs, not just one:
   - the inference profile itself: `arn:aws:bedrock:eu-west-1:<account-id>:inference-profile/eu.anthropic.claude-haiku-4-5-...`
   - the underlying foundation model, in every EU region that profile can route to: `arn:aws:bedrock:eu-west-1::foundation-model/anthropic.claude-haiku-4-5-...` (and `eu-central-1`'s equivalent, etc.)
   - include `BEDROCK_MODEL_ID_JUDGE`'s profile too if you set one. A foundation-model ARN alone gives `AccessDeniedException` -- `services/llm`'s own error message says so.
3. `terraform plan \
     -var key_name=<your-ec2-key-pair> \
     -var ssh_allowed_cidr=<your.ip.here>/32 \
     -var chat_allowed_cidr=<your.ip.here>/32 \
     -var 'bedrock_model_arns=["arn:...:inference-profile/eu...", "arn:...:foundation-model/anthropic..."]'`
4. Review the plan. `terraform apply` with the same vars when ready -- this is the one step that actually
   creates billable resources; nothing before it does.
5. **First boot** (cloud-init installs Docker, a swapfile, log rotation, and the systemd unit -- it does
   NOT clone the repo or start the stack, both of which need secrets this config will not hold or write
   anywhere Terraform/IMDS could leak them):
   ```
   # wait for cloud-init to actually finish before doing anything else
   ssh ec2-user@<public_ip> 'cloud-init status --wait'

   # clone (this repo is private -- use your own PAT or forward your SSH agent: ssh -A ...)
   ssh ec2-user@<public_ip> 'git clone --branch main --depth 1 https://<token>@github.com/abhishek140389/rag-confluence.git /opt/rag-confluence/repo'

   # .env with real values, from your own machine -- keep it out of git and chmod it down on the box
   scp .env ec2-user@<public_ip>:/opt/rag-confluence/.env
   ssh ec2-user@<public_ip> 'chmod 600 /opt/rag-confluence/.env'

   ssh ec2-user@<public_ip> 'sudo systemctl start rag-confluence'
   ```
   The `.env` needs at least: `AWS_REGION` (an `eu-` region), `BEDROCK_MODEL_ID` (an `eu.` inference
   profile id), `CONFLUENCE_BASE_URL`/`CONFLUENCE_EMAIL`/`CONFLUENCE_API_TOKEN`/`CONFLUENCE_SPACE_ID`,
   `ACL_PSEUDONYM_KEY`. See the repo root's `.env.example` for the full list.
6. First start builds 4 images from source (several minutes). `curl http://<public_ip>:8004` (from an IP
   that matches `chat_allowed_cidr`) once it's up.
7. `refresh`'s own scheduler runs `acl` as its first job automatically on start (see
   `services/refresh/src/refresh/orchestrator.py`) -- no manual ingest step needed. To check or force one:
   ```
   ssh ec2-user@<public_ip> 'cd /opt/rag-confluence/repo && docker compose -f infra/aws-ec2/docker-compose.ec2.yml --env-file /opt/rag-confluence/.env exec refresh uv run --frozen --package rag-refresh python -m refresh run-once --job acl'
   ```
   (`run-once` goes through refresh's own per-job flock; calling `ingest` directly inside the container
   would bypass that lock and can race the scheduler's own startup job.)

## Redeploying new code

```
ssh ec2-user@<public_ip>
cd /opt/rag-confluence/repo && git pull
sudo systemctl restart rag-confluence   # re-runs `docker compose up -d --build`, rebuilds changed images only
docker image prune -f                   # old image layers accumulate fast with torch in 2 of the 4 images -- see root_volume_gb note
```

No CI/CD pipeline here (that's issue #53, scoped for the ECS phase) -- this is a manual `git pull` + restart,
appropriate for a single-owner box with infrequent deploys.

## Known gaps, deliberately not solved by Phase 1

- **No TLS, no domain.** Chat UI is plain HTTP on a raw IP, restricted by security group to the owner's own
  IP. Fine for personal use, wrong for anyone else to use even if invited -- OAuth login (org-wide roadmap
  step 3) should come with TLS, not before.
- **No backup.** `delete_on_termination = true` on the root volume, no snapshot schedule. Acceptable because
  the real source of truth is Confluence itself; `data/` and the pgvector index are a rebuildable cache
  (`refresh rebuild`), not a system of record. Worth an EBS snapshot lifecycle policy before this box holds
  anything irreplaceable. `main.tf` pins the AMI (`lifecycle { ignore_changes = [ami, user_data] }`)
  specifically so a routine `plan`/`apply` (e.g. widening an allowed CIDR) can never silently replace the
  instance and delete this data as a side effect -- updating the AMI is a deliberate, separate step.
- **No secrets rotation story.** Rotating the Confluence token means `scp`-ing a new `.env` and restarting,
  by hand. Fine at one operator; revisit if this box is ever shared.
- **Single point of failure, by design.** One instance, one disk, one lock file for `refresh`. This is the
  explicit tradeoff for the cost savings -- the ECS phase exists for when that's no longer acceptable.
- **Images build from source on the box, no registry.** Simpler and free (no ECR), but means every
  `git pull` + restart pays a local Docker build, and old layers accumulate (`docker image prune` in the
  redeploy steps). `retrieve` and `refresh` each carry a torch install; size `root_volume_gb` accordingly.
- **No OS patching story.** The AMI is pinned (see "No backup" above) for stability, which also means
  security patches don't arrive automatically. Updating the AMI and OS packages is a manual, occasional
  task, not automated here.
- **Every container can reach the Bedrock IAM role via IMDS**, not just `llm` -- one instance role, not
  scoped per-service the way PR #51's ECS task roles are. Acceptable at one box running only this project's
  own code; revisit if that's ever not true.
- **Log rotation is handled** (`/etc/docker/daemon.json`, 10MB x 3 files per container), but there's no
  shipping anywhere (no CloudWatch) -- `docker compose logs` on the box is the only way to see them.
