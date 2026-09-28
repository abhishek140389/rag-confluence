#!/usr/bin/env bash
# Gate check for this Terraform module: syntax and internal consistency only, no AWS credentials
# needed and no resources touched (init -backend=false, then validate). Run before every apply
# and whenever these .tf files change. Not part of the Python test suites (this directory has no
# Python), so it isn't picked up by `uv run pytest` -- run it directly.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v terraform >/dev/null 2>&1; then
  echo "terraform not installed -- install it (e.g. brew install terraform) before applying this module" >&2
  exit 1
fi

terraform fmt -check -recursive
terraform init -backend=false -input=false
terraform validate
echo "OK: terraform fmt + validate passed"
