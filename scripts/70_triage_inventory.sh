#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_common "$@"
DS="${ARGS[0]}"
activate_env scout
run_logged "70_triage_inventory_$DS" python -m triage.cli inventory --ds "$DS"
