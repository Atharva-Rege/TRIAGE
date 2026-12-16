#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_common "$@"
DS="${ARGS[0]}"
HEAVY="${ARGS[1]}"
activate_env scout
run_logged "74_triage_val_${DS}_${HEAVY}" python -m triage.cli run --ds "$DS" --heavy "$HEAVY" --tag val "${ARGS[@]:2}"
