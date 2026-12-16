#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_common "$@"
DS="${ARGS[0]}"
HEAVY="${ARGS[1]}"
activate_env scout
run_logged "73_triage_fit_${DS}_${HEAVY}" python -m triage.cli fit --ds "$DS" --heavy "$HEAVY" "${ARGS[@]:2}"
