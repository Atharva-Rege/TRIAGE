#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_common "$@"
DS="${ARGS[0]}"
HEAVY="${ARGS[1]}"
WHAT="${ARGS[2]}"
activate_env scout
run_logged "82_v2_${WHAT}_${DS}_${HEAVY}" python -m triage.cli2 --gpu-pick "$GPU" "$WHAT" --ds "$DS" --heavy "$HEAVY" "${ARGS[@]:3}"
