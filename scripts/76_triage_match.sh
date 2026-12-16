#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_common "$@"
DS="${ARGS[0]}"
HEAVY="${ARGS[1]}"
ROUTER="${ARGS[2]}"
activate_env scout
run_logged "76_triage_match_${DS}_${HEAVY}_${ROUTER}" python -m triage.cli test-match --ds "$DS" --heavy "$HEAVY" --router "$ROUTER" "${ARGS[@]:3}"
