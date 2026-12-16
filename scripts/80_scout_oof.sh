#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_common "$@"
DS="${ARGS[0]}"
FOLD="${ARGS[1]}"
activate_env scout
run_logged "80_scout_oof_${DS}_fold${FOLD}" python -m triage.cli --gpu "$GPU" oof --ds "$DS" --fold "$FOLD"
