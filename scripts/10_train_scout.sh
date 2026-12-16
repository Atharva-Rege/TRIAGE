#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_common "$@"
DS="${ARGS[0]}"
EXTRA=("${ARGS[@]:1}")
activate_env scout
run_logged "10_train_scout_${DS}${EXTRA[*]:+_conv}" scout --gpu "$GPU" train-scout --ds "$DS" "${EXTRA[@]}"
