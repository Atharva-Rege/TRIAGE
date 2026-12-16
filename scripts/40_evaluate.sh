#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_common "$@"
DS="${ARGS[0]}"
activate_env scout
W="$(work_dir)/results/$DS"
mapfile -t ALL < <(scout list-tags --ds "$DS")
READY=()
PENDING=()
for T in "${ALL[@]}"; do
  if [ -f "$W/$T/DONE.json" ] && [ ! -f "$W/$T/NOT_APPLICABLE.json" ]; then READY+=("$T"); else PENDING+=("$T"); fi
done
echo "evaluating ${#READY[@]} complete tags, ${#PENDING[@]} pending or not applicable: ${PENDING[*]}"
if [ ${#READY[@]} -gt 0 ]; then
  run_logged "40_evaluate_$DS" scout --gpu "$GPU" evaluate --ds "$DS" --tags "${READY[@]}"
fi
