#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
parse_common "$@"
DS="${ARGS[0]}"
activate_env scout
run_logged "81_miss_tables_${DS}" python -c "
import time
from triage.fit2 import run_tables
run_tables('$DS', lambda m: print(time.strftime('[%H:%M:%S]'), m, flush=True))
"
