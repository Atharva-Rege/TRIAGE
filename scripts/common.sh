#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROOT
export TMPDIR="$ROOT/envs/.tmp"
export PIP_CACHE_DIR="$ROOT/envs/.pip_cache"
export CONDA_PKGS_DIRS="$ROOT/envs/.conda_pkgs"
export HF_HOME="$ROOT/envs/.hf_cache"
export TRITON_CACHE_DIR="$ROOT/envs/.triton_cache"
export TORCHINDUCTOR_CACHE_DIR="$ROOT/envs/.inductor_cache"
export MPLCONFIGDIR="$ROOT/envs/.mpl_cache"
export XDG_CACHE_HOME="$ROOT/envs/.cache"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$HF_HOME" "$TRITON_CACHE_DIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$ROOT/logs"
source "$(conda info --base)/etc/profile.d/conda.sh"
activate_env() {
  conda activate "$ROOT/envs/$1"
  export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
}
set_nnunet_paths() {
  export nnUNet_raw="$ROOT/data/$1/raw"
  export nnUNet_preprocessed="$ROOT/data/$1/preprocessed"
  export nnUNet_results="$ROOT/data/$1/results"
  mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"
}
GPU="${GPU:-0}"
ARGS=()
parse_common() {
  ARGS=()
  while [ $# -gt 0 ]; do
    case "$1" in
      --gpu) GPU="$2"; shift 2 ;;
      --gpu=*) GPU="${1#--gpu=}"; shift ;;
      --smoke) export SCOUT_SMOKE=1; shift ;;
      *) ARGS+=("$1"); shift ;;
    esac
  done
  export GPU
}
work_dir() {
  if [ "${SCOUT_SMOKE:-0}" = "1" ]; then echo "$ROOT/smoke"; else echo "$ROOT"; fi
}
logfile() {
  local d
  d="$(work_dir)/logs"
  mkdir -p "$d"
  echo "$d/$1.log"
}
run_logged() {
  local name="$1"
  shift
  local lf
  lf="$(logfile "$name")"
  echo "[$(date '+%F %T')] start $name: $*" | tee -a "$lf"
  "$@" 2>&1 | tee -a "$lf"
  local rc=${PIPESTATUS[0]}
  echo "[$(date '+%F %T')] end $name rc=$rc" | tee -a "$lf"
  return "$rc"
}
only_gpu() {
  local g="${TRIAGE_GPU:-}"
  [ -z "$g" ] && [ -f "$ROOT/configs/gpu.yaml" ] && g="$(sed -n 's/^only: *\([0-9]*\).*/\1/p' "$ROOT/configs/gpu.yaml")"
  if [ -n "$g" ]; then echo "$g"; else nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1; fi
}
