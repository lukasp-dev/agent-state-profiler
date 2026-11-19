#!/bin/bash
# Submit run_physics.sh, run_shopping.sh or run_ama_bench.sh as a Slurm job.
# Cluster flags (account, partition, GPU) come from ASP_SLURM_ARGS in configs/site.env.
#   bash scripts/submit_slurm.sh physics|shopping|ama-bench [extra sbatch flags]
#   BACKENDS="bm25 mem0" bash scripts/submit_slurm.sh physics --time=02:00:00
set -euo pipefail
ASP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKLOAD="${1:?usage: submit_slurm.sh physics|shopping|ama-bench [sbatch flags]}"; shift
case "$WORKLOAD" in physics|shopping|ama-bench) ;; *) echo "unknown workload $WORKLOAD"; exit 2 ;; esac
SCRIPT="run_${WORKLOAD//-/_}.sh"
site="${ASP_SITE:-$ASP_ROOT/configs/site.env}"
[[ -f "$site" ]] && { set -a; . "$site"; set +a; }
: "${ASP_RUNS_DIR:=$ASP_ROOT/runs}"
mkdir -p "$ASP_RUNS_DIR"
# Slurm runs a copy of the script, so pass the repo root explicitly.
# shellcheck disable=SC2086
sbatch --job-name="asp-$WORKLOAD" --output="$ASP_RUNS_DIR/slurm-%j.log" \
    --export=ALL,ASP_ROOT="$ASP_ROOT" ${ASP_SLURM_ARGS:-} "$@" \
    "$ASP_ROOT/scripts/$SCRIPT"
