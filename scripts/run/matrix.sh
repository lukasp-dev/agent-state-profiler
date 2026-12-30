#!/bin/bash
# Matrix: every baseline on one benchmark, one after another in one job. Each baseline is a
# normal run of scripts/run/<benchmark>.sh with its own run directory; a failed baseline does
# not stop the rest. Baselines: Long Context, Mem0, MemGPT (Letta), MemoRAG, HippoRAG2, under
# each benchmark's own method names.
#   MATRIX=beam bash scripts/slurm/submit.sh matrix --model qwen3.8-27b-fp8
#   MATRIX=shopping|physics|ama-bench|beam   ONLY="mem0 memorag" to run a subset
# SMOKE=1: smallest inputs, to check that every combination runs end to end (and keep the runs
# off the run site): ama-bench 1 episode, BEAM 100K chat 1 with 1 question per type; shopping
# and physics have no smaller unit than their one task / one paper.
# Ends with one line "matrix <benchmark> done: <baseline>:<exit code> ..."; exits 1 if any failed.
set -uo pipefail
ASP_ROOT="${ASP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export ASP_ROOT
MATRIX="${MATRIX:?MATRIX=shopping|physics|ama-bench|beam}"
case "$MATRIX" in
    shopping)  ALL="long_context mem0 letta memorag hipporag" ;;
    physics)   ALL="long_context mem0 letta memorag hipporag" ;;
    ama-bench) ALL="longcontext mem0 memgpt memorag hipporag2" ;;
    beam)      ALL="longcontext mem0 memgpt memorag hipporag2" ;;
    *) echo "unknown MATRIX=$MATRIX"; exit 2 ;;
esac
LIST="${ONLY:-$ALL}"

if [[ "${SMOKE:-0}" == 1 ]]; then
    export SAMPLES="${SAMPLES:-1}" SIZE="${SIZE:-100K}" CHATS="${CHATS:-1}" ASP_BEAM_MAX_QUESTIONS="${ASP_BEAM_MAX_QUESTIONS:-1}"
fi

status=()   # "<baseline>:<exit code>" per run
run() {  # run NAME SCRIPT [VAR=VALUE...]
    local name="$1" script="$2"; shift 2
    echo "=== $MATRIX / $name start $(date +%T)"
    env "$@" bash "$ASP_ROOT/scripts/run/$script"
    local rc=$?
    echo "=== $MATRIX / $name exit $rc $(date +%T)"
    status+=("$name:$rc")
}

case "$MATRIX" in
    physics)   run "$LIST" physics.sh BACKENDS="$LIST" ;;   # run/physics.sh loops over backends itself
    shopping)  for b in $LIST; do run "$b" shopping.sh ASP_MEMORY_SYSTEM="$b"; done ;;
    ama-bench) for b in $LIST; do run "$b" ama_bench.sh METHOD="$b"; done ;;
    beam)      for b in $LIST; do run "$b" beam.sh METHOD="$b"; done ;;
esac
echo "=== matrix $MATRIX done: ${status[*]}"
# exit 1 when a baseline failed, so a job can wait on this one (sbatch --dependency=afterok:<id>)
for st in "${status[@]}"; do [[ "${st##*:}" == 0 ]] || exit 1; done
