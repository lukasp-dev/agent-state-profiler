#!/bin/bash
# Submit run_physics.sh, run_shopping.sh or run_ama_bench.sh as a Slurm job.
# Cluster flags (account, partition, GPU) come from ASP_SLURM_ARGS in configs/site.env.
#   bash scripts/submit_slurm.sh physics|shopping|ama-bench [--model NAME] [extra sbatch flags]
#   bash scripts/submit_slurm.sh shopping --model gpt-oss-120b -q inferno
#   BACKENDS="bm25 mem0" bash scripts/submit_slurm.sh physics --time=02:00:00
#   bash scripts/submit_slurm.sh --models        # list downloaded models and their presets
#
# --model NAME: a directory under the models directory (ASP_MODELS_DIR, default the one
# holding ASP_LLM_MODEL) or a path. It sets ASP_LLM_MODEL and that model's preset below;
# any variable already set on the command line wins over the preset. Without --model the
# job uses ASP_LLM_MODEL from site.env and no preset (the old behaviour).
# Download models with scripts/download_model.sh.
set -euo pipefail
ASP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Variables already in the environment win over site.env (same rule as load_site in lib.sh).
site="${ASP_SITE:-$ASP_ROOT/configs/site.env}"
if [[ -f "$site" ]]; then
    kept=()
    for v in $(grep -oE '^[A-Za-z_][A-Za-z0-9_]*=' "$site" | tr -d =); do
        [[ -n "${!v+x}" ]] && kept+=("$v=${!v}")
    done
    set -a; . "$site"; set +a
    for v in "${kept[@]}"; do export "$v"; done
fi
: "${ASP_RUNS_DIR:=$ASP_ROOT/runs}"
MODELS="${ASP_MODELS_DIR:-$(dirname "${ASP_LLM_MODEL:-/nonexistent/x}")}"

# preset NAME: print the defaults for a model (baseline settings decided for the paper runs)
preset() {
    case "$(basename "$1" | tr '[:upper:]' '[:lower:]')" in
        qwen3-32b*)  echo "THINKING=agent ASP_MAX_MODEL_LEN=131072 ASP_AGENT_MAX_TOKENS=16384 ASP_MEMORY_MAX_TOKENS=8192" ;;
        gpt-oss*)    echo "ASP_MAX_MODEL_LEN=131072 ASP_AGENT_MAX_TOKENS=16384 ASP_AGENT_REASONING_EFFORT=high ASP_MEMORY_MAX_TOKENS=8192 ASP_MEMORY_REASONING_EFFORT=low" ;;
        qwen3.8-27b*) echo "THINKING=agent ASP_MAX_MODEL_LEN=131072 ASP_AGENT_MAX_TOKENS=16384 ASP_MEMORY_MAX_TOKENS=8192 ASP_LLM_NATIVE_LEN=262144 ASP_LLM_NAME=Qwen/Qwen3.8-27B ASP_LLM_EXTRA_ARGS=--language-model-only" ;;
        *)           echo "" ;;
    esac
}

if [[ "${1:-}" == --models ]]; then
    for d in "$MODELS"/*/; do
        [[ -f "$d/config.json" ]] || continue
        n=$(basename "$d"); printf '%-24s %6s  %s\n' "$n" "$(du -sh "$d" 2>/dev/null | cut -f1)" "$(preset "$n")"
    done
    exit 0
fi

WORKLOAD="${1:?usage: submit_slurm.sh physics|shopping|ama-bench|label [--model NAME] [sbatch flags]}"; shift
case "$WORKLOAD" in physics|shopping|ama-bench|label) ;; *) echo "unknown workload $WORKLOAD"; exit 2 ;; esac
SCRIPT="run_${WORKLOAD//-/_}.sh"

model=""
if [[ "${1:-}" == --model ]]; then
    model="${2:?--model needs a name}"; shift 2
elif [[ "${1:-}" == --model=* ]]; then
    model="${1#--model=}"; shift
fi
jobname="asp-$WORKLOAD"
if [[ -n "$model" ]]; then
    path="$model"; [[ -d "$path" ]] || path="$MODELS/$model"
    [[ -f "$path/config.json" ]] || { echo "model not found: $model (looked in $MODELS; see --models)"; exit 2; }
    export ASP_LLM_MODEL="$(cd "$path" && pwd)"
    for kv in $(preset "$path"); do
        k="${kv%%=*}"; [[ -n "${!k+x}" ]] || export "$kv"     # command line wins
    done
    export RUN_LABEL="${RUN_LABEL:-$(basename "$ASP_LLM_MODEL")}"
    jobname="asp-$WORKLOAD-$(basename "$ASP_LLM_MODEL")"
    echo "model $ASP_LLM_MODEL ($(preset "$path" | sed 's/ /, /g'))"
fi
mkdir -p "$ASP_RUNS_DIR"
# ASP_EXCLUSIVE=1 takes the whole node (not for label jobs), for runs whose latency numbers go
# into the paper: once another job on the node changed decode speed 2x (65 vs 30 tok/s, node
# load 37 of which ours ~15 cores on 8 allocated, GPU at 87-89 C, thermal throttling). Off by
# default: a whole free H200 node can take long to come up, and the samples record GPU
# throttling, sampler gaps and node load, so disturbed intervals can be found and left out.
excl=()
[[ "${ASP_EXCLUSIVE:-0}" == 1 && "$WORKLOAD" != label ]] && excl=(--exclusive)
# The run-time labeler gets its own GPU (lib.sh start_labeler): ask for one more GPU
# of the same type as ASP_SLURM_ARGS's --gres. sbatch keeps the LAST --gres it is given, so
# these options go after ASP_SLURM_ARGS (before "$@", so the command line still wins).
if [[ "${ASP_LABELER:-llm}" != off && -z "${ASP_LABELER_BASE_URL:-}" && "$WORKLOAD" != label ]]; then
    g=$(grep -oE -- '--gres=gpu(:[A-Za-z0-9_]+)?:[0-9]+' <<< "${ASP_SLURM_ARGS:-}" | tail -1 || true)
    if [[ -n "$g" ]]; then
        n=${g##*:}
        excl+=("${g%:*}:$(( n + 1 ))")
        # CPUs scale with the GPUs (the cluster caps CPU:GPU at 8:1; the labeler server needs
        # CPU too): ASP_SLURM_ARGS's --cpus-per-task is per n GPUs, so ask for (n+1)/n of it
        c=$(grep -oE -- '--cpus-per-task=[0-9]+' <<< "${ASP_SLURM_ARGS:-}" | tail -1 || true)
        [[ -n "$c" ]] && excl+=("--cpus-per-task=$(( ${c#*=} * (n + 1) / n ))")
    else
        echo "warning: no --gres=gpu[:type]:N in ASP_SLURM_ARGS; no GPU added for the run-time labeler" >&2
    fi
fi
# Slurm runs a copy of the script, so pass the repo root explicitly.
# ASP_ONE_CHIP=1 (after the labeler block: sbatch keeps the LAST --gres and --cpus-per-task): one
# whole CPU chip instead of the whole node: 4 GPUs + 32 cores bound to the
# GPUs' NUMA domains (half of an H200 node). lib.sh require_one_chip requeues the job when Slurm
# hands over halves of two different chips. Shorter queue than --exclusive, billed as 4 GPUs;
# the chip's L3, memory controllers and PCIe are ours, power and cooling stay shared.
if [[ "${ASP_ONE_CHIP:-0}" == 1 && "$WORKLOAD" != label ]]; then
    excl+=(--gres=gpu:h200:4 --cpus-per-task=32 --gres-flags=enforce-binding)
    export ASP_REQUIRE_ONE_CHIP=1
fi

# shellcheck disable=SC2086
sbatch --job-name="$jobname" --output="$ASP_RUNS_DIR/slurm-%j.log" \
    --export=ALL,ASP_ROOT="$ASP_ROOT" ${ASP_SLURM_ARGS:-} "${excl[@]}" "$@" \
    "$ASP_ROOT/scripts/$SCRIPT"
