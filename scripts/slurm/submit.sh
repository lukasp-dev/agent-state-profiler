#!/bin/bash
# Submit a run script (scripts/run/<workload>.sh) as a Slurm job.
# Cluster flags (account, partition, GPU) come from ASP_SLURM_ARGS in configs/site.env; the job
# log is $ASP_RUNS_DIR/slurm-<job id>.log.
#   bash scripts/slurm/submit.sh physics|shopping|ama-bench|beam|matrix|label [--model NAME] [extra sbatch flags]
#   bash scripts/slurm/submit.sh shopping --model gpt-oss-120b -q inferno
#   BACKENDS="bm25 mem0" bash scripts/slurm/submit.sh physics --time=02:00:00
#   bash scripts/slurm/submit.sh --models        # list downloaded models and their presets
#
# --model NAME: a directory under the models directory (ASP_MODELS_DIR, default the one
# holding ASP_LLM_MODEL) or a path. It sets ASP_LLM_MODEL and that model's preset below;
# any variable already set on the command line wins over the preset. Without --model the
# job uses ASP_LLM_MODEL from site.env and no preset (the old behaviour).
# Download models with scripts/setup/download_model.sh.
#
# Resources added to ASP_SLURM_ARGS (not for label jobs):
#   one more GPU (and CPUs to match) for the run-time labeler, unless ASP_LABELER=off
#   ASP_EXCLUSIVE=1   the whole node
#   ASP_ONE_CHIP=1    one whole CPU chip: 4 GPUs + 32 cores, checked at start-up
# Other variables on the command line (BACKENDS, METHOD, MATRIX, ...) reach the job (--export=ALL).
set -euo pipefail
ASP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# --- site.env: variables already in the environment win (same rule as load_site, lib/site.sh)
site="${ASP_SITE:-$ASP_ROOT/configs/site.env}"
if [[ -f "$site" ]]; then
    kept=()
    for v in $(grep -oE '^[A-Za-z_][A-Za-z0-9_]*=' "$site" | tr -d =); do
        [[ -n "${!v+x}" ]] && kept+=("$v=${!v}")
    done
    set -a
    # shellcheck source=/dev/null
    . "$site"
    set +a
    # shellcheck disable=SC2163  # $v is "NAME=value": export it as given
    for v in "${kept[@]}"; do export "$v"; done
fi
: "${ASP_RUNS_DIR:=$ASP_ROOT/runs}"
MODELS="${ASP_MODELS_DIR:-$(dirname "${ASP_LLM_MODEL:-/nonexistent/x}")}"

# --- model presets
# preset NAME: print the defaults for a model (baseline settings decided for the paper runs)
preset() {
    case "$(basename "$1" | tr '[:upper:]' '[:lower:]')" in
        qwen3-32b*)  echo "THINKING=agent ASP_MAX_MODEL_LEN=131072 ASP_AGENT_MAX_TOKENS=40960 ASP_MEMORY_MAX_TOKENS=8192" ;;
        gpt-oss*)    echo "ASP_MAX_MODEL_LEN=131072 ASP_AGENT_MAX_TOKENS=16384 ASP_AGENT_REASONING_EFFORT=high ASP_MEMORY_MAX_TOKENS=8192 ASP_MEMORY_REASONING_EFFORT=low" ;;
        qwen3.8-27b*) echo "THINKING=agent ASP_MAX_MODEL_LEN=131072 ASP_AGENT_MAX_TOKENS=40960 ASP_MEMORY_MAX_TOKENS=8192 ASP_LLM_NATIVE_LEN=262144 ASP_LLM_NAME=Qwen/Qwen3.8-27B ASP_LLM_EXTRA_ARGS=--language-model-only" ;;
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

# --- workload and model
WORKLOAD="${1:?usage: slurm/submit.sh physics|shopping|ama-bench|beam|matrix|label [--model NAME] [sbatch flags]}"; shift
case "$WORKLOAD" in physics|shopping|ama-bench|beam|matrix|label) ;; *) echo "unknown workload $WORKLOAD"; exit 2 ;; esac
SCRIPT="run/${WORKLOAD//-/_}.sh"

model=""
if [[ "${1:-}" == --model ]]; then
    model="${2:?--model needs a name}"; shift 2
elif [[ "${1:-}" == --model=* ]]; then
    model="${1#--model=}"; shift
fi
jobname="asp-$WORKLOAD${MATRIX:+-$MATRIX}"
if [[ -n "$model" ]]; then
    path="$model"; [[ -d "$path" ]] || path="$MODELS/$model"
    [[ -f "$path/config.json" ]] || { echo "model not found: $model (looked in $MODELS; see --models)"; exit 2; }
    # shellcheck disable=SC2155  # config.json was found above, so the cd works
    export ASP_LLM_MODEL="$(cd "$path" && pwd)"
    for kv in $(preset "$path"); do
        k="${kv%%=*}"
        # shellcheck disable=SC2163  # $kv is "NAME=value"
        [[ -n "${!k+x}" ]] || export "$kv"     # command line wins
    done
    export RUN_LABEL="${RUN_LABEL:-$(basename "$ASP_LLM_MODEL")}"
    jobname="asp-$WORKLOAD${MATRIX:+-$MATRIX}-$(basename "$ASP_LLM_MODEL")"
    echo "model $ASP_LLM_MODEL ($(preset "$path" | sed 's/ /, /g'))"
fi
mkdir -p "$ASP_RUNS_DIR"

# --- extra sbatch flags (excl); sbatch keeps the LAST --gres / --cpus-per-task it is given
# ASP_EXCLUSIVE=1 takes the whole node, for runs whose latency numbers go into the paper: once
# another job on the node changed decode speed 2x (65 vs 30 tok/s, node load 37 of which ours
# ~15 cores on 8 allocated, GPU at 87-89 C, thermal throttling). Off by default: a whole free
# H200 node can take long to come up, and the samples record GPU throttling, sampler gaps and
# node load, so disturbed intervals can be found and left out.
excl=()
[[ "${ASP_EXCLUSIVE:-0}" == 1 && "$WORKLOAD" != label ]] && excl=(--exclusive)
# The run-time labeler gets its own GPU (start_labeler, lib/labeler.sh): ask for one more GPU of
# the same type as ASP_SLURM_ARGS's --gres. These options go after ASP_SLURM_ARGS, so they win
# over it, and before "$@", so the command line still wins over them.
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
# ASP_ONE_CHIP=1 (after the labeler block, so its --gres and --cpus-per-task win): one whole CPU
# chip instead of the whole node: 4 GPUs + 32 cores bound to the GPUs' NUMA domains (half of an
# H200 node). require_one_chip (lib/placement.sh) requeues the job when Slurm hands over halves
# of two different chips. Shorter queue than --exclusive, billed as 4 GPUs; the chip's L3,
# memory controllers and PCIe are ours, power and cooling stay shared.
if [[ "${ASP_ONE_CHIP:-0}" == 1 && "$WORKLOAD" != label ]]; then
    excl+=(--gres=gpu:h200:4 --cpus-per-task=32 --gres-flags=enforce-binding)
    export ASP_REQUIRE_ONE_CHIP=1
fi

# --- submit. Slurm runs a copy of the script, so pass the repo root explicitly.
# shellcheck disable=SC2086  # ASP_SLURM_ARGS is a list of flags
sbatch --job-name="$jobname" --output="$ASP_RUNS_DIR/slurm-%j.log" \
    --export=ALL,ASP_ROOT="$ASP_ROOT" ${ASP_SLURM_ARGS:-} "${excl[@]}" "$@" \
    "$ASP_ROOT/scripts/$SCRIPT"
