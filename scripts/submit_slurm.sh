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
# Slurm runs a copy of the script, so pass the repo root explicitly.
# shellcheck disable=SC2086
sbatch --job-name="$jobname" --output="$ASP_RUNS_DIR/slurm-%j.log" \
    --export=ALL,ASP_ROOT="$ASP_ROOT" ${ASP_SLURM_ARGS:-} "$@" \
    "$ASP_ROOT/scripts/$SCRIPT"
