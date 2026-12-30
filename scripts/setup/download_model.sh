#!/bin/bash
# Download a model from the Hugging Face Hub into the models directory, fast and resumable.
#
#   bash scripts/setup/download_model.sh gpt-oss-120b          # a name from the table below
#   bash scripts/setup/download_model.sh org/repo [dir-name]   # any repo
#
# Destination: $ASP_MODELS_DIR (default: the directory holding ASP_LLM_MODEL in
# configs/site.env)/<dir-name>. Re-running resumes or verifies; files already complete
# are skipped. Uses the Xet backend in high-performance mode (parallel chunk fetches);
# ASP_DL_WORKERS sets the number of concurrent files (default 16). Point ASP_LLM_MODEL
# (or ASP_EMBED_MODEL) at the printed path to use the model; jobs stage it to node-local
# disk themselves (stage_model, scripts/lib/model_files.sh). Needs network: run it on a login node.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
# shellcheck source=/dev/null
[[ -f "$ROOT/configs/site.env" ]] && { set -a; source "$ROOT/configs/site.env"; set +a; }

# name -> repo | excluded patterns (space-separated)
declare -A REPO=(
  [qwen3-32b-fp8]="Qwen/Qwen3-32B-FP8"
  [qwen3-embedding-0.6b]="Qwen/Qwen3-Embedding-0.6B"
  [gpt-oss-120b]="openai/gpt-oss-120b"
  [gpt-oss-20b]="openai/gpt-oss-20b"
)
declare -A EXCLUDE=(
  # original/ is a second copy of the weights for the reference implementation, metal/ is for Apple
  [gpt-oss-120b]="original/* metal/*"
  [gpt-oss-20b]="original/* metal/*"
)

arg="${1:?usage: download_model.sh <name|org/repo> [dir-name]}"
if [[ -n "${REPO[$arg]:-}" ]]; then
    repo="${REPO[$arg]}"; name="${2:-$arg}"; excl="${EXCLUDE[$arg]:-}"
else
    repo="$arg"; name="${2:-$(basename "$arg" | tr '[:upper:]' '[:lower:]')}"; excl=""
fi
models="${ASP_MODELS_DIR:-$(dirname "${ASP_LLM_MODEL:?set ASP_MODELS_DIR or ASP_LLM_MODEL}")}"
dest="$models/$name"
py="${ASP_PYTHON:-python3}"
mkdir -p "$dest"
echo "$(date '+%F %T') $repo -> $dest${excl:+ (excluding $excl)}"
t0=$(date +%s)
# shellcheck disable=SC2086  # excl is a list of patterns
HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 "$py" - "$repo" "$dest" "${ASP_DL_WORKERS:-16}" $excl <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, dest, workers, *excl = sys.argv[1:]
snapshot_download(repo, local_dir=dest, max_workers=int(workers), ignore_patterns=excl or None)
PY
s=$(( $(date +%s) - t0 ))
bytes=$(find "$dest" -type f -not -path '*/.cache/*' -printf '%s\n' | awk '{s+=$1} END{print s+0}')
echo "$(date '+%F %T') done: $(awk -v b="$bytes" 'BEGIN{printf "%.1f GiB", b/2^30}') in ${s}s -> $dest"
