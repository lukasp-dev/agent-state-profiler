#!/bin/bash
# Label the state segments of finished runs with the taxonomy (offline_labeler.py), on a GPU job.
# Starts the LLM server, labels every unique segment of each run in LABEL_RUNS (labels are
# cached per prompt version, so re-running only labels what is new), then writes a blind
# review sample per run.
#   LABEL_RUNS="/path/run1 /path/run2" bash scripts/submit_slurm.sh label --model gpt-oss-120b
# Options: LABEL_LIMIT=N (first N segments per run), REVIEW_N (default 100, 0 = no sample).
# The labeler is not a measured workload, so any model works; with gpt-oss the reasoning
# effort is LABEL_REASONING_EFFORT (default low).
set -euo pipefail
ASP_ROOT="${ASP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
. "$ASP_ROOT/scripts/lib.sh"
load_site
: "${LABEL_RUNS:?set LABEL_RUNS to one or more run directories}"
for r in $LABEL_RUNS; do [[ -d "$r" ]] || { echo "not a run directory: $r"; exit 2; }; done
new_run_dir "label-${RUN_LABEL:-$(basename "$ASP_LLM_MODEL")}"
printf '%s\n' $LABEL_RUNS > "$OUT/label_runs.txt"

trap cleanup_children EXIT TERM INT
export ASP_LABELER=off   # labels offline; no run-time labeler (it would need a second GPU)
start_models
export PYTHONPATH="$ASP_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
extra=()
[[ "$ASP_LLM_FAMILY" == gpt-oss ]] && extra=(--reasoning-effort "${LABEL_REASONING_EFFORT:-low}" --max-tokens 4000)
for r in $LABEL_RUNS; do
    name=$(basename "$r")
    phase "labeling $name"
    "$ASP_PYTHON" -u -m agent_state_profiler.taxonomy.offline_labeler "$r" label \
        --base-url "http://127.0.0.1:$ASP_LLM_PORT/v1" --model "$ASP_LLM_NAME" \
        ${LABEL_LIMIT:+--limit "$LABEL_LIMIT"} "${extra[@]}" > "$OUT/label_$name.log" 2>&1 \
        || echo "labeling $name failed (see label_$name.log)"
    tail -2 "$OUT/label_$name.log" | sed "s/^/$name: /" | tee -a "$OUT/summary.txt"
    if (( ${REVIEW_N:-100} > 0 )); then
        "$ASP_PYTHON" -m agent_state_profiler.taxonomy.offline_labeler "$r" review-sample --n "${REVIEW_N:-100}" \
            --out "$OUT/review_$name.csv" >> "$OUT/summary.txt" 2>&1 || true
    fi
done
phase "labeling done"
echo "run dir: ${ASP_OUT_FINAL:-$OUT}"
