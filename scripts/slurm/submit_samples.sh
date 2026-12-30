#!/bin/bash
# The memory-contention samples, cut to fit the account budget (2026-12-29: about 100 GPU-hours
# left on gts-ag117): per benchmark the single input with the most history to remember, run with
# every baseline. One combination (benchmark x baseline) per call, one job per sample.
#   bash scripts/slurm/submit_samples.sh BENCHMARK BASELINE [--after JOBID] [--dry-run]
#     BENCHMARK  shopping | physics | ama-bench | beam
#     BASELINE   the benchmark's method name (shopping/physics: long_context mem0 letta memorag
#                hipporag; ama-bench/beam: longcontext mem0 memgpt memorag hipporag2)
#     --after J  start only once job J (that combination's smoke test) ended with exit 0
#   ONE_CHIP=1 puts a job on one whole CPU chip (4 GPUs, its L3 and memory controllers ours);
#   the default is the usual 2-GPU placement, half the cost.
# Selection:
#   shopping   the bundled task the smoke test runs (every task has 6 steps)
#   physics    nothing to add: the smoke test already runs all of paper 2310.20045, the paper the
#              profiling paper (arXiv 2606.06448) sampled
#   ama-bench  episode 184 (WEB, 166K tokens, 12 questions): the longest outside OPENWORLD_QA,
#              whose 0.8-1M-token episodes cost too much
#   beam       100K chat 11, the longest of the 20 100K chats (1M chats cost too much)
set -euo pipefail
ASP_ROOT="${ASP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
BENCH="${1:?benchmark}" BASE="${2:?baseline}"; shift 2
AFTER="" DRY=0
while (( $# )); do
    case "$1" in
        --after) AFTER="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
MODEL="${MODEL:-qwen3.8-27b-fp8}" QOS="${QOS:-inferno}"
# nodes whose GPUs throttled (87 C, clocks under 50%) in the smoke tests
EXCLUDE="${EXCLUDE:-atl1-1-02-012-2-0,atl1-1-02-014-9-0}"
place=(); [[ "${ONE_CHIP:-0}" == 1 ]] && place=(ASP_ONE_CHIP=1)

submit() {  # submit NAME HOURS VAR=VALUE...
    local name="$1" hours="$2"; shift 2
    local cmd=(env "$@" MATRIX="$BENCH" ONLY="$BASE" "${place[@]}"
               bash "$ASP_ROOT/scripts/slurm/submit.sh" matrix --model "$MODEL" -q "$QOS"
               --time="$hours:00:00" --job-name="asp-sample-$BENCH-$BASE-$name" --exclude="$EXCLUDE")
    [[ -n "$AFTER" ]] && cmd+=(--dependency="afterok:$AFTER")
    if (( DRY )); then printf '%q ' "${cmd[@]}"; echo; else "${cmd[@]}" | tail -n 1; fi
}

case "$BENCH" in
    shopping)  submit task 4 RUN_LABEL="sample" ;;
    physics)   echo "physics: the smoke test (paper 2310.20045) is the sample; nothing to submit" ;;
    ama-bench) submit ep184 6 EPISODE_IDS=184 RUN_LABEL="sample-ep184" ;;
    beam)      submit 100k-11 6 SIZE=100K CHATS=11 RUN_LABEL="sample-chat11" ;;
    *) echo "unknown benchmark $BENCH" >&2; exit 2 ;;
esac
