# shellcheck shell=bash
# Nsight Systems on the vLLM servers, ASP_NSYS=1 (part of scripts/lib.sh).
#   nsys_prefix NAME          sets NSYS_CMD (command prefix) and NSYS_VLLM (vLLM flags) for server NAME
#   nsys_window start|stop    open / close the capture on every profiled server
#
# Records CUDA kernels, memcpy H2D/D2H/D2D with sizes, memsets and NVTX. Only the window from
# "model servers ready" to job teardown is captured: vLLM's CUDA profiler
# (--profiler-config profiler=cuda) is switched on and off through its /start_profile and
# /stop_profile endpoints, and nsys records only between them (--capture-range=cudaProfilerApi),
# so model loading and torch.compile are not in the report.
#   ASP_NSYS_BIN        nsys to use (default: nsys on PATH); 2025.x or newer for CUDA 12.8
#   ASP_NSYS_TARGETS    servers to profile: "llm" (default), "llm embed", "embed"
#   ASP_NSYS_MAX_ITERS  stop after this many engine iterations (0 = until teardown)
#   ASP_NSYS_GRAPH      --cuda-graph-trace: graph (default; one range per graph launch) or
#                       node (every kernel inside CUDA graphs; much larger, more overhead)
#   ASP_NSYS_WAIT_S     seconds to wait at teardown for nsys to write the report (600)
# Reports: $OUT/nsys-<server>.nsys-rep; analyse with python -m agent_state_profiler.analysis.gpu_transfers.
# Meant for short runs: a full shopping session gives a large report and some overhead.

NSYS_TARGETS=""     # servers running under nsys (" llm", " llm embed", ...)
NSYS_WINDOW=0       # 1 while the capture is open

nsys_prefix() {  # nsys_prefix NAME -> sets NSYS_CMD (empty unless NAME is profiled)
    NSYS_CMD=()
    [[ "${ASP_NSYS:-0}" == 1 && " ${ASP_NSYS_TARGETS:-llm} " == *" $1 "* ]] || return 0
    NSYS_TARGETS+=" $1"
    # shellcheck disable=SC2054,SC2034  # commas are inside option values; start_models reads it
    NSYS_CMD=("${ASP_NSYS_BIN:-nsys}" profile -o "$OUT/nsys-$1" --force-overwrite=true
        --trace=cuda,nvtx --sample=none --cpuctxsw=none --trace-fork-before-exec=true
        --cuda-graph-trace="${ASP_NSYS_GRAPH:-graph}"
        --capture-range=cudaProfilerApi --capture-range-end=stop --kill=sigterm --wait=all)
    # shellcheck disable=SC2034  # start_models reads it
    NSYS_VLLM=(--profiler-config "{\"profiler\":\"cuda\",\"max_iterations\":${ASP_NSYS_MAX_ITERS:-0}}")
}

nsys_window() {  # nsys_window start|stop
    local name port
    [[ -n "$NSYS_TARGETS" ]] || return 0
    [[ "$1" == start && "$NSYS_WINDOW" == 0 ]] || [[ "$1" == stop && "$NSYS_WINDOW" == 1 ]] || return 0
    for name in $NSYS_TARGETS; do
        port=$ASP_LLM_PORT; [[ "$name" == embed ]] && port=$ASP_EMBED_PORT
        if curl -fsS -X POST "http://127.0.0.1:$port/${1}_profile" > /dev/null 2>&1; then
            phase "nsys window $1 ($name)"
        else
            phase "nsys window $1 ($name) FAILED"
        fi
    done
    [[ "$1" == start ]] && NSYS_WINDOW=1 || NSYS_WINDOW=0
    return 0
}
