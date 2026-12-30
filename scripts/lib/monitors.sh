# shellcheck shell=bash
# Background processes that watch the run (part of scripts/lib.sh). start_models starts both.
#   start_sampler   progress.log ticks and resources.jsonl counters
#   start_adapter   the real-time adapter daemon (Action-State graph, hint words to its backend)

# start_sampler: two samplers over this job's processes (--root-pid $$) and its vLLM servers.
#   monitor.progress   tick snapshot into progress.log every ASP_TICK_S (10) s: what each traced
#                      process is inside, vLLM/GPU, CPU% and blocked (D-state) processes
#   monitor.resources  resources.jsonl, raw counters every ASP_RES_PERIOD_S (1) s, for analysis
start_sampler() {
    "$ASP_PYTHON" -m agent_state_profiler.monitor.progress sample --port "$ASP_LLM_PORT" \
        --embed-port "$ASP_EMBED_PORT" --root-pid $$ > "$OUT/progress-sampler.log" 2>&1 &
    CHILDREN+=("$!")
    "$ASP_PYTHON" -m agent_state_profiler.monitor.resources --port "$ASP_LLM_PORT" \
        --embed-port "$ASP_EMBED_PORT" --root-pid $$ > "$OUT/resources-sampler.log" 2>&1 &
    CHILDREN+=("$!")
    echo "live progress: tail -f ${ASP_OUT_FINAL:-$OUT}/progress.log"
}

# start_adapter: the real-time adapter (src/agent_state_profiler/adapter). One daemon receives
# every process's trace events over a unix socket, builds the Action-State graph live and sends
# hint words to its backend as they change.
#   ASP_ADAPTER=log (default)   request stream in $OUT/adapter_requests.jsonl
#              =shm             states as /dev/shm objects + madvise
#              =off             no daemon
#   ASP_ADAPTER_LAYOUT          passed on as --layout
# Started before the memory/env servers and the runner, which inherit ASP_ADAPTER_SOCKET.
# If the socket does not appear within 10 s the run goes on without it.
start_adapter() {
    local mode="${ASP_ADAPTER:-log}"
    [[ "$mode" == off ]] && return 0
    export ASP_ADAPTER_SOCKET="${ASP_LOCAL_ROOT:-${TMPDIR:-/tmp}}/asp-adapter-$$.sock"
    PYTHONPATH="$ASP_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$ASP_PYTHON" -u -m agent_state_profiler.adapter.daemon \
        --socket "$ASP_ADAPTER_SOCKET" --out "$OUT" --backend "$mode" ${ASP_ADAPTER_LAYOUT:+--layout "$ASP_ADAPTER_LAYOUT"} \
        > "$OUT/adapter-daemon.log" 2>&1 &
    ADAPTER_PID=$!
    CHILDREN+=("$ADAPTER_PID")
    local i
    for ((i = 0; i < 50; i++)); do [[ -S "$ASP_ADAPTER_SOCKET" ]] && break; sleep 0.2; done
    if [[ -S "$ASP_ADAPTER_SOCKET" ]]; then
        phase "adapter daemon ready ($mode backend, socket $ASP_ADAPTER_SOCKET)"
    else
        echo "adapter daemon did not start (see adapter-daemon.log); running without it"
        unset ASP_ADAPTER_SOCKET
    fi
}
