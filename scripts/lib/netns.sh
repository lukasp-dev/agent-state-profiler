# shellcheck shell=bash
# Private network namespace (part of scripts/lib.sh).
#   enter_netns "$@"   call from a run script, right after load_site: re-runs that script in
#                      its own network namespace and exits with its status
#
# Why: /proc/net/dev is per network namespace, not per process or cgroup, so on a shared node
# the host's lo carries every job's loopback traffic (1 MB/s before this job had a single server
# up, 2026-12-21) and this job's IPC cannot be picked out of it. Inside its own namespace lo
# counts exactly this job's IPC (runner <-> memory server <-> env server <-> vLLM, the sampler's
# /metrics scrapes) in resources.jsonl's net.lo, and ports cannot collide with other jobs.
#
# How: `unshare -Urn`, a user + network namespace that needs no privileges. uid 0 inside is the
# user outside (the cluster's util-linux 2.37 cannot map the user to their own id), so the shell
# is 'root' inside and tar / cp / rsync are told not to preserve ownership, which would need
# unmapped ids. Inside there is no route out: the HF hub, vLLM usage statistics and telemetry
# are switched off, every server is on 127.0.0.1, and the data a run needs must already be on
# disk (MemoryArena datasets in the HF cache (HF_HOME), the AMA-Bench files, which
# run/ama_bench.sh downloads before entering, the staged models). The outer copy of the script
# waits for the inner one and then does what needs the network: queue_site_update.
# Where namespaces are not permitted the run goes on in the host namespace, with a note.
#
# On by default since scripts/dev/test_netns.sh passed on an H200 node (2026-12-22, job
# 17493331: CUDA, NVML, perf counters, vLLM on 127.0.0.1, no outside route).
#   ASP_NETNS=0      run in the host namespace
#   ASP_IN_NETNS=1   set inside; tells require_one_chip and queue_site_update to leave their
#                    network work to the outer copy
enter_netns() {
    require_one_chip            # needs scontrol, so before entering
    [[ "${ASP_NETNS:-1}" == 1 && -z "${ASP_IN_NETNS:-}" ]] || return 0
    # BASH_SOURCE[1]: the file enter_netns was called from, i.e. the run script itself
    local script="${BASH_SOURCE[1]}" rc=0
    if ! command -v unshare > /dev/null || ! unshare -Urn true 2> /dev/null; then
        echo "ASP_NETNS=1 but user/network namespaces are not permitted here; running in the host network namespace" >&2
        return 0
    fi
    echo "network namespace: running $(basename "$script") in a private one (lo counts only this job)"
    echo "host lo before: $(awk '/^ *lo:/{print $2 " bytes, " $3 " packets"}' /proc/net/dev)"
    export ASP_IN_NETNS=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
    # gpt-oss (the labeler) parses its chat format with openai_harmony, which fetches
    # o200k_base.tiktoken from openaipublic.blob.core.windows.net unless TIKTOKEN_ENCODINGS_BASE
    # names a directory holding it (job 17497739 died on this, 2026-12-22). The Python tiktoken
    # package keeps the same files under TIKTOKEN_CACHE_DIR by hash, so that directory serves both.
    if [[ -z "${TIKTOKEN_ENCODINGS_BASE:-}" && -f "${TIKTOKEN_CACHE_DIR:-/nonexistent}/o200k_base.tiktoken" ]]; then
        export TIKTOKEN_ENCODINGS_BASE="$TIKTOKEN_CACHE_DIR"
    fi
    [[ -n "${TIKTOKEN_ENCODINGS_BASE:-}" ]] || echo "network namespace: no o200k_base.tiktoken in TIKTOKEN_CACHE_DIR; a gpt-oss server cannot start inside (curl -o \$TIKTOKEN_CACHE_DIR/o200k_base.tiktoken https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken)" >&2
    unshare -Urn --kill-child bash -c 'ip link set lo up 2> /dev/null || true; exec bash "$@"' _ "$script" "$@" || rc=$?
    echo "network namespace: inner run exited with $rc"
    ASP_IN_NETNS='' queue_site_update      # outside again: the site update may use the network
    exit "$rc"
}
