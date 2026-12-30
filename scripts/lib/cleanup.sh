# shellcheck shell=bash
# Teardown at the end of a run (part of scripts/lib.sh).
#   CHILDREN           pids of every background process the run started (servers, samplers, sync loop)
#   cleanup_children   the EXIT/TERM/INT trap of every run script:
#                        trap cleanup_children EXIT TERM INT
#
# Order: close the nsys window; stop the adapter daemon and let it drain; stop all children and
# wait for them; copy memory-store state and local run output back to the run directory; remove
# the local root (only if the copy worked); queue the run site update.

CHILDREN=()

cleanup_children() {
    local child i wait_s=20
    nsys_window stop
    # The adapter daemon first, while the labeler server is still up: on SIGTERM it waits up to
    # ASP_LABELER_DRAIN_S (30) s for labels in flight, then writes adapter_graph.json and
    # adapter_stats.json (label_timing). Killed together with the servers, its last labels would
    # fail and the output copy below could run before it has written them.
    if [[ -n "${ADAPTER_PID:-}" ]] && kill -0 "$ADAPTER_PID" 2>/dev/null; then
        kill "$ADAPTER_PID" 2>/dev/null || true
        for ((i = 0; i < ${ASP_LABELER_DRAIN_S:-30} + 30; i++)); do
            kill -0 "$ADAPTER_PID" 2>/dev/null || break
            sleep 1
        done
        kill -0 "$ADAPTER_PID" 2>/dev/null && echo "adapter daemon still running after drain; killing it with the servers"
    fi

    # Everything else. Servers get up to 20 s to exit (flush stores) before local state is
    # copied back; with nsys, up to ASP_NSYS_WAIT_S (600) s for it to write the report.
    for child in "${CHILDREN[@]}"; do kill "$child" 2>/dev/null || true; done
    [[ -n "${NSYS_TARGETS:-}" ]] && wait_s=${ASP_NSYS_WAIT_S:-600}
    for ((i = 0; i < wait_s; i++)); do
        local alive=0
        for child in "${CHILDREN[@]}"; do kill -0 "$child" 2>/dev/null && alive=1; done
        (( alive )) || break
        sleep 1
    done

    # Local disk -> run directory: memory-store state (state_dir), then the run output (local_out).
    if [[ -n "${ASP_LOCAL_ROOT:-}" && -d "$ASP_LOCAL_ROOT" ]]; then
        local d dest="${ASP_OUT_FINAL:-$OUT}" ok=1
        for d in "$ASP_LOCAL_ROOT"/state/*/; do
            [[ -d "$d" ]] && { mkdir -p "$dest/$(basename "$d")"; cp -a --no-preserve=ownership "$d". "$dest/$(basename "$d")"/; }
        done
        if [[ -n "${ASP_OUT_FINAL:-}" ]]; then
            phase "copying run output to $ASP_OUT_FINAL"
            final_sync || ok=0
        fi
        (( ok )) && rm -rf "$ASP_LOCAL_ROOT"
    fi
    queue_site_update
    return 0
}
