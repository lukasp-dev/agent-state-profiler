# shellcheck shell=bash
# The run directory and its job log (part of scripts/lib.sh).
#   new_run_dir LABEL   create $ASP_RUNS_DIR/<date-time>_LABEL[_<job id>], set OUT (and ASP_OUT),
#                       record host, GPUs, placement, code versions and pip freeze
#   phase TEXT...       one job-level line in $OUT/progress.log

new_run_dir() {
    OUT="$ASP_RUNS_DIR/$(date +%Y%m%d-%H%M%S)_$1${SLURM_JOB_ID:+_$SLURM_JOB_ID}"
    [[ -e "$OUT" ]] && { echo "$OUT already exists"; exit 1; }
    mkdir -p "$OUT"
    # test runs are kept off the run site (see lib/site_update.sh)
    [[ "${ASP_SITE_UPDATE:-1}" != 1 || "${SMOKE:-0}" == 1 ]] && echo "test run (SMOKE=${SMOKE:-0}, ASP_SITE_UPDATE=${ASP_SITE_UPDATE:-1})" > "$OUT/.site-exclude"
    export ASP_OUT="$OUT"

    # --- host and GPUs
    hostname > "$OUT/host.txt"
    nvidia-smi > "$OUT/gpu-info.txt" 2>&1 || true
    # power and clock limits: a throttle reason (e.g. sw_power in resources.jsonl) only means
    # something against the limit it hit
    { echo; nvidia-smi --query-gpu=index,name,power.limit,enforced.power.limit,power.default_limit,power.max_limit,clocks.max.sm,clocks.max.mem,clocks.applications.graphics,persistence_mode --format=csv
      echo; nvidia-smi -q -d POWER,CLOCK,PERFORMANCE; } >> "$OUT/gpu-info.txt" 2>&1 || true

    # --- placement: which CPUs, NUMA domains and GPUs this job got (H200 nodes: 2 CPU chips,
    # each split into 2 NUMA domains of 16 cores with 2 GPUs; L3 cache is shared per chip)
    {
        if [[ -n "${ASP_IN_NETNS:-}" ]]; then echo "network namespace: private (lo counts only this job)"; else echo "network namespace: host (lo is node-wide)"; fi
        echo "job cpus: $(grep Cpus_allowed_list /proc/self/status | cut -f2)"
        echo "job mem nodes: $(grep Mems_allowed_list /proc/self/status | cut -f2)"
        [[ -n "${ASP_ONE_CHIP_RESULT:-}" ]] && echo "one chip: $ASP_ONE_CHIP_RESULT"
        for n in /sys/devices/system/node/node*; do
            c=$(cut -d, -f1 "$n/cpulist" | cut -d- -f1)
            echo "$(basename "$n"): cpus $(cat "$n/cpulist") chip $(cat "/sys/devices/system/cpu/cpu$c/topology/physical_package_id" 2>/dev/null)"
        done
        nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader 2>/dev/null | while IFS=, read -r i bus; do
            b=$(echo "$bus" | tr -d ' ' | tr 'A-F' 'a-f' | sed 's/^0000//; s/^00000000/0000/')
            # shellcheck disable=SC2012  # PCI device names are plain
            f=$(ls -d /sys/bus/pci/devices/*"${b: -12}" 2>/dev/null | head -1)
            echo "gpu $i ($bus): numa $(cat "$f/numa_node" 2>/dev/null || echo ?)"
        done
    } > "$OUT/placement.txt" 2>&1 || true

    # --- code versions and Python packages
    {
        echo "agent-state-profiler $(git -C "$ASP_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)$(git -C "$ASP_ROOT" diff --quiet 2>/dev/null || echo ' (dirty)')"
        echo "MemoryArena $(git -C "$ASP_MEMORYARENA" rev-parse HEAD) + port.patch"
    } > "$OUT/versions.txt"
    # pip freeze reads every package's metadata from the (GPFS) venv: minutes on a cold node.
    # With a venv tarball the package set is fixed, so reuse a freeze cached next to it.
    local fc="${ASP_VENV_TAR:+$ASP_VENV_TAR.pip-freeze.txt}"
    if [[ -n "$fc" && -s "$fc" && "$fc" -nt "$ASP_VENV_TAR" ]]; then
        cp "$fc" "$OUT/pip-freeze.txt"
    else
        timeout 600 "$ASP_PYTHON" -m pip freeze > "$OUT/pip-freeze.txt" 2>/dev/null || true
        # shellcheck disable=SC2015  # caching the freeze is best effort either way
        [[ -n "$fc" && -s "$OUT/pip-freeze.txt" ]] && cp "$OUT/pip-freeze.txt" "$fc" 2>/dev/null || true
    fi
}

# phase TEXT...: plain bash, no Python start-up cost. A no-op before new_run_dir.
phase() {
    [[ -n "${OUT:-}" ]] && printf '%s %-6s %s\n' "$(date '+%m-%d %H:%M:%S')" job "$*" >> "$OUT/progress.log"
    return 0
}
