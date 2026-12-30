# shellcheck shell=bash
# Where the job runs: CPU chip, GPU health, GPU choice (part of scripts/lib.sh).
#   require_one_chip   requeue the Slurm job unless it got one whole CPU chip (ASP_REQUIRE_ONE_CHIP=1)
#   gpu_check          load every GPU briefly; fail if one cannot hold its clocks
#   spare_gpu [N]      the GPU for a server beside the LLM (embedding server, labeler)

# --- One whole CPU chip (ASP_REQUIRE_ONE_CHIP=1, set by slurm/submit.sh ASP_ONE_CHIP=1)
# The job asks for 4 GPUs + 32 cores with --gres-flags=enforce-binding, which makes Slurm hand
# over two of the node's four 16-core NUMA domains in full. That is one chip, with its L3 cache,
# memory controllers and PCIe to ourselves, only if the two domains are the two halves of the
# same chip; Slurm lists the node as 4 sockets and cannot be told which pairs form a chip. So
# check at start-up (scripts/slurm/one_chip.py) and, when the halves come from different chips,
# requeue the job: same id and options, eligible again in ASP_ONE_CHIP_RETRY_MIN (5) minutes so
# the freed slot goes to someone else, up to ASP_ONE_CHIP_MAX_RETRIES (8) times. Must run outside
# the network namespace (scontrol needs the network). Costs a few seconds per attempt.
require_one_chip() {
    [[ "${ASP_REQUIRE_ONE_CHIP:-0}" == 1 && -n "${SLURM_JOB_ID:-}" && -z "${ASP_IN_NETNS:-}" ]] || return 0
    local verdict rc
    # one_chip.py's input: the job's CPUs, each NUMA domain with its chip, each GPU's NUMA domain
    verdict=$({
        echo "cpus $(grep Cpus_allowed_list /proc/self/status | cut -f2)"
        for n in /sys/devices/system/node/node*; do
            c=$(cut -d, -f1 "$n/cpulist" | cut -d- -f1)
            echo "node ${n##*node} $(cat "/sys/devices/system/cpu/cpu$c/topology/physical_package_id" 2>/dev/null || echo ?) $(cat "$n/cpulist")"
        done
        nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader 2>/dev/null | while IFS=, read -r i bus; do
            b=$(echo "$bus" | tr -d ' ' | tr 'A-F' 'a-f' | sed 's/^0000//; s/^00000000/0000/')
            # shellcheck disable=SC2012  # PCI device names are plain
            f=$(ls -d /sys/bus/pci/devices/*"${b: -12}" 2>/dev/null | head -1)
            echo "gpu $i $(cat "$f/numa_node" 2>/dev/null || echo ?)"
        done
    } | python3 "$ASP_ROOT/scripts/slurm/one_chip.py") && rc=0 || rc=$?
    export ASP_ONE_CHIP_RESULT="$verdict"
    if [[ $rc -eq 0 ]]; then
        echo "one chip: $verdict"
        return 0
    fi
    # Not one chip: count the attempt, then requeue or give up.
    local f="$ASP_RUNS_DIR/.one-chip-retries.$SLURM_JOB_ID" n=0 max="${ASP_ONE_CHIP_MAX_RETRIES:-8}"
    [[ -f "$f" ]] && n=$(cat "$f")
    n=$((n + 1)); echo "$n" > "$f"
    if [[ $n -gt $max ]]; then
        echo "one chip: $verdict; giving up after $max requeues (ASP_ONE_CHIP_MAX_RETRIES), job ends without a run" >&2
        rm -f "$f"
        exit 1
    fi
    echo "one chip: $verdict; attempt $n of $max on $(hostname -s): requeueing, eligible again in ${ASP_ONE_CHIP_RETRY_MIN:-5} min" >&2
    scontrol requeue "$SLURM_JOB_ID" || { echo "requeue failed; running here anyway" >&2; return 0; }
    scontrol update JobId="$SLURM_JOB_ID" StartTime="now+${ASP_ONE_CHIP_RETRY_MIN:-5}minutes" 2> /dev/null || true
    sleep 120     # Slurm ends this script once the requeue takes effect
    exit 0
}

# --- GPU health check (monitor/gpu_check.py)
# Loads every GPU of the job for ASP_GPU_CHECK_S (20) s and stops before anything else if one
# cannot hold its clocks (overheating, hardware slowdown), so a measured run does not start on
# a bad GPU. Writes $OUT/gpu_check.json and gpu_check.log.
#   ASP_GPU_CHECK=0                                    skip it
#   ASP_GPU_MIN_CLOCK_FRAC=0.5  ASP_GPU_MAX_TEMP_C=87  thresholds
gpu_check() {
    [[ "${ASP_GPU_CHECK:-1}" == 1 ]] || { phase "gpu check skipped (ASP_GPU_CHECK=0)"; return 0; }
    phase "gpu check: loading every GPU for ${ASP_GPU_CHECK_S:-20} s"
    local rc=0 line
    "$ASP_PYTHON" -m agent_state_profiler.monitor.gpu_check --out "$OUT/gpu_check.json" > "$OUT/gpu_check.log" 2>&1 || rc=$?
    while IFS= read -r line; do echo "$line"; phase "$line"; done < <(grep '^gpu check' "$OUT/gpu_check.log")
    (( rc == 0 )) && return 0
    if (( rc != 3 )); then       # the check itself broke (not a bad GPU): say so and go on
        phase "gpu check could not run (exit $rc, see gpu_check.log); continuing without it"
        tail -5 "$OUT/gpu_check.log"
        return 0
    fi
    tail -20 "$OUT/gpu_check.log" >&2
    echo "gpu check failed on $(hostname -s) (see $OUT/gpu_check.log); stopping before the model servers" >&2
    return 1
}

# --- spare_gpu [N]: the GPU for a server beside the LLM, as a CUDA_VISIBLE_DEVICES value
# N if given, else the first visible GPU after the LLM's ASP_VLLM_TP; empty when there is none.
# CUDA_VISIBLE_DEVICES holds what Slurm gave the job (indices or UUIDs); N indexes into it.
spare_gpu() {
    local gpus
    IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-}"
    if [[ -n "${1:-}" ]]; then
        if [[ "$1" =~ ^[0-9]+$ && -n "${gpus[$1]:-}" ]]; then echo "${gpus[$1]}"; else echo "$1"; fi
        return 0
    fi
    echo "${gpus[${ASP_VLLM_TP:-1}]:-}"
}
