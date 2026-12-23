# Shared by the scripts/run_*.sh launchers; source it, do not run it.
# Needs ASP_ROOT (the repo root) set by the caller.

# Loopback ports. Fixed ports broke when two jobs landed on one node: the second memory
# server failed to bind and its runner silently talked to the other job's servers (vLLM
# even shares a port between processes). So each job takes its own block of 6 ports:
#   LLM +0, embedding +1, memory +2, env (physics) +3, env (shopping) +4, WebShop +5
# The block is chosen from the job id (different jobs start at different blocks) and only
# if no port of it is in use on the node; the next free block otherwise. Blocks lie below
# the kernel's ephemeral range. ASP_FIXED_PORTS=1 keeps the ASP_*_PORT values as set.
pick_ports() {
    if [[ "${ASP_FIXED_PORTS:-0}" == 1 ]]; then
        : "${ASP_LLM_PORT:=18080}" "${ASP_EMBED_PORT:=18081}" "${ASP_MEM_PORT:=18000}"
        : "${ASP_ENV_PORT:=18001}" "${ASP_SHOP_ENV_PORT:=18005}" "${ASP_WEBSHOP_PORT:=36004}"
        return 0
    fi
    local base=${ASP_PORT_BASE:-10000} span=10 top lo nblocks start i b p busy
    lo=$(cut -f1 /proc/sys/net/ipv4/ip_local_port_range 2>/dev/null || echo 32768)
    top=$(( lo < 32768 ? lo : 32768 ))
    nblocks=$(( (top - base) / span ))
    start=$(( ${SLURM_JOB_ID:-$$} % nblocks ))
    for ((i = 0; i < nblocks; i++)); do
        b=$(( base + ((start + i) % nblocks) * span ))
        busy=0
        for ((p = b; p < b + 6; p++)); do
            if command -v ss > /dev/null; then
                [[ -n "$(ss -Htan "( sport = :$p )" 2>/dev/null)" ]] && { busy=1; break; }
            elif (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null; then
                busy=1; break
            fi
        done
        if (( ! busy )); then
            ASP_LLM_PORT=$b ASP_EMBED_PORT=$((b + 1)) ASP_MEM_PORT=$((b + 2))
            ASP_ENV_PORT=$((b + 3)) ASP_SHOP_ENV_PORT=$((b + 4)) ASP_WEBSHOP_PORT=$((b + 5))
            return 0
        fi
    done
    echo "no free block of 6 ports in $base-$top"; exit 1
}

# owns_port PORT PID: true if the socket listening on PORT belongs to PID or a descendant
# of it (or ss cannot tell). Catches another job's server answering our health check.
owns_port() {
    local port=$1 root=$2 pids pid cur
    command -v ss > /dev/null || return 0
    pids=$(ss -Htlnp "( sport = :$port )" 2>/dev/null | grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u)
    [[ -n "$pids" ]] || return 0
    for pid in $pids; do
        cur=$pid
        while [[ -n "$cur" && "$cur" != 0 && "$cur" != 1 ]]; do
            [[ "$cur" == "$root" ]] && return 0
            cur=$(awk '{print $4}' "/proc/$cur/stat" 2>/dev/null)
        done
    done
    return 1
}

load_site() {
    local site="${ASP_SITE:-$ASP_ROOT/configs/site.env}"
    if [[ -f "$site" ]]; then
        # values already in the environment (e.g. given on the submit command line) win
        local kept=() v
        for v in $(grep -oE '^[A-Za-z_][A-Za-z0-9_]*=' "$site" | tr -d =); do
            [[ -n "${!v+x}" ]] && kept+=("$v=${!v}")
        done
        set -a; . "$site"; set +a
        for v in "${kept[@]}"; do export "$v"; done
    elif [[ -n "${ASP_SITE:-}" ]]; then
        echo "ASP_SITE=$ASP_SITE not found"; exit 1
    fi
    : "${ASP_PYTHON:=python}"
    : "${ASP_RUNS_DIR:=$ASP_ROOT/runs}"
    : "${ASP_MEMORYARENA:=$ASP_ROOT/third_party/MemoryArena}"
    : "${ASP_LLM_MODEL:?set ASP_LLM_MODEL (path to Qwen3-32B-FP8) in configs/site.env}"
    : "${ASP_EMBED_MODEL:?set ASP_EMBED_MODEL (path to Qwen3-Embedding-0.6B) in configs/site.env}"
    # ASP_LLM_EXTRA_ARGS: extra vLLM flags for the LLM server (word-split), e.g. --language-model-only
    : "${ASP_VLLM_TP:=1}" "${ASP_LLM_GPU_UTIL:=0.75}" "${ASP_EMBED_GPU_UTIL:=0.05}" "${ASP_MAX_MODEL_LEN:=32768}"
    # Model family (chat template, reasoning/tool parsers, native context) and the name the
    # LLM is served under (what every config's model_name must say). Inferred from the path.
    if [[ -z "${ASP_LLM_FAMILY:-}" ]]; then
        case "$(basename "$ASP_LLM_MODEL" | tr '[:upper:]' '[:lower:]')" in
            gpt-oss*) ASP_LLM_FAMILY=gpt-oss ;;
            *) ASP_LLM_FAMILY=qwen3 ;;
        esac
    fi
    if [[ -z "${ASP_LLM_NAME:-}" ]]; then
        case "$ASP_LLM_FAMILY" in
            gpt-oss) ASP_LLM_NAME="openai/$(basename "$ASP_LLM_MODEL")" ;;
            *) ASP_LLM_NAME=Qwen/Qwen3-32B ;;
        esac
    fi
    pick_ports
    # Child processes (config generators, runners) read these, so export the defaults too.
    export ASP_PYTHON ASP_MEMORYARENA ASP_RUNS_DIR ASP_LLM_MODEL ASP_EMBED_MODEL \
        ASP_VLLM_TP ASP_LLM_GPU_UTIL ASP_EMBED_GPU_UTIL ASP_MAX_MODEL_LEN ASP_LLM_FAMILY ASP_LLM_NAME \
        ASP_LLM_PORT ASP_EMBED_PORT ASP_MEM_PORT ASP_ENV_PORT ASP_SHOP_ENV_PORT ASP_WEBSHOP_PORT
    [[ -f "$ASP_MEMORYARENA/memory/memory_systems/bm25.py" ]] \
        || { echo "MemoryArena not prepared at $ASP_MEMORYARENA; run scripts/setup.sh"; exit 1; }
    # Local endpoints only; the OpenAI SDK just needs a non-empty key.
    export OPENAI_API_KEY="${OPENAI_API_KEY:-local-placeholder}"
    export OPENAI_BASE_URL="http://127.0.0.1:$ASP_LLM_PORT/v1"
    export OPENAI_MAX_RETRIES=1 MEM0_TELEMETRY=false HF_HUB_DISABLE_XET=1
    export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" PYTHONDONTWRITEBYTECODE=1
    export PYTHONPATH="$ASP_ROOT/src:$ASP_MEMORYARENA${PYTHONPATH:+:$PYTHONPATH}"
    # JAVA_HOME (WebShop's search engine, pyserini, loads libjvm.so from it): an OS update can
    # replace the JDK directory (java-17-openjdk-17.0.21.0.9-... became 17.0.21.1.2-... on
    # 2026-12-21 and every WebShop /create failed). A JAVA_HOME without bin/java is replaced by
    # the JDK of the java on PATH, or else the newest /usr/lib/jvm/java-17-*.
    if [[ -n "${JAVA_HOME:-}" && ! -x "$JAVA_HOME/bin/java" ]]; then
        local jh=""
        command -v java > /dev/null && jh=$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")
        [[ -x "$jh/bin/java" ]] || jh=$(ls -d /usr/lib/jvm/java-17-openjdk-* 2>/dev/null | sort -V | tail -1)
        echo "JAVA_HOME $JAVA_HOME does not exist; using ${jh:-none}" >&2
        JAVA_HOME="$jh"
    fi
    if [[ -n "${JAVA_HOME:-}" ]]; then
        export JAVA_HOME PATH="$JAVA_HOME/bin:$PATH"
        [[ -f "$JAVA_HOME/lib/server/libjvm.so" ]] && export JVM_PATH="$JAVA_HOME/lib/server/libjvm.so"
    fi
    return 0
}

# Private network namespace (ASP_NETNS=1). /proc/net/dev is per network namespace, not per
# process or cgroup, so on a shared node the host's lo carries every job's loopback traffic
# (1 MB/s before this job had a single server up, 2026-12-21) and there is no way to pick
# this job's IPC out of it. enter_netns re-runs the calling script inside `unshare -Urn`: a
# user + network namespace that needs no privileges (uid 0 inside is the user outside; the
# cluster's util-linux 2.37 cannot map the user to their own id, so the shell is 'root' inside
# and tar / cp / rsync are told not to preserve ownership, which would need unmapped ids), with
# its own lo. Then resources.jsonl's net.lo is exactly this job's IPC (runner <-> memory server
# <-> env server <-> vLLM, the sampler's /metrics scrapes), and ports cannot collide with other
# jobs. The outer copy of the script waits for the inner one and then does what needs the
# network: queue_site_update (sbatch to the controller). Inside there is no route out, so the
# HF hub, vLLM usage statistics and telemetry are switched off; every server is on 127.0.0.1.
# Where namespaces are not permitted the run goes on in the host namespace, with a note.
# On by default (scripts/test_netns.sh passed on an H200 node on 2026-12-22, job 17493331: CUDA,
# NVML, perf counters, vLLM on 127.0.0.1, no outside route); ASP_NETNS=0 turns it off. Data a
# run needs must already be on disk: the MemoryArena datasets in the HF cache (HF_HOME), the
# AMA-Bench files (run_ama_bench.sh downloads them before entering), the staged models.
#   ASP_IN_NETNS=1   set inside: tells queue_site_update to leave sbatch to the outer copy
# One whole CPU chip (ASP_REQUIRE_ONE_CHIP=1): the job asked for 4 GPUs + 32 cores with
# --gres-flags=enforce-binding (submit_slurm.sh ASP_ONE_CHIP=1), which makes Slurm hand over two
# of the node's four 16-core NUMA domains in full. That is one chip, with its L3 cache, memory
# controllers and PCIe to ourselves, only if the two domains are the two halves of the same
# chip; Slurm lists the node as 4 sockets and cannot be told which pairs form a chip. So check
# at start-up (scripts/one_chip.py) and, when the halves come from different chips, requeue the
# job (same id and options, eligible again in ASP_ONE_CHIP_RETRY_MIN minutes so the freed slot
# goes to someone else), up to ASP_ONE_CHIP_MAX_RETRIES times. Must run outside the network
# namespace: scontrol needs the network. Costs a few seconds of the allocation per attempt.
require_one_chip() {
    [[ "${ASP_REQUIRE_ONE_CHIP:-0}" == 1 && -n "${SLURM_JOB_ID:-}" && -z "${ASP_IN_NETNS:-}" ]] || return 0
    local verdict rc
    verdict=$({
        echo "cpus $(grep Cpus_allowed_list /proc/self/status | cut -f2)"
        for n in /sys/devices/system/node/node*; do
            c=$(cut -d, -f1 "$n/cpulist" | cut -d- -f1)
            echo "node ${n##*node} $(cat /sys/devices/system/cpu/cpu$c/topology/physical_package_id 2>/dev/null || echo ?) $(cat "$n/cpulist")"
        done
        nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader 2>/dev/null | while IFS=, read -r i bus; do
            b=$(echo "$bus" | tr -d ' ' | tr 'A-F' 'a-f' | sed 's/^0000//; s/^00000000/0000/')
            f=$(ls -d /sys/bus/pci/devices/*"${b: -12}" 2>/dev/null | head -1)
            echo "gpu $i $(cat "$f/numa_node" 2>/dev/null || echo ?)"
        done
    } | python3 "$ASP_ROOT/scripts/one_chip.py") && rc=0 || rc=$?
    export ASP_ONE_CHIP_RESULT="$verdict"
    if [[ $rc -eq 0 ]]; then
        echo "one chip: $verdict"
        return 0
    fi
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

enter_netns() {
    require_one_chip
    [[ "${ASP_NETNS:-1}" == 1 && -z "${ASP_IN_NETNS:-}" ]] || return 0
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
    ASP_IN_NETNS= queue_site_update
    exit "$rc"
}

# new_run_dir LABEL -> sets OUT, creates it, records host/GPU/commits.
new_run_dir() {
    OUT="$ASP_RUNS_DIR/$(date +%Y%m%d-%H%M%S)_$1${SLURM_JOB_ID:+_$SLURM_JOB_ID}"
    [[ -e "$OUT" ]] && { echo "$OUT already exists"; exit 1; }
    mkdir -p "$OUT"
    export ASP_OUT="$OUT"
    hostname > "$OUT/host.txt"
    nvidia-smi > "$OUT/gpu-info.txt" 2>&1 || true
    # power and clock limits: a throttle reason (e.g. sw_power in resources.jsonl) only means
    # something against the limit it hit
    { echo; nvidia-smi --query-gpu=index,name,power.limit,enforced.power.limit,power.default_limit,power.max_limit,clocks.max.sm,clocks.max.mem,clocks.applications.graphics,persistence_mode --format=csv
      echo; nvidia-smi -q -d POWER,CLOCK,PERFORMANCE; } >> "$OUT/gpu-info.txt" 2>&1 || true
    # placement: which CPUs, NUMA domains and GPUs this job got (H200 nodes: 2 CPU chips, each
    # split into 2 NUMA domains of 16 cores with 2 GPUs; L3 cache is shared per chip)
    {
        if [[ -n "${ASP_IN_NETNS:-}" ]]; then echo "network namespace: private (lo counts only this job)"; else echo "network namespace: host (lo is node-wide)"; fi
        echo "job cpus: $(grep Cpus_allowed_list /proc/self/status | cut -f2)"
        echo "job mem nodes: $(grep Mems_allowed_list /proc/self/status | cut -f2)"
        [[ -n "${ASP_ONE_CHIP_RESULT:-}" ]] && echo "one chip: $ASP_ONE_CHIP_RESULT"
        for n in /sys/devices/system/node/node*; do
            c=$(cut -d, -f1 "$n/cpulist" | cut -d- -f1)
            echo "$(basename "$n"): cpus $(cat "$n/cpulist") chip $(cat /sys/devices/system/cpu/cpu$c/topology/physical_package_id 2>/dev/null)"
        done
        nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader 2>/dev/null | while IFS=, read -r i bus; do
            b=$(echo "$bus" | tr -d ' ' | tr 'A-F' 'a-f' | sed 's/^0000//; s/^00000000/0000/')
            f=$(ls -d /sys/bus/pci/devices/*"${b: -12}" 2>/dev/null | head -1)
            echo "gpu $i ($bus): numa $(cat "$f/numa_node" 2>/dev/null || echo ?)"
        done
    } > "$OUT/placement.txt" 2>&1 || true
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
        [[ -n "$fc" && -s "$OUT/pip-freeze.txt" ]] && cp "$OUT/pip-freeze.txt" "$fc" 2>/dev/null || true
    fi
}

# phase TEXT...: one job-level line in $OUT/progress.log (plain bash, no Python start-up cost).
phase() {
    [[ -n "${OUT:-}" ]] && printf '%s %-6s %s\n' "$(date '+%m-%d %H:%M:%S')" job "$*" >> "$OUT/progress.log"
    return 0
}

# Tick snapshot into progress.log every ASP_TICK_S s (default 10): what each traced
# process is inside, vLLM/GPU, CPU% and blocked (D-state) processes of this job.
start_sampler() {
    "$ASP_PYTHON" -m agent_state_profiler.monitor.progress sample --port "$ASP_LLM_PORT" \
        --embed-port "$ASP_EMBED_PORT" --root-pid $$ > "$OUT/progress-sampler.log" 2>&1 &
    CHILDREN+=("$!")
    # resources.jsonl: raw counters every ASP_RES_PERIOD_S s (default 1) for analysis.
    "$ASP_PYTHON" -m agent_state_profiler.monitor.resources --port "$ASP_LLM_PORT" \
        --embed-port "$ASP_EMBED_PORT" --root-pid $$ > "$OUT/resources-sampler.log" 2>&1 &
    CHILDREN+=("$!")
    echo "live progress: tail -f ${ASP_OUT_FINAL:-$OUT}/progress.log"
}

CHILDREN=()
cleanup_children() {
    local child i wait_s=20
    nsys_window stop
    # The adapter daemon first, while the labeler server is still up: on SIGTERM it waits up
    # to ASP_LABELER_DRAIN_S (30) for labels in flight, then writes adapter_graph.json and
    # adapter_stats.json (label_timing). Killed together with the servers, its last labels
    # would fail and the output copy below could run before it has written them.
    if [[ -n "${ADAPTER_PID:-}" ]] && kill -0 "$ADAPTER_PID" 2>/dev/null; then
        kill "$ADAPTER_PID" 2>/dev/null || true
        for ((i = 0; i < ${ASP_LABELER_DRAIN_S:-30} + 30; i++)); do
            kill -0 "$ADAPTER_PID" 2>/dev/null || break
            sleep 1
        done
        kill -0 "$ADAPTER_PID" 2>/dev/null && echo "adapter daemon still running after drain; killing it with the servers"
    fi
    for child in "${CHILDREN[@]}"; do kill "$child" 2>/dev/null || true; done
    # Give servers up to 20 s to exit (flush stores) before copying local state back;
    # with nsys, up to ASP_NSYS_WAIT_S (600) for it to write the report.
    [[ -n "${NSYS_TARGETS:-}" ]] && wait_s=${ASP_NSYS_WAIT_S:-600}
    for ((i = 0; i < wait_s; i++)); do
        local alive=0
        for child in "${CHILDREN[@]}"; do kill -0 "$child" 2>/dev/null && alive=1; done
        (( alive )) || break
        sleep 1
    done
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

# Run website (scripts/update_site.sh): when a run ends, queue a small CPU job that adds the run
# to the site and redeploys it, starting after this job (afterany). On by default when the site
# password file and a Vercel login exist; ASP_SITE_UPDATE=0 turns it off.
#   ASP_SITE_SLURM_ARGS   sbatch flags (default: this job's --account, -p cpu-small -q inferno)
queue_site_update() {
    [[ "${ASP_SITE_UPDATE:-1}" == 1 && -n "${SLURM_JOB_ID:-}" ]] || return 0
    [[ -z "${ASP_IN_NETNS:-}" ]] || { echo "run site update: left to the outer script (no network in the namespace)"; return 0; }
    [[ -s "${ASP_SITE_PASSWORD_FILE:-$HOME/.config/asp-site/password}" ]] || return 0
    [[ -f "$HOME/.local/share/com.vercel.cli/auth.json" ]] || { phase "run site: no Vercel login; not updated"; return 0; }
    local acct id
    acct=$(grep -oE -- '--account=[^ ]+' <<< "${ASP_SLURM_ARGS:-}" | tail -1 || true)
    # shellcheck disable=SC2086
    id=$(sbatch --parsable --dependency="afterany:$SLURM_JOB_ID" \
            --output="${ASP_RUNS_DIR:-$(dirname "${ASP_OUT_FINAL:-$OUT}")}/site-update-%j.log" \
            --export=ALL,ASP_ROOT="$ASP_ROOT" ${ASP_SITE_SLURM_ARGS:-$acct -p cpu-small -q inferno} \
            "$ASP_ROOT/scripts/update_site.sh" 2>&1) \
        && echo "run site update queued: job $id" \
        || echo "run site update not queued: $id"
}

# Node-local disk (ASP_LOCAL_DISK=1, the default). On a cluster the venv, the vLLM
# caches and the memory stores usually live on a shared filesystem whose metadata is
# slow: importing vLLM from a 12 GB venv took ~10 min per process there, and Qdrant
# inserts stalled for minutes. With a local disk:
#   - memory-store state (state_dir) lives on it and is copied to $OUT at exit;
#   - ASP_VENV_TAR, if set, is a tarball of the venv (one directory at its top level),
#     unpacked there and used as ASP_PYTHON; skipped with a warning when the venv's
#     site-packages is newer than the tarball. Build it once, off the GPU node:
#       tar -C "$(dirname "$VENV")" -cf venv.tar "$(basename "$VENV")"
#       touch -r "$VENV"/lib/python3*/site-packages -d '+1 sec' venv.tar
# The local root is ASP_LOCAL_DIR (default $TMPDIR or /tmp) /asp-<job id>; it is not
# used when it is on a shared filesystem or has less than ASP_LOCAL_MIN_GB (40) free.
# ASP_CACHE_DIR, if set, holds VLLM_CACHE_ROOT and TRITON_CACHE_DIR (torch.compile and
# Triton kernels, reused across jobs; keeps them out of a small home quota).
setup_local_disk() {
    ASP_LOCAL_ROOT=""
    if [[ -n "${ASP_CACHE_DIR:-}" ]]; then
        export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$ASP_CACHE_DIR/vllm}"
        export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$ASP_CACHE_DIR/triton}"
    fi
    [[ "${ASP_LOCAL_DISK:-1}" == 1 ]] || return 0
    local cand="${ASP_LOCAL_DIR:-${TMPDIR:-/tmp}}/asp-${SLURM_JOB_ID:-$$}" fstype free_gb
    mkdir -p "$cand" || return 0
    fstype=$(df --output=fstype "$cand" | tail -1 | tr -d ' ')
    free_gb=$(( $(df --output=avail -k "$cand" | tail -1) / 1048576 ))
    if [[ "$fstype" =~ ^(gpfs|nfs|nfs4|lustre|beegfs|cifs|fuse.*)$ ]]; then
        phase "local disk: $cand is $fstype (shared); staying on the shared filesystem"
        rmdir "$cand" 2>/dev/null; return 0
    elif (( free_gb < ${ASP_LOCAL_MIN_GB:-40} )); then
        phase "local disk: only ${free_gb} GB free at $cand; staying on the shared filesystem"
        rmdir "$cand" 2>/dev/null; return 0
    fi
    ASP_LOCAL_ROOT="$cand"
    export ASP_LOCAL_ROOT ASP_NOW_DIR="${ASP_NOW_DIR:-$cand/now}"
    phase "local disk: $ASP_LOCAL_ROOT ($fstype, ${free_gb} GB free)"
    local_out
    [[ -n "${ASP_VENV_TAR:-}" ]] || return 0
    if [[ ! -f "$ASP_VENV_TAR" ]]; then
        phase "ASP_VENV_TAR=$ASP_VENV_TAR not found; using $ASP_PYTHON"; return 0
    fi
    local site top
    site=$("$ASP_PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' 2>/dev/null || true)
    if [[ -n "$site" && "$site" -nt "$ASP_VENV_TAR" ]]; then
        phase "venv tarball older than $site (rebuild it); using $ASP_PYTHON"; return 0
    fi
    top=$(tar -tf "$ASP_VENV_TAR" 2>/dev/null | head -1 | cut -d/ -f1 || true)
    phase "unpacking $ASP_VENV_TAR to $ASP_LOCAL_ROOT"
    # --no-same-owner: inside a user namespace (ASP_NETNS) the shell is uid 0, and tar would then
    # try to give every file the archive's uid, which has no mapping there (EINVAL, 137k lines)
    tar --no-same-owner -C "$ASP_LOCAL_ROOT" -xf "$ASP_VENV_TAR" || { phase "unpack failed; using $ASP_PYTHON"; return 0; }
    export ASP_PYTHON="$ASP_LOCAL_ROOT/$top/bin/python" PATH="$ASP_LOCAL_ROOT/$top/bin:$PATH"
    phase "venv ready: $ASP_PYTHON"
}

# Run output on the local disk (ASP_LOCAL_OUT=1, the default with a local disk). Every traced
# process appends each event to $OUT/trace-<pid>.jsonl, and the servers' logs, progress.log
# and resources.jsonl are written as they happen; on the shared filesystem a metadata stall
# then blocks the traced process itself (a Mem0 add sat 26 s between two actions, a memory
# request 35 s before reaching the server, while the sampler stalled too). So OUT moves to
# $ASP_LOCAL_ROOT/out; a background loop copies it to the run directory every ASP_SYNC_S
# (15) s (appended bytes only), and cleanup_children makes a full final copy.
# ASP_OUT_FINAL is the run directory on the shared filesystem.
local_out() {
    [[ "${ASP_LOCAL_OUT:-1}" == 1 && -n "${ASP_LOCAL_ROOT:-}" && -z "${ASP_OUT_FINAL:-}" ]] || return 0
    local lo="$ASP_LOCAL_ROOT/out"
    mkdir -p "$lo" && cp -a --no-preserve=ownership "$OUT/." "$lo/" || { phase "local output: copy to $lo failed; writing to $OUT"; return 0; }
    # configs written before this point name the run directory for results: point them here
    local f
    for f in "$lo"/config.json "$lo"/configs/*.json; do
        [[ -f "$f" ]] && sed -i "s#$OUT/#$lo/#g" "$f"
    done
    export ASP_OUT_FINAL="$OUT"
    OUT="$lo"; export ASP_OUT="$OUT"
    phase "run output on local disk $OUT, copied to $ASP_OUT_FINAL every ${ASP_SYNC_S:-15} s"
    (
        trap 'exit 0' TERM
        while sleep "${ASP_SYNC_S:-15}"; do
            rsync -a --no-owner --no-group --append --exclude=.now --exclude='*.sock' "$OUT/" "$ASP_OUT_FINAL/" 2>/dev/null
        done
    ) &
    CHILDREN+=("$!")
}

# final_sync: full copy of the local run output to the run directory (end of run).
final_sync() {
    [[ -n "${ASP_OUT_FINAL:-}" && -d "$OUT" ]] || return 0
    rsync -a --no-owner --no-group --exclude=.now --exclude='*.sock' "$OUT/" "$ASP_OUT_FINAL/" \
        || { echo "final copy $OUT -> $ASP_OUT_FINAL failed; local output left in $OUT"; return 1; }
}

# stage_model NAME SRC -> prints the model directory vLLM should load.
# vLLM mmaps safetensors, so on a cold node every weight page is a small page-fault read
# from the shared filesystem: 32 GB took 870 s on one node and over 45 min with two jobs
# reading at once, against ~2 min when the node's page cache already held the files. Copying
# the directory to the node-local disk first (large sequential reads, ASP_STAGE_JOBS files in
# parallel, default 4) makes start-up independent of the page-cache state.
#   ASP_STAGE_MODELS=0   load from SRC as before
#   ASP_MODEL_CACHE=DIR  node-local directory kept across jobs (reused when complete); default
#                        $ASP_LOCAL_ROOT/models, which Slurm's per-job /tmp removes at job end
# Needs the local disk (setup_local_disk); otherwise SRC is used.
_file_bytes() {  # total size of the regular files under DIR (not directory entries; those differ per filesystem)
    find "$1" -type f ! -name .asp-complete -printf '%s\n' | awk '{s += $1} END {printf "%d", s}'
}
stage_model() {
    local name=$1 src=$2 base dest t0 dt bytes free_kb
    if [[ "${ASP_STAGE_MODELS:-1}" != 1 || ( -z "${ASP_LOCAL_ROOT:-}" && -z "${ASP_MODEL_CACHE:-}" ) ]]; then
        echo "$src"; return 0
    fi
    base="${ASP_MODEL_CACHE:-$ASP_LOCAL_ROOT/models}"
    dest="$base/$(basename "$src")"
    bytes=$(_file_bytes "$src")
    if [[ -f "$dest/.asp-complete" && "$(cat "$dest/.asp-complete")" == "$bytes" ]]; then
        phase "model $name: reusing $dest"
        echo "$dest"; return 0
    fi
    mkdir -p "$dest" || { phase "model $name: cannot create $dest; loading from $src"; echo "$src"; return 0; }
    free_kb=$(df --output=avail -k "$base" | tail -1)
    if (( free_kb * 1024 < bytes + 10 * 2**30 )); then
        phase "model $name: not enough local space at $base; loading from $src"
        echo "$src"; return 0
    fi
    t0=$(date +%s.%N)
    # directories first, in one process: parallel cp --parents racing to create the same
    # subdirectory (HF's .cache) fails with "cannot make directory: File exists" (job 17457840)
    if ( cd "$src" && find . -type d -print0 | xargs -0 -I{} mkdir -p "$dest"/{} \
            && find . -type f -printf '%s %p\n' | sort -rn | cut -d' ' -f2- \
            | xargs -P "${ASP_STAGE_JOBS:-4}" -I{} cp --parents {} "$dest"/ ); then
        if [[ "$(_file_bytes "$dest")" == "$bytes" ]]; then
            echo "$bytes" > "$dest/.asp-complete"
            dt=$(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')
            phase "model $name: staged $(( bytes / 2**20 )) MiB to $dest in ${dt} s ($(awk -v x="$bytes" -v t="$dt" 'BEGIN{printf "%.0f", x/1048576/(t>0?t:1)}') MiB/s)"
            echo "$dest"; return 0
        fi
    fi
    phase "model $name: staging to $dest failed; loading from $src"
    rm -rf "$dest"
    echo "$src"
}

# drop_model_cache DIR... : once the servers have loaded the weights to the GPU, ask the kernel
# to drop the page cache of the model files (posix_fadvise DONTNEED; no root needed). Staging
# and loading leave tens of GiB of model pages charged to the job's cgroup, which then sits
# at its memory limit, and the kernel reclaims them while the run goes: that reclaim (pgscan,
# direct reclaim stalls) lands in the measured processes. Pages a server still maps stay.
# ASP_DROP_MODEL_CACHE=0 keeps them.
drop_model_cache() {
    [[ "${ASP_DROP_MODEL_CACHE:-1}" == 1 ]] || return 0
    local cg before after
    cg=$(awk -F: '$1 == 0 {print "/sys/fs/cgroup" $3}' /proc/self/cgroup)
    before=$(cat "$cg/memory.current" 2>/dev/null || echo 0)
    "$ASP_PYTHON" - "$@" <<'PY' || true
import os, sys
n = 0
for d in sys.argv[1:]:
    if not d or not os.path.isdir(d):
        continue
    for root, _, files in os.walk(d):
        for f in files:
            try:
                fd = os.open(os.path.join(root, f), os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    n += 1
                finally:
                    os.close(fd)
            except OSError:
                pass
print(f'drop_model_cache: {n} files')
PY
    after=$(cat "$cg/memory.current" 2>/dev/null || echo 0)
    phase "model page cache dropped: job memory $(( before / 2**30 )) -> $(( after / 2**30 )) GiB"
}

# state_dir NAME -> prints a directory for a memory backend's stores (its TMPDIR):
# on local disk when available (copied to $OUT/NAME at exit), else $OUT/NAME.
state_dir() {
    local d="$OUT/$1"
    [[ -n "${ASP_LOCAL_ROOT:-}" ]] && d="$ASP_LOCAL_ROOT/state/$1"
    mkdir -p "$d"
    echo "$d"
}

# Model servers can take a long time to start when the shared filesystem is slow
# (vLLM imports and weights load from it): ASP_SERVER_WAIT_S, default 3600 s.
wait_health() {  # name url pid [tries of 5 s]
    local i
    for ((i = 0; i < ${4:-$(( ${ASP_SERVER_WAIT_S:-3600} / 5 ))}; i++)); do
        if curl -fsS "$2" > /dev/null 2>&1; then
            local port; port=$(sed -E 's#^[a-z]+://[^:/]+:([0-9]+).*#\1#' <<< "$2")
            if ! owns_port "$port" "$3"; then
                echo "$1: port $port answers but belongs to another process"
                phase "$1: port $port is served by another process (not pid $3); aborting"
                return 1
            fi
            echo "$1 ready"; phase "$1 ready after $(( i * 5 )) s (port $port)"; return 0
        fi
        kill -0 "$3" 2>/dev/null || { echo "$1 died"; phase "$1 died"; return 1; }
        sleep 5
    done
    echo "$1 not ready after $(( i * 5 )) s"; phase "$1 not ready after $(( i * 5 )) s"; return 1
}

# Qwen3-32B-FP8 + Qwen3-Embedding-0.6B on vLLM, flags as in the paper setup.
# THINKING=0 (default): the paper's no-think template.
# THINKING=1: Qwen3's own template (reasoning on), reasoning split out of the answer.
# THINKING=agent: Qwen3's own template, reasoning off by default and on only for the
#   agent's requests (shopping runner); Mem0's calls stay non-thinking.
# THINKING=raw: Qwen3's own template, reasoning left in the answer text, as
#   AMA-Bench serves it (AMA-Bench strips <think>...</think> itself).
# ASP_LLM_EAGER=1 adds --enforce-eager to the LLM (no CUDA graphs / torch.compile). The
#   default (0) was ~1.65x faster decode for a 27B FP8 model (18 -> 30 tok/s); the
#   embedding server stays eager (small model, its start-up matters more).
# ASP_EMBED_GPU_UTIL (0.05): the embedding model is 1.1 GiB and, as a pooling model, keeps no
#   KV cache; the old 0.15 held 21 GiB of an H200 and used 1. vLLM checks the budget against
#   its measured peak at start-up, so too small a value fails there, not during the run.
# GPU placement: the LLM takes the first ASP_VLLM_TP visible GPUs. The embedding server goes
#   to the next visible GPU when the job has one (the run-time labeler's GPU: the labeler is
#   sized to leave room, see start_labeler), so the agent's GPU serves only the agent and
#   Mem0's embedding calls never compete with its decode; with no spare GPU it shares the
#   LLM's. ASP_EMBED_GPU=N forces a visible-GPU index (as in CUDA_VISIBLE_DEVICES, 0-based).
#   Runs before 2026-12-22 had the embedding server on the LLM's GPU.
# Start order: by default one after the other, each sizing its KV cache from the GPU
#   memory still free. With both ASP_LLM_KV_BYTES and ASP_EMBED_KV_BYTES set the KV
#   caches are fixed and the servers start at the same time. vLLM still checks at start
#   that free memory >= utilization x total, so when the two share a GPU ASP_LLM_GPU_UTIL +
#   ASP_EMBED_GPU_UTIL must fit together; to reuse what a sequential run chose, take the
#   "KV cache" GiB figures from its vllm.log / vllm-embed.log.
# ASP_NSYS=1: run the vLLM server(s) under Nsight Systems (CUDA kernels, memcpy H2D/D2H/
# D2D with sizes, memsets, NVTX). Only the window from "model servers ready" to job
# teardown is captured: vLLM's CUDA profiler (--profiler-config profiler=cuda) is
# switched on and off through its /start_profile and /stop_profile endpoints, and nsys
# records only between them (--capture-range=cudaProfilerApi). Model loading and
# torch.compile are not in the report.
#   ASP_NSYS_BIN      nsys to use (default: nsys on PATH); 2025.x or newer for CUDA 12.8
#   ASP_NSYS_TARGETS  servers to profile: "llm" (default), "llm embed", "embed"
#   ASP_NSYS_MAX_ITERS  stop after this many engine iterations (0 = until teardown)
#   ASP_NSYS_GRAPH    --cuda-graph-trace: graph (default; one range per graph launch) or
#                     node (every kernel inside CUDA graphs; much larger, more overhead)
#   ASP_NSYS_WAIT_S   seconds to wait at teardown for nsys to write the report (600)
# Reports: $OUT/nsys-<server>.nsys-rep; analyse with python -m agent_state_profiler.analysis.gpu_transfers.
# Meant for short runs: a full shopping session gives a large report and some overhead.
NSYS_TARGETS=""
NSYS_WINDOW=0
nsys_prefix() {  # nsys_prefix NAME -> sets NSYS_CMD (empty unless NAME is profiled)
    NSYS_CMD=()
    [[ "${ASP_NSYS:-0}" == 1 && " ${ASP_NSYS_TARGETS:-llm} " == *" $1 "* ]] || return 0
    NSYS_TARGETS+=" $1"
    NSYS_CMD=("${ASP_NSYS_BIN:-nsys}" profile -o "$OUT/nsys-$1" --force-overwrite=true
        --trace=cuda,nvtx --sample=none --cpuctxsw=none --trace-fork-before-exec=true
        --cuda-graph-trace="${ASP_NSYS_GRAPH:-graph}"
        --capture-range=cudaProfilerApi --capture-range-end=stop --kill=sigterm --wait=all)
    NSYS_VLLM=(--profiler-config "{\"profiler\":\"cuda\",\"max_iterations\":${ASP_NSYS_MAX_ITERS:-0}}")
}
nsys_window() {  # nsys_window start|stop: open/close the capture on every profiled server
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

# GPU health check (monitor/gpu_check.py): load every GPU of the job for ASP_GPU_CHECK_S (20 s)
# and stop before anything else if one cannot hold its clocks (overheating, hardware
# slowdown), so a measured run does not start on a bad GPU. Writes $OUT/gpu_check.json.
#   ASP_GPU_CHECK=0             skip it
#   ASP_GPU_MIN_CLOCK_FRAC=0.5  ASP_GPU_MAX_TEMP_C=87   thresholds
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

# spare_gpu [N] -> the GPU for a server beside the LLM, as a CUDA_VISIBLE_DEVICES value: N if
# given, else the first visible GPU after the LLM's ASP_VLLM_TP; empty when there is none.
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

start_models() {
    # ASP_DRY_RUN=1: stop here, after the run dir and configs are written (no GPU needed).
    if [[ "${ASP_DRY_RUN:-0}" == 1 ]]; then echo "dry run: stopping before model servers; run dir $OUT"; exit 0; fi
    setup_local_disk
    gpu_check || exit 3
    local llm_model embed_model
    llm_model=$(stage_model llm "$ASP_LLM_MODEL")
    embed_model=$(stage_model embed "$ASP_EMBED_MODEL")
    local template=(--chat-template "$ASP_MEMORYARENA/local_runs/qwen3_32b_no_think.jinja")
    [[ "${THINKING:-0}" == 1 ]] && template=(--reasoning-parser qwen3)
    [[ "${THINKING:-0}" == raw ]] && template=()
    # THINKING=agent: reasoning off by default (memory backends' calls), on only for the
    # agent's requests (the shopping runner adds enable_thinking=true; ASP_AGENT_THINKING)
    [[ "${THINKING:-0}" == agent ]] && template=(--reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking": false}')
    # ASP_MAX_MODEL_LEN above the model's native window (ASP_LLM_NATIVE_LEN, 32768 for
    # Qwen3-32B): YaRN rope scaling, factor = max-model-len / native (Qwen's recipe)
    local tools=(--enable-auto-tool-choice --tool-call-parser hermes)
    if [[ "$ASP_LLM_FAMILY" == gpt-oss ]]; then
        # gpt-oss always reasons (harmony format); the amount is set per request with
        # reasoning_effort (the shopping runner: ASP_AGENT_REASONING_EFFORT). THINKING is ignored.
        template=(--reasoning-parser openai_gptoss)
        tools=(--enable-auto-tool-choice --tool-call-parser openai)
    fi
    local default_native=32768; [[ "$ASP_LLM_FAMILY" == gpt-oss ]] && default_native=131072
    local yarn=() native="${ASP_LLM_NATIVE_LEN:-$default_native}"
    if (( ASP_MAX_MODEL_LEN > native )); then
        # vLLM >= 0.12 reads rope_parameters (the legacy rope_scaling key is folded in
        # before overrides apply, so overriding it alone is ignored); keep rope_theta
        local theta; theta=$("$ASP_PYTHON" -c "import json,sys;print(json.load(open(sys.argv[1]+'/config.json')).get('rope_theta',1000000))" "$llm_model")
        yarn=(--hf-overrides "{\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":$(awk "BEGIN{print $ASP_MAX_MODEL_LEN/$native}"),\"original_max_position_embeddings\":$native,\"rope_theta\":$theta}}")
    fi
    local eager=() llm_kv=() embed_kv=() parallel=0 llm_pid embed_pid prefix=()
    [[ "${ASP_LLM_EAGER:-0}" == 1 ]] && eager=(--enforce-eager)
    # Prefix caching (ASP_PREFIX_CACHE=1, the default): vLLM leaves it off for hybrid Mamba
    # models such as Qwen3.8 unless asked; with it, repeated prompt prefixes (Letta resends its
    # context every step) skip prefill. Hybrid models cache Mamba state per block (vLLM's
    # mamba_cache_mode, experimental). ASP_PREFIX_CACHE=0 turns it off explicitly.
    if [[ "${ASP_PREFIX_CACHE:-1}" == 1 ]]; then prefix=(--enable-prefix-caching); else prefix=(--no-enable-prefix-caching); fi
    if [[ -n "${ASP_LLM_KV_BYTES:-}" && -n "${ASP_EMBED_KV_BYTES:-}" ]]; then
        parallel=1
        llm_kv=(--kv-cache-memory-bytes "$ASP_LLM_KV_BYTES")
        embed_kv=(--kv-cache-memory-bytes "$ASP_EMBED_KV_BYTES")
    fi
    start_sampler
    local NSYS_CMD=() NSYS_VLLM=() llm_nsys=() llm_prof=() embed_nsys=() embed_prof=()
    nsys_prefix llm; llm_nsys=("${NSYS_CMD[@]}"); llm_prof=("${NSYS_VLLM[@]}")
    NSYS_VLLM=(); nsys_prefix embed; embed_nsys=("${NSYS_CMD[@]}"); embed_prof=("${NSYS_VLLM[@]}")
    [[ -n "$NSYS_TARGETS" ]] && phase "nsys on:$NSYS_TARGETS ($("${ASP_NSYS_BIN:-nsys}" --version 2>&1 | tail -1))"
    phase "starting LLM server ($ASP_LLM_NAME, eager=${ASP_LLM_EAGER:-0}, thinking=${THINKING:-0}, prefix-cache=${ASP_PREFIX_CACHE:-1}, max-model-len=$ASP_MAX_MODEL_LEN${yarn:+ yarn}${llm_kv:+, kv=$ASP_LLM_KV_BYTES bytes})"
    "${llm_nsys[@]}" "$ASP_PYTHON" -m vllm.entrypoints.openai.api_server "${llm_prof[@]}" \
        --model "$llm_model" --served-model-name "$ASP_LLM_NAME" \
        --host 127.0.0.1 --port "$ASP_LLM_PORT" --dtype auto \
        --gpu-memory-utilization "$ASP_LLM_GPU_UTIL" "${llm_kv[@]}" --max-model-len "$ASP_MAX_MODEL_LEN" "${eager[@]}" \
        --tensor-parallel-size "$ASP_VLLM_TP" "${prefix[@]}" \
        "${tools[@]}" "${template[@]}" "${yarn[@]}" ${ASP_LLM_EXTRA_ARGS:-} \
        > "$OUT/vllm.log" 2>&1 &
    llm_pid=$!
    CHILDREN+=("$llm_pid")
    start_labeler || return 1          # on its own GPU: loads while the LLM does (was after it: +150 s)
    if (( ! parallel )); then
        wait_health LLM "http://127.0.0.1:$ASP_LLM_PORT/health" "$llm_pid" || { tail -60 "$OUT/vllm.log"; return 1; }
    fi
    local embed_gpu embed_env=()
    embed_gpu=$(spare_gpu "${ASP_EMBED_GPU:-}")
    [[ -n "$embed_gpu" ]] && embed_env=(CUDA_VISIBLE_DEVICES="$embed_gpu")
    if [[ -n "$embed_gpu" ]]; then phase "starting embedding server (visible GPU $embed_gpu, apart from the LLM)"; else phase "starting embedding server (on the LLM GPU)"; fi
    env "${embed_env[@]}" "${embed_nsys[@]}" "$ASP_PYTHON" -m vllm.entrypoints.openai.api_server "${embed_prof[@]}" \
        --model "$embed_model" --served-model-name Qwen/Qwen3-Embedding-0.6B \
        --host 127.0.0.1 --port "$ASP_EMBED_PORT" --dtype bfloat16 --enforce-eager \
        --gpu-memory-utilization "$ASP_EMBED_GPU_UTIL" "${embed_kv[@]}" --runner pooling --convert embed \
        > "$OUT/vllm-embed.log" 2>&1 &
    embed_pid=$!
    CHILDREN+=("$embed_pid")
    if (( parallel )); then
        wait_health LLM "http://127.0.0.1:$ASP_LLM_PORT/health" "$llm_pid" || { tail -60 "$OUT/vllm.log"; return 1; }
    fi
    wait_health embed "http://127.0.0.1:$ASP_EMBED_PORT/health" "$embed_pid" || { tail -60 "$OUT/vllm-embed.log"; return 1; }
    wait_labeler || return 1
    drop_model_cache "$llm_model" "$embed_model" "${LABELER_MODEL_DIR:-}"
    start_adapter
    nsys_window start
}

# Run-time state labeler server (taxonomy/runtime_labeler.py). The adapter labels states while the
# run goes with an LLM; on the agent's GPU those calls would compete with the agent and change
# what is measured, so the labeler gets its own vLLM on a GPU the agent does not use (the
# job asks for two; submit_slurm.sh does that unless ASP_LABELER=off). Default model: the
# offline labeler's (ASP_LABELER_MODEL_PATH, default <models>/gpt-oss-120b), so run-time and
# offline labels come from the same model. If the labeler cannot start (no second GPU, no
# model, server failed) the job stops here: a run without it has no run-time taxonomy states and no
# label_timing, which is what these runs are for. ASP_LABELER=off runs without it on purpose.
# start_labeler launches it right after the LLM server, so the two load at the same time on
# their own GPUs; wait_labeler, after the embedding server is up, waits for it.
# It shares its GPU with the embedding server (start_models), so its memory is sized for its
# real load, not vLLM's default: one short segment per request, at most a few at a time. In a
# 32-minute shopping run the labeler answered 422 segments with at most 2 requests in flight
# and used 0.2 % of a 730k-token KV cache; gpt-oss-120b's weights are 65.6 GiB, so 0.55 of an
# H200 leaves ~8 GiB of KV (100k+ tokens) and the embedding server's 0.15 fits beside it.
#   ASP_LABELER=off           no labeler
#   ASP_LABELER_GPU=N         visible-GPU index for it (default: the first GPU after the LLM's)
#   ASP_LABELER_GPU_UTIL      vLLM --gpu-memory-utilization (default 0.55)
#   ASP_LABELER_MAX_MODEL_LEN vLLM --max-model-len (default 16384; segments are far shorter)
#   ASP_LABELER_BASE_URL/_MODEL  an existing server instead (nothing is started)
start_labeler() {
    [[ "${ASP_LABELER:-llm}" == off ]] && { phase "run-time labeler off"; return 0; }
    [[ -n "${ASP_LABELER_BASE_URL:-}" ]] && { phase "run-time labeler: $ASP_LABELER_BASE_URL"; return 0; }
    local gpu src model port
    gpu=$(spare_gpu "${ASP_LABELER_GPU:-}")
    if [[ -z "$gpu" ]]; then
        echo "run-time labeler: no GPU after the LLM's (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}, TP ${ASP_VLLM_TP:-1}); stopping (ASP_LABELER=off to run without it)" >&2
        return 1
    fi
    src="${ASP_LABELER_MODEL_PATH:-$(dirname "$ASP_LLM_MODEL")/gpt-oss-120b}"
    [[ -f "$src/config.json" ]] || { echo "run-time labeler: model $src not found; stopping (ASP_LABELER=off to run without it)" >&2; return 1; }
    model=$(stage_model label "$src")
    LABELER_MODEL_DIR=$model
    port=$(( ASP_LLM_PORT + 6 ))
    phase "starting run-time labeler server ($(basename "$src") on GPU $gpu, port $port)"
    CUDA_VISIBLE_DEVICES="$gpu" "$ASP_PYTHON" -m vllm.entrypoints.openai.api_server \
        --model "$model" --served-model-name "asp-labeler/$(basename "$src")" \
        --host 127.0.0.1 --port "$port" --gpu-memory-utilization "${ASP_LABELER_GPU_UTIL:-0.55}" \
        --max-model-len "${ASP_LABELER_MAX_MODEL_LEN:-16384}" \
        --enable-prefix-caching --reasoning-parser openai_gptoss \
        > "$OUT/vllm-labeler.log" 2>&1 &
    LABELER_PID=$!
    LABELER_URL="http://127.0.0.1:$port"
    LABELER_NAME="asp-labeler/$(basename "$src")"
    CHILDREN+=("$LABELER_PID")
}

# wait_labeler: the server start_labeler launched is up (or was not needed). Exports
# ASP_LABELER_BASE_URL / ASP_LABELER_MODEL for the adapter daemon.
wait_labeler() {
    [[ -n "${LABELER_PID:-}" ]] || return 0
    if wait_health labeler "$LABELER_URL/health" "$LABELER_PID"; then
        export ASP_LABELER_BASE_URL="$LABELER_URL/v1" ASP_LABELER_MODEL="$LABELER_NAME"
    else
        tail -30 "$OUT/vllm-labeler.log"
        echo "run-time labeler server failed (see vllm-labeler.log); stopping (ASP_LABELER=off to run without it)" >&2
        return 1
    fi
}

# Real-time adapter (src/agent_state_profiler/adapter): one daemon receives every process's
# trace events over a unix socket, builds the Action-State graph live and sends hint
# hint words to its backend as they change. ASP_ADAPTER=log (default; request stream in
# $OUT/adapter_requests.jsonl) | shm (states as /dev/shm objects + madvise) | off.
# Started before the memory/env servers and the runner, which inherit ASP_ADAPTER_SOCKET.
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
