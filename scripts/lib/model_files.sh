# shellcheck shell=bash
# Model weights on the node (part of scripts/lib.sh).
#   stage_model NAME SRC      copy a model directory to the local disk; prints the directory to load
#   drop_model_cache DIR...   drop the page cache of model files once the servers have loaded them

# --- stage_model NAME SRC -> prints the model directory vLLM should load
# vLLM mmaps safetensors, so on a cold node every weight page is a small page-fault read from
# the shared filesystem: 32 GB took 870 s on one node and over 45 min with two jobs reading at
# once, against ~2 min when the node's page cache already held the files. Copying the directory
# to the node-local disk first (large sequential reads, ASP_STAGE_JOBS (4) files in parallel)
# makes start-up independent of the page-cache state.
#   ASP_STAGE_MODELS=0   load from SRC
#   ASP_MODEL_CACHE=DIR  node-local directory kept across jobs (reused when complete); default
#                        $ASP_LOCAL_ROOT/models, which Slurm's per-job /tmp removes at job end
# Needs the local disk (setup_local_disk) or ASP_MODEL_CACHE; otherwise SRC is used.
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
    # .asp-complete holds the byte count of a finished copy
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
    # Directories first, in one process: parallel cp --parents racing to create the same
    # subdirectory (HF's .cache) fails with "cannot make directory: File exists" (job 17457840).
    # Then the files, largest first, ASP_STAGE_JOBS at a time.
    if ( cd "$src" && find . -type d -print0 | xargs -0 -I{} mkdir -p "$dest"/{} \
            && find . -type f -printf '%s %p\n' | sort -rn | cut -d' ' -f2- \
            | xargs -P "${ASP_STAGE_JOBS:-4}" -I{} cp --parents {} "$dest"/ ); then
        if [[ "$(_file_bytes "$dest")" == "$bytes" ]]; then
            echo "$bytes" > "$dest/.asp-complete"
            dt=$(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')
            phase "model $name: staged $(( bytes / 2**20 )) MiB to $dest in ${dt} s ($(awk -v x="$bytes" -v t="$dt" 'BEGIN{printf "%.0f", x/1048576/(t>0?t:1)}') MiB/s)"
            # The copy leaves the source's pages (and the copy's, once written back) charged to
            # the job: with three models (~92 GB) the job sat at its 128 GiB limit while the LLM
            # server started, and its CUDA graph capture stalled for 15+ min (job 17854464).
            # stdout is this function's result, so the report goes to stderr.
            drop_model_cache "$src" "$dest" >&2
            echo "$dest"; return 0
        fi
    fi
    phase "model $name: staging to $dest failed; loading from $src"
    rm -rf "$dest"
    echo "$src"
}

# --- drop_model_cache DIR...
# Once the servers have loaded the weights to the GPU, ask the kernel to drop the page cache of
# the model files (posix_fadvise DONTNEED; no root needed). Staging and loading leave tens of
# GiB of model pages charged to the job's cgroup, which then sits at its memory limit, and the
# kernel reclaims them while the run goes: that reclaim (pgscan, direct reclaim stalls) lands
# in the measured processes. Pages a server still maps stay.
#   ASP_DROP_MODEL_CACHE=0   keep them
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
