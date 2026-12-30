# shellcheck shell=bash
# Node-local disk for run state and output (part of scripts/lib.sh).
#   setup_local_disk   pick the local root, unpack the venv tarball, move OUT there (start_models)
#   local_out          move run output to the local disk, synced back in the background
#   final_sync         full copy of the local output to the run directory (cleanup_children)
#   state_dir NAME     directory for a memory backend's stores (its TMPDIR)
#
# Why (ASP_LOCAL_DISK=1, the default): on a cluster the venv, the vLLM caches and the memory
# stores usually live on a shared filesystem whose metadata is slow. Importing vLLM from a 12 GB
# venv took ~10 min per process there, and Qdrant inserts stalled for minutes. With a local disk:
#   - memory-store state (state_dir) lives on it and is copied to $OUT at exit;
#   - run output lives on it and is synced to the run directory (local_out);
#   - ASP_VENV_TAR, if set, is a tarball of the venv (one directory at its top level), unpacked
#     there and used as ASP_PYTHON; skipped with a warning when the venv's site-packages is
#     newer than the tarball. Build it once, off the GPU node:
#       tar -C "$(dirname "$VENV")" -cf venv.tar "$(basename "$VENV")"
#       touch -r "$VENV"/lib/python3*/site-packages -d '+1 sec' venv.tar
# The local root is ASP_LOCAL_DIR (default $TMPDIR or /tmp) /asp-<job id>; it is not used when
# it is on a shared filesystem or has less than ASP_LOCAL_MIN_GB (40) free.
# ASP_CACHE_DIR, if set, holds VLLM_CACHE_ROOT and TRITON_CACHE_DIR (torch.compile and Triton
# kernels, reused across jobs; keeps them out of a small home quota).
setup_local_disk() {
    ASP_LOCAL_ROOT=""
    if [[ -n "${ASP_CACHE_DIR:-}" ]]; then
        export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$ASP_CACHE_DIR/vllm}"
        export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$ASP_CACHE_DIR/triton}"
    fi
    [[ "${ASP_LOCAL_DISK:-1}" == 1 ]] || return 0

    # --- the local root: must be node-local and have room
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

    # --- the venv tarball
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
    # --no-same-owner: inside the user namespace (ASP_NETNS) the shell is uid 0, and tar would
    # then give every file the archive's uid, which has no mapping there (EINVAL, 137k lines)
    tar --no-same-owner -C "$ASP_LOCAL_ROOT" -xf "$ASP_VENV_TAR" || { phase "unpack failed; using $ASP_PYTHON"; return 0; }
    export ASP_PYTHON="$ASP_LOCAL_ROOT/$top/bin/python" PATH="$ASP_LOCAL_ROOT/$top/bin:$PATH"
    phase "venv ready: $ASP_PYTHON"
}

# Run output on the local disk (ASP_LOCAL_OUT=1, the default with a local disk).
# Every traced process appends each event to $OUT/trace-<pid>.jsonl, and the servers' logs,
# progress.log and resources.jsonl are written as they happen; on the shared filesystem a
# metadata stall then blocks the traced process itself (a Mem0 add sat 26 s between two
# actions, a memory request 35 s before reaching the server, while the sampler stalled too).
# So OUT moves to $ASP_LOCAL_ROOT/out, a background loop copies it (appended bytes only) to the
# run directory every ASP_SYNC_S (15) s, and cleanup_children makes a full final copy.
# ASP_OUT_FINAL is then the run directory on the shared filesystem.
local_out() {
    [[ "${ASP_LOCAL_OUT:-1}" == 1 && -n "${ASP_LOCAL_ROOT:-}" && -z "${ASP_OUT_FINAL:-}" ]] || return 0
    local lo="$ASP_LOCAL_ROOT/out"
    # shellcheck disable=SC2015  # a failed mkdir or cp both mean: stay on the shared filesystem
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
            # --append-verify, not --append: a file rewritten in place (BEAM's answer files, once per
            # question type) got the new tail appended to the old copy, which final_sync then took
            # as up to date (same size and time; 6 BEAM runs of 2026-12-29). With -verify a file
            # whose start changed fails the check and is sent again in full.
            rsync -a --no-owner --no-group --append-verify --exclude=.now --exclude='*.sock' "$OUT/" "$ASP_OUT_FINAL/" 2>/dev/null
        done
    ) &
    CHILDREN+=("$!")
}

# final_sync: full copy of the local run output to the run directory (end of run).
final_sync() {
    [[ -n "${ASP_OUT_FINAL:-}" && -d "$OUT" ]] || return 0
    # --checksum: compare contents, not size and time (see the periodic copy above)
    rsync -a --checksum --no-owner --no-group --exclude=.now --exclude='*.sock' "$OUT/" "$ASP_OUT_FINAL/" \
        || { echo "final copy $OUT -> $ASP_OUT_FINAL failed; local output left in $OUT"; return 1; }
}

# state_dir NAME -> prints a directory for a memory backend's stores (its TMPDIR): on the local
# disk when there is one (cleanup_children copies it to $OUT/NAME at exit), else $OUT/NAME.
state_dir() {
    local d="$OUT/$1"
    [[ -n "${ASP_LOCAL_ROOT:-}" ]] && d="$ASP_LOCAL_ROOT/state/$1"
    mkdir -p "$d"
    echo "$d"
}
