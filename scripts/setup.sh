#!/bin/bash
# Fetch MemoryArena at the pinned commit and apply the paper port on top of it.
# Safe to re-run: an already-patched checkout is verified, not patched twice.
#   bash scripts/setup.sh            # uses third_party/MemoryArena
#   ASP_MEMORYARENA=/path bash scripts/setup.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MA="${ASP_MEMORYARENA:-$ROOT/third_party/MemoryArena}"
PIN=6cd9de14b71915e39ac742a20dc33785e14b6aab
PATCH="$ROOT/patches/memoryarena/port.patch"
PATCH_SHA=e7e835cb2ba4b61a210a53674144a873f40a27ea74c7a007d5a0d339b94d3cb0
# Files the port adds; all must exist after patching (a partial copy is what broke
# earlier runs, e.g. run_math.py importing a missing monitoring_helpers).
MARKERS=(monitoring_helpers.py cpu_monitor.py gpu_monitor.py memory/call_log.py
         memory/embedding_config.py memory/memory_systems/bm25.py
         memory/memory_systems/_vendor/mem0/__init__.py
         configs/formal_reasoning_configs/phys_local_qwen32b_base.json
         env/env_systems/formal_reasoning_env/eval_math_judgements.py
         local_runs/qwen3_32b_no_think.jinja)

echo "$PATCH_SHA  $PATCH" | sha256sum -c --quiet - || { echo "port.patch checksum mismatch"; exit 1; }

if [[ "$MA" == "$ROOT/third_party/MemoryArena" ]]; then
    git -C "$ROOT" submodule update --init third_party/MemoryArena
fi
[[ -d "$MA/.git" || -f "$MA/.git" ]] || { echo "$MA is not a git checkout of MemoryArena"; exit 1; }
HEAD=$(git -C "$MA" rev-parse HEAD)
[[ "$HEAD" == "$PIN" ]] || { echo "MemoryArena at $HEAD, expected $PIN"; exit 1; }

if [[ -f "$MA/memory/memory_systems/bm25.py" ]]; then
    # Already patched. The patched files must reverse-apply cleanly (no edits on top of the
    # port), and no other tracked file may be modified. Untracked run leftovers are allowed.
    reset_hint="reset it with: git -C $MA checkout . && git -C $MA clean -fdx && bash $0"
    git -C "$MA" apply --check --reverse --binary "$PATCH" 2>/dev/null \
        || { echo "$MA has edits on top of port.patch; $reset_hint"; exit 1; }
    extra=$(comm -23 <(git -C "$MA" diff --name-only | sort) \
                     <(sed -n 's|^diff --git a/\([^ ]*\) b/.*|\1|p' "$PATCH" | sort))
    [[ -z "$extra" ]] || { echo "files modified outside port.patch:"; echo "$extra"; echo "$reset_hint"; exit 1; }
    echo "port.patch already applied"
else
    git -C "$MA" apply --binary --whitespace=nowarn "$PATCH"
    echo "port.patch applied"
fi

missing=0
for f in "${MARKERS[@]}"; do [[ -e "$MA/$f" ]] || { echo "missing after patch: $f"; missing=1; }; done
(( missing == 0 )) || exit 1
echo "MemoryArena ready at $MA (upstream $PIN + port.patch)"
