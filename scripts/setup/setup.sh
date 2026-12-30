#!/bin/bash
# One-time setup: fetch the benchmarks at their pinned commits:
#   MemoryArena + the paper port (patches/memoryarena/port.patch)
#   AMA-Bench, unmodified (its extra memory methods live in src/agent_state_profiler/workloads/ama_bench)
#   BEAM, unmodified (runner in src/agent_state_profiler/workloads/beam), plus its evaluation assets
# Safe to re-run: an already-patched checkout is verified, not patched twice.
#   bash scripts/setup/setup.sh            # uses third_party/*
#   ASP_MEMORYARENA=/path ASP_AMA_BENCH=/path bash scripts/setup/setup.sh
#   ASP_BEAM_VENV=1 bash scripts/setup/setup.sh   # also BEAM's own environment (rag / light methods)
# Needs network: run it on a login node, not inside a job.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MA="${ASP_MEMORYARENA:-$ROOT/third_party/MemoryArena}"
PIN=6cd9de14b71915e39ac742a20dc33785e14b6aab
PATCH="$ROOT/patches/memoryarena/port.patch"
PATCH_SHA=e7e835cb2ba4b61a210a53674144a873f40a27ea74c7a007d5a0d339b94d3cb0

# --- MemoryArena: pinned upstream + port.patch ---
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

# --- AMA-Bench: pinned upstream, no patch ---
AMA="${ASP_AMA_BENCH:-$ROOT/third_party/AMA-Bench}"
AMA_PIN=ddfd319e0be33424288c13806f1eafc63e625b59
if [[ "$AMA" == "$ROOT/third_party/AMA-Bench" ]]; then
    git -C "$ROOT" submodule update --init third_party/AMA-Bench
fi
[[ "$(git -C "$AMA" rev-parse HEAD)" == "$AMA_PIN" ]] || { echo "AMA-Bench not at $AMA_PIN"; exit 1; }
[[ -z "$(git -C "$AMA" diff --name-only)" ]] \
    || { echo "AMA-Bench has local edits; it is used unmodified. Reset with: git -C $AMA checkout ."; exit 1; }
[[ -f "$AMA/src/run.py" && -f "$AMA/src/method_register.py" ]] || { echo "AMA-Bench checkout incomplete"; exit 1; }
echo "AMA-Bench ready at $AMA (upstream $AMA_PIN)"

# --- BEAM: pinned upstream, no patch; its data ships in the repo (chats/) ---
# Its evaluation also needs json_repair (installed into ASP_BEAM_PYDEPS, not the venv, so the
# venv and its tarball stay as they are), nltk punkt and the sentence-transformers models it
# loads by name (all-MiniLM-L6-v2, bge-base/large; its RAG method bge-small). Runs are offline
# (private network namespace), so these are fetched here, on a node with network.
BEAM="${ASP_BEAM:-$ROOT/third_party/BEAM}"
BEAM_PIN=b2da22eac88bb0874c64665f13457eb99835774a
if [[ "$BEAM" == "$ROOT/third_party/BEAM" ]]; then
    git -C "$ROOT" submodule update --init third_party/BEAM
fi
[[ "$(git -C "$BEAM" rev-parse HEAD)" == "$BEAM_PIN" ]] || { echo "BEAM not at $BEAM_PIN"; exit 1; }
[[ -z "$(git -C "$BEAM" diff --name-only)" ]] \
    || { echo "BEAM has local edits; it is used unmodified. Reset with: git -C $BEAM checkout ."; exit 1; }
[[ -f "$BEAM/src/prompts.py" && -f "$BEAM/chats/100K/1/chat.json" ]] || { echo "BEAM checkout incomplete"; exit 1; }
site="${ASP_SITE:-$ROOT/configs/site.env}"
# shellcheck source=/dev/null
[[ -f "$site" ]] && { set -a; . "$site"; set +a; }
PY="${ASP_PYTHON:-python3}"
CACHE="${ASP_CACHE_DIR:-$ROOT/.cache}"
: "${ASP_BEAM_PYDEPS:=$CACHE/beam-pydeps}" "${NLTK_DATA:=$CACHE/nltk_data}"
[[ -d "$ASP_BEAM_PYDEPS/json_repair" ]] || "$PY" -m pip install -q --no-deps --target "$ASP_BEAM_PYDEPS" json_repair
"$PY" - "$NLTK_DATA" <<'PY'
import sys
import nltk
from huggingface_hub import snapshot_download
for d in ("punkt", "punkt_tab", "stopwords"):  # stopwords: Letta passage insert (job 17854491)
    nltk.download(d, download_dir=sys.argv[1], quiet=True)
for repo in ("BAAI/bge-small-en-v1.5", "BAAI/bge-base-en-v1.5", "BAAI/bge-large-en-v1.5",
             "sentence-transformers/all-MiniLM-L6-v2"):
    snapshot_download(repo, allow_patterns=["*.json", "*.txt", "*.safetensors", "*.model", "1_Pooling/*", "sentence_*"])
PY
# BEAM's own rag / light methods need its pinned stack (langchain 0.3, openai 1.x): a separate
# environment, built only on request (ASP_BEAM_VENV=1), with CPU torch (its retrievers are small).
if [[ "${ASP_BEAM_VENV:-0}" == 1 ]]; then
    BV="${ASP_BEAM_VENV_DIR:-$(dirname "$ASP_BEAM_PYDEPS")/beam-venv}"
    BASE="$("$PY" -c 'import sys; print(sys.base_prefix)')/bin/python3"
    [[ -x "$BV/bin/python" ]] || "$BASE" -m venv "$BV"
    "$BV/bin/pip" install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
    "$BV/bin/pip" install -q -r "$BEAM/requirements.txt"
    echo "BEAM environment for rag / light: $BV"
fi
echo "BEAM ready at $BEAM (upstream $BEAM_PIN; json_repair in $ASP_BEAM_PYDEPS, nltk data in $NLTK_DATA)"
