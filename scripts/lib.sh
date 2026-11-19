# Shared by the scripts/run_*.sh launchers; source it, do not run it.
# Needs ASP_ROOT (the repo root) set by the caller.

load_site() {
    local site="${ASP_SITE:-$ASP_ROOT/configs/site.env}"
    if [[ -f "$site" ]]; then
        set -a; . "$site"; set +a
    elif [[ -n "${ASP_SITE:-}" ]]; then
        echo "ASP_SITE=$ASP_SITE not found"; exit 1
    fi
    : "${ASP_PYTHON:=python}"
    : "${ASP_RUNS_DIR:=$ASP_ROOT/runs}"
    : "${ASP_MEMORYARENA:=$ASP_ROOT/third_party/MemoryArena}"
    : "${ASP_LLM_MODEL:?set ASP_LLM_MODEL (path to Qwen3-32B-FP8) in configs/site.env}"
    : "${ASP_EMBED_MODEL:?set ASP_EMBED_MODEL (path to Qwen3-Embedding-0.6B) in configs/site.env}"
    : "${ASP_VLLM_TP:=1}" "${ASP_LLM_GPU_UTIL:=0.75}" "${ASP_EMBED_GPU_UTIL:=0.15}" "${ASP_MAX_MODEL_LEN:=32768}"
    : "${ASP_LLM_PORT:=18080}" "${ASP_EMBED_PORT:=18081}" "${ASP_MEM_PORT:=18000}"
    : "${ASP_ENV_PORT:=18001}" "${ASP_SHOP_ENV_PORT:=18005}" "${ASP_WEBSHOP_PORT:=36004}"
    # Child processes (config generators, runners) read these, so export the defaults too.
    export ASP_PYTHON ASP_MEMORYARENA ASP_RUNS_DIR ASP_LLM_MODEL ASP_EMBED_MODEL \
        ASP_VLLM_TP ASP_LLM_GPU_UTIL ASP_EMBED_GPU_UTIL ASP_MAX_MODEL_LEN \
        ASP_LLM_PORT ASP_EMBED_PORT ASP_MEM_PORT ASP_ENV_PORT ASP_SHOP_ENV_PORT ASP_WEBSHOP_PORT
    [[ -f "$ASP_MEMORYARENA/memory/memory_systems/bm25.py" ]] \
        || { echo "MemoryArena not prepared at $ASP_MEMORYARENA; run scripts/setup.sh"; exit 1; }
    # Local endpoints only; the OpenAI SDK just needs a non-empty key.
    export OPENAI_API_KEY="${OPENAI_API_KEY:-local-placeholder}"
    export OPENAI_BASE_URL="http://127.0.0.1:$ASP_LLM_PORT/v1"
    export OPENAI_MAX_RETRIES=1 MEM0_TELEMETRY=false HF_HUB_DISABLE_XET=1
    export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" PYTHONDONTWRITEBYTECODE=1
    export PYTHONPATH="$ASP_ROOT/src:$ASP_MEMORYARENA${PYTHONPATH:+:$PYTHONPATH}"
    [[ -n "${JAVA_HOME:-}" ]] && export PATH="$JAVA_HOME/bin:$PATH"
    return 0
}

# new_run_dir LABEL -> sets OUT, creates it, records host/GPU/commits.
new_run_dir() {
    OUT="$ASP_RUNS_DIR/$(date +%Y%m%d-%H%M%S)_$1${SLURM_JOB_ID:+_$SLURM_JOB_ID}"
    [[ -e "$OUT" ]] && { echo "$OUT already exists"; exit 1; }
    mkdir -p "$OUT"
    export ASP_OUT="$OUT"
    hostname > "$OUT/host.txt"
    nvidia-smi > "$OUT/gpu-info.txt" 2>&1 || true
    {
        echo "agent-state-profiler $(git -C "$ASP_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)$(git -C "$ASP_ROOT" diff --quiet 2>/dev/null || echo ' (dirty)')"
        echo "MemoryArena $(git -C "$ASP_MEMORYARENA" rev-parse HEAD) + port.patch"
    } > "$OUT/versions.txt"
    "$ASP_PYTHON" -m pip freeze > "$OUT/pip-freeze.txt" 2>/dev/null || true
}

CHILDREN=()
cleanup_children() {
    local child
    for child in "${CHILDREN[@]}"; do kill "$child" 2>/dev/null || true; done
}

# Model servers can take a long time to start when the shared filesystem is slow
# (vLLM imports and weights load from it): ASP_SERVER_WAIT_S, default 3600 s.
wait_health() {  # name url pid [tries of 5 s]
    local i
    for ((i = 0; i < ${4:-$(( ${ASP_SERVER_WAIT_S:-3600} / 5 ))}; i++)); do
        if curl -fsS "$2" > /dev/null 2>&1; then echo "$1 ready"; return 0; fi
        kill -0 "$3" 2>/dev/null || { echo "$1 died"; return 1; }
        sleep 5
    done
    echo "$1 not ready after $(( i * 5 )) s"; return 1
}

# Qwen3-32B-FP8 + Qwen3-Embedding-0.6B on vLLM, flags as in the paper setup.
# THINKING=0 (default): the paper's no-think template.
# THINKING=1: Qwen3's own template (reasoning on), reasoning split out of the answer.
# THINKING=raw: Qwen3's own template, reasoning left in the answer text, as
#   AMA-Bench serves it (AMA-Bench strips <think>...</think> itself).
# Started one after the other: each sizes itself from the GPU memory still free.
start_models() {
    # ASP_DRY_RUN=1: stop here, after the run dir and configs are written (no GPU needed).
    if [[ "${ASP_DRY_RUN:-0}" == 1 ]]; then echo "dry run: stopping before model servers; run dir $OUT"; exit 0; fi
    local template=(--chat-template "$ASP_MEMORYARENA/local_runs/qwen3_32b_no_think.jinja")
    [[ "${THINKING:-0}" == 1 ]] && template=(--reasoning-parser qwen3)
    [[ "${THINKING:-0}" == raw ]] && template=()
    "$ASP_PYTHON" -m vllm.entrypoints.openai.api_server \
        --model "$ASP_LLM_MODEL" --served-model-name Qwen/Qwen3-32B \
        --host 127.0.0.1 --port "$ASP_LLM_PORT" --dtype auto \
        --gpu-memory-utilization "$ASP_LLM_GPU_UTIL" --max-model-len "$ASP_MAX_MODEL_LEN" --enforce-eager \
        --tensor-parallel-size "$ASP_VLLM_TP" \
        --enable-auto-tool-choice --tool-call-parser hermes \
        "${template[@]}" \
        > "$OUT/vllm.log" 2>&1 &
    CHILDREN+=("$!")
    wait_health LLM "http://127.0.0.1:$ASP_LLM_PORT/health" "$!" || { tail -60 "$OUT/vllm.log"; return 1; }
    "$ASP_PYTHON" -m vllm.entrypoints.openai.api_server \
        --model "$ASP_EMBED_MODEL" --served-model-name Qwen/Qwen3-Embedding-0.6B \
        --host 127.0.0.1 --port "$ASP_EMBED_PORT" --dtype bfloat16 --enforce-eager \
        --gpu-memory-utilization "$ASP_EMBED_GPU_UTIL" --runner pooling --convert embed \
        > "$OUT/vllm-embed.log" 2>&1 &
    CHILDREN+=("$!")
    wait_health embed "http://127.0.0.1:$ASP_EMBED_PORT/health" "$!" || { tail -60 "$OUT/vllm-embed.log"; return 1; }
}
