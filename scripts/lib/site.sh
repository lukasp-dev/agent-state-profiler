# shellcheck shell=bash
# Site settings and the run environment (part of scripts/lib.sh).
#   load_site   read configs/site.env (or ASP_SITE), fill in defaults, pick ports, export what
#               child processes need. Every run script calls it first.

load_site() {
    # --- site.env: values already in the environment (e.g. given on the submit command line) win
    local site="${ASP_SITE:-$ASP_ROOT/configs/site.env}"
    if [[ -f "$site" ]]; then
        local kept=() v
        for v in $(grep -oE '^[A-Za-z_][A-Za-z0-9_]*=' "$site" | tr -d =); do
            [[ -n "${!v+x}" ]] && kept+=("$v=${!v}")
        done
        set -a
        # shellcheck source=/dev/null
        . "$site"
        set +a
        # shellcheck disable=SC2163  # $v is "NAME=value": export it as given
        for v in "${kept[@]}"; do export "$v"; done
    elif [[ -n "${ASP_SITE:-}" ]]; then
        echo "ASP_SITE=$ASP_SITE not found"; exit 1
    fi

    # --- defaults
    : "${ASP_PYTHON:=python}"
    : "${ASP_RUNS_DIR:=$ASP_ROOT/runs}"
    : "${ASP_MEMORYARENA:=$ASP_ROOT/third_party/MemoryArena}"
    : "${ASP_LLM_MODEL:?set ASP_LLM_MODEL (path to Qwen3-32B-FP8) in configs/site.env}"
    : "${ASP_EMBED_MODEL:?set ASP_EMBED_MODEL (path to Qwen3-Embedding-0.6B) in configs/site.env}"
    # ASP_LLM_EXTRA_ARGS: extra vLLM flags for the LLM server (word-split), e.g. --language-model-only
    : "${ASP_VLLM_TP:=1}" "${ASP_LLM_GPU_UTIL:=0.75}" "${ASP_EMBED_GPU_UTIL:=0.05}" "${ASP_MAX_MODEL_LEN:=32768}"
    # Model family (chat template, reasoning/tool parsers, native context) and the name the LLM
    # is served under (what every config's model_name must say). Inferred from the model path.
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

    # --- export for child processes (config generators, runners read these)
    export ASP_PYTHON ASP_MEMORYARENA ASP_RUNS_DIR ASP_LLM_MODEL ASP_EMBED_MODEL \
        ASP_VLLM_TP ASP_LLM_GPU_UTIL ASP_EMBED_GPU_UTIL ASP_MAX_MODEL_LEN ASP_LLM_FAMILY ASP_LLM_NAME \
        ASP_LLM_PORT ASP_EMBED_PORT ASP_MEM_PORT ASP_ENV_PORT ASP_SHOP_ENV_PORT ASP_WEBSHOP_PORT
    [[ -f "$ASP_MEMORYARENA/memory/memory_systems/bm25.py" ]] \
        || { echo "MemoryArena not prepared at $ASP_MEMORYARENA; run scripts/setup/setup.sh"; exit 1; }
    # Local endpoints only; the OpenAI SDK just needs a non-empty key.
    export OPENAI_API_KEY="${OPENAI_API_KEY:-local-placeholder}"
    export OPENAI_BASE_URL="http://127.0.0.1:$ASP_LLM_PORT/v1"
    export OPENAI_MAX_RETRIES=1 MEM0_TELEMETRY=false HF_HUB_DISABLE_XET=1
    export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" PYTHONDONTWRITEBYTECODE=1
    export PYTHONPATH="$ASP_ROOT/src:$ASP_MEMORYARENA${PYTHONPATH:+:$PYTHONPATH}"

    # --- JAVA_HOME (WebShop's search engine, pyserini, loads libjvm.so from it)
    # An OS update can replace the JDK directory: java-17-openjdk-17.0.21.0.9-... became
    # 17.0.21.1.2-... on 2026-12-21 and every WebShop /create failed. So a JAVA_HOME without
    # bin/java is replaced by the JDK of the java on PATH, or else the newest /usr/lib/jvm/java-17-*.
    if [[ -n "${JAVA_HOME:-}" && ! -x "$JAVA_HOME/bin/java" ]]; then
        local jh=""
        command -v java > /dev/null && jh=$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")
        # shellcheck disable=SC2012  # JDK directory names are plain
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
