# shellcheck shell=bash
# Run-time state labeler server, taxonomy/runtime_labeler.py (part of scripts/lib.sh).
#   start_labeler   launch its vLLM server (start_models calls it right after the LLM server,
#                   so the two load at the same time on their own GPUs)
#   wait_labeler    after the embedding server is up: wait for it, export its URL and name
#
# The adapter labels states with an LLM while the run goes. On the agent's GPU those calls
# would compete with the agent and change what is measured, so the labeler gets its own vLLM
# on a GPU the agent does not use (the job asks for one more GPU; slurm/submit.sh does that
# unless ASP_LABELER=off). Default model: <models>/gpt-oss-120b, the offline labeler's
# (ASP_LABELER_MODEL_PATH overrides). It answered 0.7 s per segment with 2 requests in flight,
# about 2.5 segments/s; a BEAM 100K Long Context run asked for 10.6/s, so 73 % of its segments
# were never labeled and the rest arrived ~2 min late (job 17867346); hence 8 requests in flight.
# A lighter labeler is wanted, but Qwen2.5-7B-Instruct agreed with gpt-oss-120b on only 47 % of
# 1160 segments (kappa 0.36; 96 % on shopping, 22 % on BEAM, mostly calling Execution and
# Procedural segments Persona; job 17879701), so it is not the default. If the
# labeler cannot start (no second GPU, no model, server failed) the job stops here: a run
# without it has no run-time taxonomy states and no label_timing, which is what these runs are
# for. ASP_LABELER=off runs without it on purpose.
#
# Sizing: it shares its GPU with the embedding server (start_models), so its memory is sized
# for its real load, not vLLM's default: one short segment per request, at most a few at a
# time. In a 32-minute shopping run the labeler answered 422 segments with at most 2 requests
# in flight and used 0.2 % of a 730k-token KV cache; gpt-oss-120b's weights are 65.6 GiB, so
# 0.55 of an H200 leaves ~8 GiB of KV (100k+ tokens) and the embedding server's 0.15 fits beside it.
# The 7B model (15 GiB) gets 0.25 (35 GiB: ~20 GiB of KV), leaving more of the GPU to the
# embedding server. Requests in flight: ASP_LABELER_WORKERS (runtime_labeler.py, default 8).
#   ASP_LABELER=off             no labeler
#   ASP_LABELER_GPU=N           visible-GPU index for it (default: the first GPU after the LLM's)
#   ASP_LABELER_GPU_UTIL        vLLM --gpu-memory-utilization (default 0.55 for gpt-oss, else 0.25)
#   ASP_LABELER_MAX_MODEL_LEN   vLLM --max-model-len (default 16384; segments are far shorter)
#   ASP_LABELER_BASE_URL/_MODEL an existing server instead (nothing is started)
# Port: ASP_LLM_PORT + 6 (just after the job's block of ports, lib/ports.sh).
start_labeler() {
    [[ "${ASP_LABELER:-llm}" == off ]] && { phase "run-time labeler off"; return 0; }
    [[ -n "${ASP_LABELER_BASE_URL:-}" ]] && { phase "run-time labeler: $ASP_LABELER_BASE_URL"; return 0; }
    local gpu src model port util reasoning=()
    gpu=$(spare_gpu "${ASP_LABELER_GPU:-}")
    if [[ -z "$gpu" ]]; then
        echo "run-time labeler: no GPU after the LLM's (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}, TP ${ASP_VLLM_TP:-1}); stopping (ASP_LABELER=off to run without it)" >&2
        return 1
    fi
    src="${ASP_LABELER_MODEL_PATH:-$(dirname "$ASP_LLM_MODEL")/gpt-oss-120b}"
    [[ -f "$src/config.json" ]] || { echo "run-time labeler: model $src not found; stopping (ASP_LABELER=off to run without it)" >&2; return 1; }
    model=$(stage_model label "$src")
    # shellcheck disable=SC2034  # read by start_models (drop_model_cache)
    LABELER_MODEL_DIR=$model
    port=$(( ASP_LLM_PORT + 6 ))
    case "$(basename "$src")" in
        gpt-oss*) util="${ASP_LABELER_GPU_UTIL:-0.55}"; reasoning=(--reasoning-parser openai_gptoss) ;;
        *) util="${ASP_LABELER_GPU_UTIL:-0.25}" ;;
    esac
    phase "starting run-time labeler server ($(basename "$src") on GPU $gpu, port $port)"
    CUDA_VISIBLE_DEVICES="$gpu" "$ASP_PYTHON" -m vllm.entrypoints.openai.api_server \
        --model "$model" --served-model-name "asp-labeler/$(basename "$src")" \
        --host 127.0.0.1 --port "$port" --gpu-memory-utilization "$util" \
        --max-model-len "${ASP_LABELER_MAX_MODEL_LEN:-16384}" \
        --enable-prefix-caching "${reasoning[@]}" \
        > "$OUT/vllm-labeler.log" 2>&1 &
    LABELER_PID=$!
    # shellcheck disable=SC2034  # read by start_models (embedding server on the same GPU)
    LABELER_GPU=$gpu
    LABELER_URL="http://127.0.0.1:$port"
    LABELER_NAME="asp-labeler/$(basename "$src")"
    CHILDREN+=("$LABELER_PID")
}

# wait_labeler: the server start_labeler launched is up (or none was started). Exports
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
