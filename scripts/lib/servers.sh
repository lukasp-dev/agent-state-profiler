# shellcheck shell=bash
# Model servers: the LLM and the embedding model on vLLM (part of scripts/lib.sh).
#   start_models                 everything a run needs before its workload starts (see below)
#   wait_health NAME URL PID [N] wait until URL answers (N tries of 5 s), checking PID owns the port
#
# start_models, in order: (ASP_DRY_RUN=1 stops here) local disk, GPU check, model staging,
# samplers, LLM server, run-time labeler, embedding server, page-cache drop, adapter daemon,
# nsys window. The caller sets `trap cleanup_children EXIT TERM INT` first.
#
# Models: by default Qwen3-32B-FP8 + Qwen3-Embedding-0.6B, flags as in the paper setup.
# THINKING (Qwen3; gpt-oss always reasons and ignores it):
#   0 (default)  the paper's no-think template
#   1            Qwen3's own template (reasoning on), reasoning split out of the answer
#   agent        Qwen3's own template, reasoning off by default and on only for the agent's
#                requests (the runners add enable_thinking=true); Mem0's calls stay non-thinking
#   raw          Qwen3's own template, reasoning left in the answer text, as AMA-Bench serves it
#                (AMA-Bench strips <think>...</think> itself)
# ASP_LLM_EAGER=1 adds --enforce-eager to the LLM (no CUDA graphs / torch.compile). The default
#   (0) decoded ~1.65x faster for a 27B FP8 model (18 -> 30 tok/s); the embedding server stays
#   eager (small model, its start-up matters more).
# ASP_EMBED_GPU_UTIL (0.05): the embedding model is 1.1 GiB and, as a pooling model, keeps no KV
#   cache; the old 0.15 held 21 GiB of an H200 and used 1. vLLM checks the budget against its
#   measured peak at start-up, so too small a value fails there, not during the run.
# GPU placement: the LLM takes the first ASP_VLLM_TP visible GPUs. The embedding server goes to
#   the next visible GPU when the job has one (the run-time labeler's GPU; the labeler is sized
#   to leave room, see lib/labeler.sh), so the agent's GPU serves only the agent and Mem0's
#   embedding calls never compete with its decode; with no spare GPU it shares the LLM's.
#   ASP_EMBED_GPU=N forces a visible-GPU index (as in CUDA_VISIBLE_DEVICES, 0-based).
#   Runs before 2026-12-22 had the embedding server on the LLM's GPU.
# Start order: by default one after the other, each sizing its KV cache from the GPU memory
#   still free. With both ASP_LLM_KV_BYTES and ASP_EMBED_KV_BYTES set the KV caches are fixed
#   and the servers start at the same time. vLLM still checks at start that free memory >=
#   utilization x total, so when the two share a GPU ASP_LLM_GPU_UTIL + ASP_EMBED_GPU_UTIL must
#   fit together; to reuse what a sequential run chose, take the "KV cache" GiB figures from its
#   vllm.log / vllm-embed.log.
# Nsight Systems: ASP_NSYS=1, see lib/nsys.sh.

# Model servers can take a long time to start when the shared filesystem is slow (vLLM imports
# and weights load from it): ASP_SERVER_WAIT_S, default 3600 s, unless N tries are given.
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

start_models() {
    # ASP_DRY_RUN=1: stop here, after the run dir and configs are written (no GPU needed).
    if [[ "${ASP_DRY_RUN:-0}" == 1 ]]; then echo "dry run: stopping before model servers; run dir $OUT"; exit 0; fi
    setup_local_disk
    gpu_check || exit 3
    local llm_model embed_model
    llm_model=$(stage_model llm "$ASP_LLM_MODEL")
    embed_model=$(stage_model embed "$ASP_EMBED_MODEL")

    # --- LLM flags: chat template / reasoning parser (THINKING), tool parser
    local template=(--chat-template "$ASP_MEMORYARENA/local_runs/qwen3_32b_no_think.jinja")
    [[ "${THINKING:-0}" == 1 ]] && template=(--reasoning-parser qwen3)
    [[ "${THINKING:-0}" == raw ]] && template=()
    # THINKING=agent: reasoning off by default (memory backends' calls), on only for the
    # agent's requests (the shopping runner adds enable_thinking=true; ASP_AGENT_THINKING)
    [[ "${THINKING:-0}" == agent ]] && template=(--reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking": false}')
    local tools=(--enable-auto-tool-choice --tool-call-parser hermes)
    if [[ "$ASP_LLM_FAMILY" == gpt-oss ]]; then
        # gpt-oss always reasons (harmony format); the amount is set per request with
        # reasoning_effort (the shopping runner: ASP_AGENT_REASONING_EFFORT). THINKING is ignored.
        template=(--reasoning-parser openai_gptoss)
        tools=(--enable-auto-tool-choice --tool-call-parser openai)
    fi

    # --- LLM flags: context length. ASP_MAX_MODEL_LEN above the model's native window
    # (ASP_LLM_NATIVE_LEN; 32768 for Qwen3-32B, 131072 for gpt-oss) gets YaRN rope scaling,
    # factor = max-model-len / native (Qwen's recipe).
    local default_native=32768; [[ "$ASP_LLM_FAMILY" == gpt-oss ]] && default_native=131072
    local yarn=() native="${ASP_LLM_NATIVE_LEN:-$default_native}"
    if (( ASP_MAX_MODEL_LEN > native )); then
        # vLLM >= 0.12 reads rope_parameters (the legacy rope_scaling key is folded in before
        # overrides apply, so overriding it alone is ignored); keep the model's rope_theta
        local theta; theta=$("$ASP_PYTHON" -c "import json,sys;print(json.load(open(sys.argv[1]+'/config.json')).get('rope_theta',1000000))" "$llm_model")
        yarn=(--hf-overrides "{\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":$(awk "BEGIN{print $ASP_MAX_MODEL_LEN/$native}"),\"original_max_position_embeddings\":$native,\"rope_theta\":$theta}}")
    fi

    # --- LLM flags: eager mode, prefix caching, fixed KV caches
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

    # --- LLM server
    phase "starting LLM server ($ASP_LLM_NAME, eager=${ASP_LLM_EAGER:-0}, thinking=${THINKING:-0}, prefix-cache=${ASP_PREFIX_CACHE:-1}, max-model-len=$ASP_MAX_MODEL_LEN${yarn:+ yarn}${llm_kv:+, kv=$ASP_LLM_KV_BYTES bytes})"
    # shellcheck disable=SC2086  # ASP_LLM_EXTRA_ARGS is a list of flags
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

    # --- embedding server
    local embed_gpu embed_env=()
    embed_gpu=$(spare_gpu "${ASP_EMBED_GPU:-}")
    [[ -n "$embed_gpu" ]] && embed_env=(CUDA_VISIBLE_DEVICES="$embed_gpu")
    # vLLM sizes the embedding server's cache from the GPU memory free while it starts; a labeler
    # still loading on the same GPU takes that memory meanwhile ("No available memory for the
    # cache blocks", job 17854477, when slow staging made both start in the same second).
    if [[ -n "${LABELER_PID:-}" && "$embed_gpu" == "${LABELER_GPU:-}" ]]; then
        phase "embedding server shares GPU $embed_gpu with the labeler: waiting for the labeler first"
        wait_labeler || return 1
    fi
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

    # --- all servers up
    wait_labeler || return 1
    drop_model_cache "$llm_model" "$embed_model" "${LABELER_MODEL_DIR:-}"
    start_adapter
    nsys_window start
}
