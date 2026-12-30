#!/bin/bash
# BEAM (long-term memory QA over 100K-10M token conversations) with one memory method.
# Run directory: runs/<date-time>_beam-<SIZE>-<METHOD>[-<RUN_LABEL>][_<job id>].
#   METHOD=longcontext SIZE=100K CHATS=1 bash scripts/run/beam.sh
#   METHOD=mem0 SIZE=100K CHATS=1,2,3 bash scripts/slurm/submit.sh beam --model qwen3.8-27b-fp8
# Methods (METHOD, default longcontext):
#   BEAM's own:        longcontext rag (pair chunks + bge-small dense retriever) light (LIGHT)
#   shared memory server (same code as the MemoryArena and AMA-Bench runs):
#                      mem0 memgpt(=Letta) hipporag2 memorag server-bm25 server-longcontext
# Chats: SIZE (default 100K) and CHATS (default 1; a comma list). BEAM's data ships in
# third_party/BEAM/chats/<SIZE>/<id> (100K: 20 chats, 500K: 35, 1M: 35, 10M: 10).
# Answers, judge and LIGHT's helper calls all use the run's model (BEAM's code names gpt-4.1-mini
# and API Llama/Qwen endpoints; see workloads/beam/run.py). Thinking stays off (the server
# default): BEAM asks for the answer only.
# Differences from the paper to state: judge = run's model (paper: gpt-4.1-mini); memory backends
# use Qwen3-Embedding-0.6B; longcontext keeps what fits ASP_BEAM_CONTEXT_TOKENS (default:
# max-model-len - answer budget - 1024), pruned from the head as BEAM does.
# Concurrent agents: CONCURRENT=1 runs one agent per chat in CHATS at the same time instead of
# the chats in turn, as several users' agents on one serving node: each agent has its own runner
# process, its own memory server (own port and store) and its own session id
# (beam-<SIZE>-<METHOD>-chat<id>); they share the LLM, embedding and labeler servers, the GPUs
# and the host. Per agent: beam-chat<id>.log, memory-server-chat<id>.log, beam_summary-chat<id>.json;
# beam_summary.json merges them (workloads/beam/summary.py).
#   CONCURRENT=1 METHOD=mem0 SIZE=100K CHATS=11,12,20,18 bash scripts/slurm/submit.sh matrix ...
# ASP_DRY_RUN=1 stops after the run directory and configs are written (no GPU needed).
set -euo pipefail
ASP_ROOT="${ASP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
. "$ASP_ROOT/scripts/lib.sh"
load_site

# --- options and inputs
METHOD="${METHOD:-longcontext}"
SIZE="${SIZE:-100K}"
CHATS="${CHATS:-1}"
CONCURRENT="${CONCURRENT:-0}"
BEAM="${ASP_BEAM:-$ASP_ROOT/third_party/BEAM}"
export ASP_BEAM="$BEAM"
[[ -f "$BEAM/src/prompts.py" ]] || { echo "BEAM not found at $BEAM; run scripts/setup/setup.sh"; exit 1; }
case "$METHOD" in
    longcontext|rag|light) NEEDS_MEMORY_SERVER=0 ;;
    mem0|memgpt|hipporag2|memorag|server-bm25|server-longcontext) NEEDS_MEMORY_SERVER=1 ;;
    *) echo "unknown METHOD=$METHOD"; exit 2 ;;
esac
for c in ${CHATS//,/ }; do
    [[ -f "$BEAM/chats/$SIZE/$c/chat.json" ]] || { echo "no BEAM chat $SIZE/$c"; exit 2; }
done
# BEAM's evaluation needs json_repair (not in the venv), nltk punkt and sentence-transformers
# models (all-MiniLM-L6-v2, bge-base/large; rag also bge-small): fetched once by
# scripts/setup/setup.sh into ASP_CACHE_DIR, read offline here.
: "${ASP_BEAM_PYDEPS:=${ASP_CACHE_DIR:-$ASP_ROOT/.cache}/beam-pydeps}"
export NLTK_DATA="${NLTK_DATA:-${ASP_CACHE_DIR:-$ASP_ROOT/.cache}/nltk_data}"
[[ -d "$ASP_BEAM_PYDEPS/json_repair" ]] || { echo "json_repair missing in $ASP_BEAM_PYDEPS; run scripts/setup/setup.sh"; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
enter_netns "$@"          # re-runs this script in a private network namespace (lib/netns.sh; ASP_NETNS=0 to skip)

# --- run directory, configs/memory_init_kwargs.json (memory-server methods), run_manifest.json
new_run_dir "beam-${SIZE}-${METHOD}${RUN_LABEL:+-$RUN_LABEL}"
mkdir -p "$OUT/configs" "$OUT/results"
export ASP_SESSION_ID="beam-$SIZE-$METHOD"

export SIZE CHATS METHOD CONCURRENT
"$ASP_PYTHON" - "$OUT" "$METHOD" <<'PY'
import json, os, sys
out, method = sys.argv[1:]
env = os.environ
llm_url = f"http://127.0.0.1:{env['ASP_LLM_PORT']}/v1"
emb_url = f"http://127.0.0.1:{env['ASP_EMBED_PORT']}/v1"
embedding_cfg = {"embedding_model": "Qwen/Qwen3-Embedding-0.6B", "embedding_base_url": emb_url,
                 "embedding_api_key_env": "OPENAI_API_KEY", "embedding_dim": 1024}
llm_kw = {"llm_model": env["ASP_LLM_NAME"], "llm_base_url": llm_url, "llm_api_key": "local-placeholder"}
INIT = {"mem0": {"chunk_size_tokens": 4096, "embedding_cfg": embedding_cfg, **llm_kw},
        # letta_context_window: Letta summarizes when its context fills; without it Letta assumes
        # 128000 and overflowed AMA-Bench's 32000-token server (400 errors, job 17854490)
        "memgpt": {"letta_mode": "chat", "chunk_size_tokens": 4096, "embedding_cfg": embedding_cfg, **llm_kw,
                   "letta_context_window": int(env.get("LETTA_CONTEXT_WINDOW") or env["ASP_MAX_MODEL_LEN"])},
        "hipporag2": {"chunk_size_tokens": 4096, "embedding_cfg": embedding_cfg, **llm_kw},
        "memorag": {"memory_model": env["ASP_LLM_NAME"], "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
                    "api_endpoint": llm_url, "api_key": "local-placeholder"},
        "server-bm25": {}, "server-longcontext": {"max_tokens": int(env["ASP_MAX_MODEL_LEN"]) - int(env.get("ASP_BEAM_ANSWER_TOKENS", "4096")) - 4096}}
if method in INIT:
    json.dump(INIT[method], open(f"{out}/configs/memory_init_kwargs.json", "w"), indent=2)
json.dump({"workload": "BEAM", "size": env["SIZE"] if "SIZE" in env else None, "chats": env.get("CHATS"),
           "method": method,
           "llm": f"{os.path.basename(env['ASP_LLM_MODEL'])} (served as {env['ASP_LLM_NAME']}, thinking off, "
                  f"max-model-len {env['ASP_MAX_MODEL_LEN']})",
           "answer_max_tokens": int(env.get("ASP_BEAM_ANSWER_TOKENS", "4096")),
           "judge": env["ASP_LLM_NAME"], "embedding": "Qwen3-Embedding-0.6B",
           "concurrent_agents": len(env["CHATS"].split(",")) if env.get("CONCURRENT") == "1" else 1,
           "slurm_job_id": env.get("SLURM_JOB_ID"), "vllm_tp": env["ASP_VLLM_TP"]},
          open(f"{out}/run_manifest.json", "w"), indent=2)
PY

# --- model servers, and the memory server for the memory-server methods
trap cleanup_children EXIT TERM INT
start_models
# agents: one that answers every chat in turn, or (CONCURRENT=1) one per chat
read -ra chat_list <<< "${CHATS//,/ }"
if [[ "$CONCURRENT" == 1 ]]; then agents=("${chat_list[@]}"); else agents=("$CHATS"); fi
declare -A mem_port=()
start_memory_server() {  # start_memory_server SUFFIX PORT: one memory server, its store under memory-state<SUFFIX>
    local suffix="$1" port="$2" mem_state preimport
    mem_state="$(state_dir "memory-state$suffix")"
    # Backends that fork at import (hipporag: a multiprocessing.Manager) are imported before the
    # port is bound, as MemoryArena's own server.py __main__ does: imported inside
    # /memory/initialize, the forked child kept the client's keep-alive socket open, and the
    # next request on it hung (17856755: 300 s and a retry; 17854495: forever).
    case "$METHOD" in memgpt) preimport=letta ;; hipporag2) preimport=hipporag ;; *) preimport="$METHOD" ;; esac
    (cd "$ASP_MEMORYARENA" && ASP_MEMORY_PREIMPORT="$preimport" TMPDIR="$mem_state" PYTHONPATH="$ASP_ROOT/src:$ASP_MEMORYARENA" \
        "$ASP_PYTHON" -m agent_state_profiler.workloads.memoryarena.services memory --port "$port") > "$OUT/memory-server$suffix.log" 2>&1 &
    CHILDREN+=("$!")
    wait_health "memory$suffix" "http://127.0.0.1:$port/openapi.json" "${CHILDREN[-1]}" 60
}
free_port() { "$ASP_PYTHON" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
if (( NEEDS_MEMORY_SERVER )); then
    # shellcheck disable=SC2155  # the file was just written
    export ASP_MEMORY_INIT_KWARGS="$(cat "$OUT/configs/memory_init_kwargs.json")"
    if [[ "$CONCURRENT" == 1 ]]; then
        for c in "${agents[@]}"; do
            mem_port[$c]=$(free_port)
            start_memory_server "-chat$c" "${mem_port[$c]}"
        done
    else
        mem_port[$CHATS]=$ASP_MEM_PORT
        start_memory_server "" "$ASP_MEM_PORT"
    fi
fi

# --- BEAM itself; summary.txt is the end of its log
# BEAM's own rag / light import its retrieval code, written for langchain 0.3 / openai 1.x
# (the run's venv has langchain 1.x): they run in BEAM's own environment, built by
# ASP_BEAM_VENV=1 bash scripts/setup/setup.sh (BEAM's requirements.txt, CPU torch). Everything else
# (longcontext and the memory-server methods) runs in the run's venv.
BEAM_PY="$ASP_PYTHON"
if [[ "$METHOD" == rag || "$METHOD" == light ]]; then
    BEAM_PY="${ASP_BEAM_PYTHON:-${ASP_BEAM_VENV_DIR:-$(dirname "$ASP_BEAM_PYDEPS")/beam-venv}/bin/python}"
    [[ -x "$BEAM_PY" ]] || { echo "BEAM's environment not found ($BEAM_PY); build it with ASP_BEAM_VENV=1 bash scripts/setup/setup.sh"; exit 1; }
fi
# BEAM imports its own top-level `src`: keep MemoryArena (and AMA-Bench) off the path here.
run_agent() {  # run_agent CHATS LOG SUMMARY [VAR=VALUE...]
    local chats="$1" log="$2" summary="$3"; shift 3
    env "$@" PYTHONPATH="$ASP_ROOT/src:$ASP_BEAM_PYDEPS" "$BEAM_PY" -u -m agent_state_profiler.workloads.beam.run \
        --size "$SIZE" --chats "$chats" --method "$METHOD" --out "$OUT" --summary "$summary" > "$OUT/$log" 2>&1
}
if [[ "$CONCURRENT" != 1 ]]; then
    phase "BEAM $SIZE chats $CHATS, method $METHOD"
    run_agent "$CHATS" beam.log beam_summary.json || { echo "BEAM failed (see beam.log)"; tail -30 "$OUT/beam.log"; exit 1; }
    tail -40 "$OUT/beam.log" | tee "$OUT/summary.txt"
else
    phase "BEAM $SIZE method $METHOD: ${#agents[@]} concurrent agents, chats ${agents[*]}"
    declare -A agent_pid=()
    for c in "${agents[@]}"; do
        run_agent "$c" "beam-chat$c.log" "beam_summary-chat$c.json" \
            ASP_SESSION_ID="beam-$SIZE-$METHOD-chat$c" ${mem_port[$c]:+ASP_MEM_PORT="${mem_port[$c]}"} &
        agent_pid[$c]=$!
    done
    failed=() parts=()
    for c in "${agents[@]}"; do
        if wait "${agent_pid[$c]}"; then parts+=("beam_summary-chat$c.json"); else failed+=("$c"); fi
    done
    for c in "${failed[@]}"; do echo "BEAM agent chat $c failed (see beam-chat$c.log)"; tail -30 "$OUT/beam-chat$c.log"; done
    if (( ${#parts[@]} )); then
        PYTHONPATH="$ASP_ROOT/src" "$ASP_PYTHON" -m agent_state_profiler.workloads.beam.summary "$OUT" "${parts[@]}" \
            | tee "$OUT/summary.txt"
    fi
    (( ${#failed[@]} == 0 )) || exit 1
fi
echo "run dir: ${ASP_OUT_FINAL:-$OUT}"
