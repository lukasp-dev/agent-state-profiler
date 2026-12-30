#!/bin/bash
# AMA-Bench (open-ended QA over long agent trajectories) with one memory method.
# Run directory: runs/<date-time>_ama-bench-<METHOD>[-<RUN_LABEL>][_<job id>].
#   METHOD=longcontext bash scripts/run/ama_bench.sh
#   METHOD=mem0 EPISODE_IDS=30,31 bash scripts/run/ama_bench.sh
#   METHOD=hipporag2 bash scripts/slurm/submit.sh ama-bench
# Methods (METHOD, default longcontext):
#   AMA-Bench's own:   longcontext bm25 embedding ama_agent (ama_agent needs `pip install ray`)
#   shared memory server (same code as the MemoryArena runs):
#                      mem0 memgpt(=Letta) hipporag2 memorag server-bm25 server-longcontext
# Episode selection (pick one): EPISODE_IDS=1,2,3 | SAMPLES=N | DOMAINS=a,b.  SUBSET=openend|mcq.
# Model setup follows AMA-Bench's: Qwen3-32B with its default template (thinking on, reasoning
# stripped from answers by AMA-Bench), 32000 context, 8192 output tokens, temperature 0, the same
# model as judge. Other models: slurm/submit.sh ama-bench --model NAME; the context stays
# AMA-Bench's 32000 (ASP_AMA_MAX_MODEL_LEN to change it) and, for gpt-oss,
# ASP_AGENT_REASONING_EFFORT applies to every call (answers and judge).
# Differences: FP8 weights, and the embedding model is Qwen3-Embedding-0.6B (AMA-Bench's
# embedding method uses the 4B one).
# The dataset is downloaded on first use (before entering the network namespace).
# ASP_DRY_RUN=1 stops after the run directory and configs are written (no GPU needed).
set -euo pipefail
ASP_ROOT="${ASP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
. "$ASP_ROOT/scripts/lib.sh"
load_site

# --- options and inputs
METHOD="${METHOD:-longcontext}"
SUBSET="${SUBSET:-openend}"
AMA="${ASP_AMA_BENCH:-$ASP_ROOT/third_party/AMA-Bench}"
: "${ASP_AMA_BENCH_DATA:=$ASP_ROOT/data/ama-bench}"
export ASP_AMA_BENCH="$AMA" ASP_AMA_BENCH_DATA
[[ -f "$AMA/src/run.py" ]] || { echo "AMA-Bench not found at $AMA; run scripts/setup/setup.sh"; exit 1; }
case "$METHOD" in
    longcontext|bm25|embedding|ama_agent) NEEDS_MEMORY_SERVER=0 ;;
    mem0|memgpt|hipporag2|memorag|server-bm25|server-longcontext) NEEDS_MEMORY_SERVER=1 ;;
    *) echo "unknown METHOD=$METHOD"; exit 2 ;;
esac
TEST_FILE="$ASP_AMA_BENCH_DATA/test/open_end_qa_set.jsonl"
[[ "$SUBSET" == mcq ]] && TEST_FILE="$ASP_AMA_BENCH_DATA/test/mcq_set.jsonl"
if [[ ! -f "$TEST_FILE" ]]; then
    echo "downloading AMA-bench/AMA-bench to $ASP_AMA_BENCH_DATA"
    "$ASP_PYTHON" -c "import sys; from huggingface_hub import snapshot_download; snapshot_download('AMA-bench/AMA-bench', repo_type='dataset', local_dir=sys.argv[1])" "$ASP_AMA_BENCH_DATA"
fi
[[ -f "$TEST_FILE" ]] || { echo "$TEST_FILE missing after download"; exit 1; }
enter_netns "$@"          # after the download: no network inside the private namespace (lib/netns.sh)

# --- run directory
new_run_dir "ama-bench-${METHOD}${RUN_LABEL:+-$RUN_LABEL}"
mkdir -p "$OUT/configs" "$OUT/results"
export ASP_SESSION_ID="ama-bench-$METHOD"
# AMA-Bench's own context and template, whatever the model preset says
export ASP_MAX_MODEL_LEN="${ASP_AMA_MAX_MODEL_LEN:-32000}"
[[ "$ASP_LLM_FAMILY" == qwen3 ]] && export THINKING=raw

# --- configs in AMA-Bench's own format, pointing at our servers: configs/llm.yaml, judge.yaml,
# method.json|yaml (AMA-Bench's own methods), memory_init_kwargs.json (memory-server methods)
"$ASP_PYTHON" - "$OUT" "$METHOD" "$AMA" <<'PY'
import json, os, sys, yaml
out, method, ama = sys.argv[1:]
env = os.environ
llm_url = f"http://127.0.0.1:{env['ASP_LLM_PORT']}/v1"
emb_url = f"http://127.0.0.1:{env['ASP_EMBED_PORT']}/v1"

def llm_config(max_response_len):
    n = int(env["ASP_MAX_MODEL_LEN"])
    return {"provider": "vllm", "model": env["ASP_LLM_NAME"], "vllm_host": "127.0.0.1",
            "vllm_port": int(env["ASP_LLM_PORT"]), "timeout": 600, "max_model_len": n,
            "vllm_launch": {"max_model_len": n, "max_response_len": max_response_len}}

yaml.safe_dump(llm_config(8192), open(f"{out}/configs/llm.yaml", "w"))      # configs/qwen3-32B.yaml
yaml.safe_dump(llm_config(4096), open(f"{out}/configs/judge.yaml", "w"))    # configs/llm_judge.yaml
if method in ("bm25", "embedding"):
    cfg = json.load(open(f"{ama}/configs/method_configs/{method}_config.json"))
    if cfg.get("embedding_engine"):
        cfg["embedding_model"] = "Qwen/Qwen3-Embedding-0.6B"
        cfg["embedding_engine"].update(model_name="Qwen/Qwen3-Embedding-0.6B", base_url=emb_url)
    json.dump(cfg, open(f"{out}/configs/method.json", "w"), indent=2)
elif method == "ama_agent":
    cfg = yaml.safe_load(open(f"{ama}/configs/ama_agent.yaml"))
    cfg["model"], cfg["base_url"] = env["ASP_LLM_NAME"], llm_url
    if cfg.get("embedding_engine"):
        cfg["embedding_engine"].update(model_name="Qwen/Qwen3-Embedding-0.6B", base_url=emb_url,
                                       port=int(env["ASP_EMBED_PORT"]), auto_launch=False)
    yaml.safe_dump(cfg, open(f"{out}/configs/method.yaml", "w"))

# Memory-server backends: same constructor kwargs as the MemoryArena physics configs.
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
        "server-bm25": {}, "server-longcontext": {"max_tokens": int(env["ASP_MAX_MODEL_LEN"]) - 8192 - 2048}}
init = INIT.get(method)
if init is not None:
    json.dump(init, open(f"{out}/configs/memory_init_kwargs.json", "w"), indent=2)
json.dump({"workload": "AMA-Bench", "subset": env.get("SUBSET", "openend"), "method": method,
           "llm": f"{os.path.basename(env['ASP_LLM_MODEL'])} (served as {env['ASP_LLM_NAME']}, THINKING={env.get('THINKING')}, "
                  f"reasoning_effort={env.get('ASP_AGENT_REASONING_EFFORT')}, max-model-len {env['ASP_MAX_MODEL_LEN']})",
           "judge": env["ASP_LLM_NAME"],
           "embedding": "Qwen3-Embedding-0.6B", "episode_ids": env.get("EPISODE_IDS"),
           "samples": env.get("SAMPLES"), "domains": env.get("DOMAINS"),
           "slurm_job_id": env.get("SLURM_JOB_ID"), "vllm_tp": env["ASP_VLLM_TP"]},
          open(f"{out}/run_manifest.json", "w"), indent=2)
PY

# --- model servers, and the memory server for the memory-server methods
trap cleanup_children EXIT TERM INT
start_models
if (( NEEDS_MEMORY_SERVER )); then
    # shellcheck disable=SC2155  # the file was just written
    export ASP_MEMORY_INIT_KWARGS="$(cat "$OUT/configs/memory_init_kwargs.json")"
    mem_state="$(state_dir memory-state)"
    # Backends that fork at import (hipporag: a multiprocessing.Manager) are imported before the
    # port is bound, as MemoryArena's own server.py __main__ does: imported inside
    # /memory/initialize, the forked child kept the client's keep-alive socket open, and the
    # next request on it hung (17856755: 300 s and a retry; 17854495: forever).
    case "$METHOD" in memgpt) preimport=letta ;; hipporag2) preimport=hipporag ;; *) preimport="$METHOD" ;; esac
    (cd "$ASP_MEMORYARENA" && ASP_MEMORY_PREIMPORT="$preimport" TMPDIR="$mem_state" PYTHONPATH="$ASP_ROOT/src:$ASP_MEMORYARENA" \
        "$ASP_PYTHON" -m agent_state_profiler.workloads.memoryarena.services memory --port "$ASP_MEM_PORT") > "$OUT/memory-server.log" 2>&1 &
    CHILDREN+=("$!")
    wait_health memory "http://127.0.0.1:$ASP_MEM_PORT/openapi.json" "${CHILDREN[-1]}" 60
fi

# --- AMA-Bench itself: answers, then the judge; summary.txt is the end of its log
args=(--llm-server vllm --llm-config "$OUT/configs/llm.yaml" --subset "$SUBSET" --method "$METHOD"
      --test-file "$TEST_FILE" --judge-config "$OUT/configs/judge.yaml" --judge-server vllm
      --output-dir "$OUT/results")
[[ -f "$OUT/configs/method.json" ]] && args+=(--method-config "$OUT/configs/method.json")
[[ -f "$OUT/configs/method.yaml" ]] && args+=(--method-config "$OUT/configs/method.yaml")
[[ -n "${EPISODE_IDS:-}" ]] && args+=(--episode-ids "$EPISODE_IDS")
[[ -n "${SAMPLES:-}" ]] && args+=(--samples "$SAMPLES")
[[ -n "${DOMAINS:-}" ]] && args+=(--domains "$DOMAINS")
# AMA-Bench imports its own top-level `src` and `utils`; keep MemoryArena off the path here.
PYTHONPATH="$ASP_ROOT/src" "$ASP_PYTHON" -u -m agent_state_profiler.workloads.ama_bench.run "${args[@]}" \
    > "$OUT/ama-bench.log" 2>&1 || { echo "AMA-Bench failed (see ama-bench.log)"; tail -30 "$OUT/ama-bench.log"; exit 1; }
tail -40 "$OUT/ama-bench.log" | tee "$OUT/summary.txt"
echo "run dir: ${ASP_OUT_FINAL:-$OUT}"
