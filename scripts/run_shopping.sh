#!/bin/bash
# One MemoryArena bundled-shopping task with Mem0 (paper port), fully traced:
# trace-*.jsonl, Action–State graph (graph.json / graph.mmd / actions.csv) and report.md.
#   bash scripts/run_shopping.sh                    # inputs from prepare_shopping
#   ASP_SHOPPING_INPUTS=/path/to/task bash scripts/run_shopping.sh
#   bash scripts/submit_slurm.sh shopping
# First time: download the data and select the task with
#   ASP_SHOPPING_INPUTS=... ASP_SHOPPING_DATA=... python -m agent_state_profiler.workloads.shopping.prepare
set -euo pipefail
ASP_ROOT="${ASP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
. "$ASP_ROOT/scripts/lib.sh"
load_site
enter_netns "$@"          # re-runs this script in a private network namespace (lib.sh; ASP_NETNS=0 to skip)
: "${ASP_SHOPPING_DATA:?set ASP_SHOPPING_DATA (product DB + search index) in configs/site.env}"
: "${ASP_SHOPPING_INPUTS:=$ASP_SHOPPING_DATA/inputs/electronics_item_0}"
export ASP_SHOPPING_DATA ASP_SHOPPING_INPUTS
# MemoryArena resolves these four from its own checkout (data/shopping), not from
# MEMORYARENA_WEBSHOP_DATA_ROOT, so point each one at the prepared data explicitly.
export MEMORYARENA_WEBSHOP_DATA_ROOT="$ASP_SHOPPING_DATA" \
    MEMORYARENA_WEBSHOP_ITEMS_FILE="$ASP_SHOPPING_DATA/items_shuffle.json" \
    MEMORYARENA_WEBSHOP_SEARCH_ROOT="$ASP_SHOPPING_DATA/search_engine" \
    MEMORYARENA_WEBSHOP_PRODUCT_CATALOG_DIR="$ASP_SHOPPING_DATA/product_catalog" \
    MEMORYARENA_WEBSHOP_DOMAIN_DATA_PATH="$ASP_SHOPPING_DATA/domain_data.json"
# The runner looks product names up by ASIN for the per-step result summary; without this
# it parses the whole 5.5 GB items_shuffle.json once per run (about 40 s and 11 GiB held
# until the end). workloads.shopping.slim_catalog writes the asin+name subset it needs.
if [[ -f "$ASP_SHOPPING_DATA/items_names.json" ]]; then
    export COMBO_WEBSHOP_PRODUCT_DATA="$ASP_SHOPPING_DATA/items_names.json"
else
    echo "note: $ASP_SHOPPING_DATA/items_names.json missing; the runner will parse the full catalog" \
         "(python -m agent_state_profiler.workloads.shopping.slim_catalog $ASP_SHOPPING_DATA)" >&2
fi
# MemoryArena's run_shopping.py also hard-codes items_shuffle.json and search_engine/ under
# its own data/shopping (overriding the variables above), so link the data there.
# data/ is git-ignored in MemoryArena; setup.sh's checkout check is unaffected.
link="$ASP_MEMORYARENA/data/shopping"
if [[ -L "$link" ]]; then
    [[ "$(readlink -f "$link")" == "$(readlink -f "$ASP_SHOPPING_DATA")" ]] \
        || { echo "$link -> $(readlink "$link"), not ASP_SHOPPING_DATA=$ASP_SHOPPING_DATA"; exit 1; }
elif [[ -e "$link" ]]; then
    [[ -f "$link/items_shuffle.json" ]] || { echo "$link exists but has no items_shuffle.json"; exit 1; }
else
    mkdir -p "$(dirname "$link")" && ln -s "$ASP_SHOPPING_DATA" "$link"
fi
for f in task.json selected_row.json; do
    [[ -f "$ASP_SHOPPING_INPUTS/$f" ]] || { echo "$ASP_SHOPPING_INPUTS/$f missing; run agent_state_profiler.workloads.shopping.prepare"; exit 1; }
done
export ASP_AGENT_MAX_TOKENS="${ASP_AGENT_MAX_TOKENS:-4096}"   # agent reply limit (thinking runs: 16384)
[[ "${THINKING:-0}" == agent ]] && export ASP_AGENT_THINK_BUDGET="${ASP_AGENT_THINK_BUDGET:-8192}"   # thinking cap, then forced answer (llm_options.ThinkBudget)
new_run_dir "shopping-${RUN_LABEL:-mem0}"
cp "$ASP_SHOPPING_INPUTS"/{task.json,selected_row.json} "$OUT"/
cp "$ASP_SHOPPING_INPUTS"/{official_tasks.jsonl,data_manifest.json} "$OUT"/ 2>/dev/null || true
export ASP_SESSION_ID="shopping-$(basename "$ASP_SHOPPING_INPUTS" | tr _ -)"

"$ASP_PYTHON" - "$ASP_ROOT/configs/shopping/config.template.json" "$OUT/config.json" <<'PY'
import json, os, string, sys
text = string.Template(open(sys.argv[1]).read()).substitute(os.environ)
config = json.loads(text)
json.dump(config, open(sys.argv[2], "w"), indent=2)
json.dump({"workload": "MemoryArena bundled_shopping, one task", "task_inputs": os.environ["ASP_SHOPPING_INPUTS"],
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "run_label": os.environ.get("RUN_LABEL"),
           "llm": f"{os.path.basename(os.environ['ASP_LLM_MODEL'])} (served as {os.environ['ASP_LLM_NAME']}, THINKING={os.environ.get('THINKING', '0')}, "
                  f"reasoning_effort={os.environ.get('ASP_AGENT_REASONING_EFFORT', '-')}, "
                  f"max-model-len {os.environ['ASP_MAX_MODEL_LEN']}, agent max_tokens {os.environ['ASP_AGENT_MAX_TOKENS']})",
           "embedding": "Qwen3-Embedding-0.6B (1024-d, vLLM pooling)",
           "mem0_setup": "MemoryArena + paper port (patches/memoryarena/port.patch)",
           "mem0_init_kwargs": config["memory"]["init_kwargs"],
           "memory_query": os.environ.get("ASP_MEMORY_QUERY") or "full instruction (MemoryArena default)",
           "memory_llm_options": {"max_tokens_floor": os.environ.get("ASP_MEMORY_MAX_TOKENS"),
                                  "reasoning_effort": os.environ.get("ASP_MEMORY_REASONING_EFFORT")}, "vllm_tp": os.environ["ASP_VLLM_TP"]},
          open(os.path.join(os.path.dirname(sys.argv[2]), "run_manifest.json"), "w"), indent=2)
PY

trap cleanup_children EXIT TERM INT
start_models
# The WebShop search index is memory-mapped: copy it to node-local disk like the models
# (a cold Lustre page-in stalled the first search for 20+ minutes). webshop_lite.py reads it.
if [[ -n "${ASP_LOCAL_ROOT:-}" && "${ASP_STAGE_SEARCH_INDEX:-1}" == 1 ]]; then
    t0=$(date +%s)
    mkdir -p "$ASP_LOCAL_ROOT/shopping"
    if cp -r "$ASP_SHOPPING_DATA/search_engine" "$ASP_LOCAL_ROOT/shopping/"; then
        export ASP_WEBSHOP_SEARCH_ROOT="$ASP_LOCAL_ROOT/shopping/search_engine"
        phase "search index: staged $(du -sh "$ASP_WEBSHOP_SEARCH_ROOT" | cut -f1) to $ASP_WEBSHOP_SEARCH_ROOT in $(( $(date +%s) - t0 )) s"
    else
        phase "search index: copy failed, using $ASP_SHOPPING_DATA/search_engine"
    fi
fi
cd "$ASP_MEMORYARENA"
phase "starting memory + env servers"
# Mem0 keeps its Qdrant/SQLite state in TMPDIR; it ends up in $OUT/mem0 so it can be traced
# (on node-local disk while running when available, see setup_local_disk in lib.sh).
TMPDIR="$(state_dir mem0)" "$ASP_PYTHON" -m agent_state_profiler.workloads.memoryarena.services memory --port "$ASP_MEM_PORT" > "$OUT/memory-server.log" 2>&1 &
CHILDREN+=("$!")
"$ASP_PYTHON" -m agent_state_profiler.workloads.memoryarena.services env --port "$ASP_SHOP_ENV_PORT" > "$OUT/env-server.log" 2>&1 &
CHILDREN+=("$!")
wait_health memory "http://127.0.0.1:$ASP_MEM_PORT/openapi.json" "${CHILDREN[-2]}" 60
wait_health env "http://127.0.0.1:$ASP_SHOP_ENV_PORT/openapi.json" "${CHILDREN[-1]}" 60
phase "runner start"
"$ASP_PYTHON" -m agent_state_profiler.workloads.shopping.run --config "$OUT/config.json" > "$OUT/runner.log" 2>&1
phase "runner exited"
echo "run dir: ${ASP_OUT_FINAL:-$OUT}"
