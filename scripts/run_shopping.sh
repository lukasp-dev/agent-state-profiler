#!/bin/bash
# One MemoryArena bundled-shopping task with Mem0 (paper port), fully traced:
# trace-*.jsonl, Action–State graph (graph.json / graph.mmd / actions.csv) and report.md.
#   bash scripts/run_shopping.sh                    # inputs from prepare_shopping
#   ASP_SHOPPING_INPUTS=/path/to/task bash scripts/run_shopping.sh
#   bash scripts/submit_slurm.sh shopping
# First time: download the data and select the task with
#   ASP_SHOPPING_INPUTS=... ASP_SHOPPING_DATA=... python -m agent_state_profiler.shopping.prepare
set -euo pipefail
ASP_ROOT="${ASP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
. "$ASP_ROOT/scripts/lib.sh"
load_site
: "${ASP_SHOPPING_DATA:?set ASP_SHOPPING_DATA (product DB + search index) in configs/site.env}"
: "${ASP_SHOPPING_INPUTS:=$ASP_SHOPPING_DATA/inputs/electronics_item_0}"
export ASP_SHOPPING_DATA ASP_SHOPPING_INPUTS
for f in task.json selected_row.json; do
    [[ -f "$ASP_SHOPPING_INPUTS/$f" ]] || { echo "$ASP_SHOPPING_INPUTS/$f missing; run agent_state_profiler.shopping.prepare"; exit 1; }
done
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
           "llm": "Qwen3-32B-FP8 (served as Qwen/Qwen3-32B, no-think template, max-model-len "
                  + os.environ["ASP_MAX_MODEL_LEN"] + ")",
           "embedding": "Qwen3-Embedding-0.6B (1024-d, vLLM pooling)",
           "mem0_setup": "MemoryArena + paper port (patches/memoryarena/port.patch)",
           "mem0_init_kwargs": config["memory"]["init_kwargs"], "vllm_tp": os.environ["ASP_VLLM_TP"]},
          open(os.path.join(os.path.dirname(sys.argv[2]), "run_manifest.json"), "w"), indent=2)
PY

trap cleanup_children EXIT TERM INT
start_models
cd "$ASP_MEMORYARENA"
# Mem0 keeps its Qdrant/SQLite state in TMPDIR; keep it with the run so it can be traced.
mkdir -p "$OUT/mem0"
TMPDIR="$OUT/mem0" "$ASP_PYTHON" -m agent_state_profiler.services memory --port "$ASP_MEM_PORT" > "$OUT/memory-server.log" 2>&1 &
CHILDREN+=("$!")
"$ASP_PYTHON" -m agent_state_profiler.services env --port "$ASP_SHOP_ENV_PORT" > "$OUT/env-server.log" 2>&1 &
CHILDREN+=("$!")
wait_health memory "http://127.0.0.1:$ASP_MEM_PORT/openapi.json" "${CHILDREN[-2]}" 60
wait_health env "http://127.0.0.1:$ASP_SHOP_ENV_PORT/openapi.json" "${CHILDREN[-1]}" 60
"$ASP_PYTHON" -m agent_state_profiler.shopping.run --config "$OUT/config.json" > "$OUT/runner.log" 2>&1
echo "run dir: $OUT"
