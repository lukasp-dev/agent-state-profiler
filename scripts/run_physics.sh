#!/bin/bash
# MemoryArena physics split (paper Pass E) on this machine's GPU.
# Same setup as the paper's reproduce.sh E: phys_local_qwen32b_base.json with
# memory_system_name set per backend, Qwen3-32B-FP8 + Qwen3-Embedding-0.6B on vLLM.
# Only the judge differs: it runs on the same local Qwen3-32B, not gpt-4o-mini.
#   bash scripts/run_physics.sh
#   BACKENDS="bm25 mem0" PAPER=2310.20045 bash scripts/run_physics.sh
#   bash scripts/submit_slurm.sh physics
# Options that leave Pass E to get answers right (see memoryarena_math.py):
#   THINKING=1     Qwen3 reasoning on; output cap raised to ASP_LLM_MAX_TOKENS (16384)
#   STEP_JUDGE=1   judge each subtask during the run, verdict written into memory
set -euo pipefail
ASP_ROOT="${ASP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
. "$ASP_ROOT/scripts/lib.sh"
load_site
BACKENDS="${BACKENDS:-bm25 hipporag mem0 letta}"
export PAPER="${PAPER:-2310.20045}"
export JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen3-32B}"
export THINKING="${THINKING:-0}" STEP_JUDGE="${STEP_JUDGE:-0}"
if [[ "$THINKING" == 1 ]]; then
    export ASP_LLM_MAX_TOKENS="${ASP_LLM_MAX_TOKENS:-16384}" ASP_JUDGE_NO_THINK=1
    # Qwen3 recommends sampling (not greedy) in thinking mode.
    export AGENT_TEMPERATURE="${AGENT_TEMPERATURE:-0.6}"
fi
if [[ "$STEP_JUDGE" == 1 ]]; then
    export ASP_STEP_JUDGE=1 ASP_JUDGE_MODEL="$JUDGE_MODEL"
fi
variant=""; [[ "$THINKING" == 1 ]] && variant+="-think"; [[ "$STEP_JUDGE" == 1 ]] && variant+="-stepjudge"
new_run_dir "physics-${RUN_LABEL:-passE}$variant"
mkdir -p "$OUT/configs" "$OUT/results"
MA="$ASP_MEMORYARENA"
cd "$MA"

# One config per backend, built the way reproduce.sh E builds them, with our ports.
"$ASP_PYTHON" - "$MA" "$OUT" $BACKENDS <<'PY'
import json, os, sys
ma, out, *backends = sys.argv[1:]
env = os.environ
llm, emb = f"http://127.0.0.1:{env['ASP_LLM_PORT']}/v1", f"http://127.0.0.1:{env['ASP_EMBED_PORT']}/v1"
base = json.load(open(f"{ma}/configs/formal_reasoning_configs/phys_local_qwen32b_base.json"))
IK = {"bm25": None, "hipporag": {"chunk_size_tokens": 4096}, "mem0": {"chunk_size_tokens": 4096},
      "letta": {"letta_mode": "chat", "chunk_size_tokens": 4096}}
LLM_USING = {"mem0", "letta", "hipporag", "graphrag", "amem", "simplemem", "mirix"}
for b in backends:
    c = json.loads(json.dumps(base))
    c["agent"]["base_url"] = llm
    c["env"]["env_config"]["base_url"] = llm
    c["env"]["base_url"] = f"http://127.0.0.1:{env['ASP_ENV_PORT']}"
    c["memory"]["memory_system_name"] = b
    c["memory"]["base_url"] = f"http://127.0.0.1:{env['ASP_MEM_PORT']}"
    base_ik = c["memory"].get("init_kwargs") or {}
    ik = IK.get(b, {})
    if ik is None:
        c["memory"].pop("init_kwargs", None)
    else:
        ik = dict(ik)
        if "embedding_cfg" in base_ik:
            ik["embedding_cfg"] = dict(base_ik["embedding_cfg"], embedding_base_url=emb)
        if b in LLM_USING:
            ik.update(llm_model=c["agent"]["model_name"], llm_base_url=llm, llm_api_key=c["agent"]["api_key"])
        c["memory"]["init_kwargs"] = ik
    c["output"]["json_output_dir"] = f"{out}/results"
    if env.get("AGENT_TEMPERATURE"):
        c["agent"]["temperature"] = float(env["AGENT_TEMPERATURE"])
    if env.get("STEP_JUDGE") == "1":
        c["memory"]["judge_result_in_memory"] = True
    json.dump(c, open(f"{out}/configs/passE_{b}.json", "w"), indent=2)
json.dump({"workload": "MemoryArena formal_reasoning_phys (paper Pass E)", "paper": env["PAPER"],
           "backends": backends, "judge_model": env.get("JUDGE_MODEL", "Qwen/Qwen3-32B"),
           "thinking": env.get("THINKING") == "1", "step_judge": env.get("STEP_JUDGE") == "1",
           "agent_temperature": env.get("AGENT_TEMPERATURE"), "llm_max_tokens": env.get("ASP_LLM_MAX_TOKENS"),
           "slurm_job_id": env.get("SLURM_JOB_ID"), "llm": "Qwen3-32B-FP8 (no-think)",
           "embedding": "Qwen3-Embedding-0.6B", "vllm_tp": env["ASP_VLLM_TP"]},
          open(f"{out}/run_manifest.json", "w"), indent=2)
PY

trap cleanup_children EXIT TERM INT
start_models
# Memory and env servers as reproduce.sh E starts them.
mkdir -p "$OUT/memory-state"   # backends keep their stores in TMPDIR; keep them with the run
MEMARENA_MEM_PORT=$ASP_MEM_PORT TMPDIR="$OUT/memory-state" "$ASP_PYTHON" -u memory/server.py > "$OUT/memory-server.log" 2>&1 &
CHILDREN+=("$!")
"$ASP_PYTHON" -u -c "import uvicorn; uvicorn.run('env.env_server:app', host='127.0.0.1', port=$ASP_ENV_PORT)" \
    > "$OUT/env-server.log" 2>&1 &
CHILDREN+=("$!")
wait_health memory "http://127.0.0.1:$ASP_MEM_PORT/openapi.json" "${CHILDREN[-2]}" 60
wait_health env "http://127.0.0.1:$ASP_ENV_PORT/openapi.json" "${CHILDREN[-1]}" 60

for B in $BACKENDS; do
    echo "=== $B on $PAPER ($(date +%T))"
    "$ASP_PYTHON" -u -m agent_state_profiler.memoryarena_math run -c "$OUT/configs/passE_$B.json" --paper_names "$PAPER" \
        > "$OUT/run_math_$B.log" 2>&1 || echo "  $B failed (see run_math_$B.log)"
    echo "=== judging $B with $JUDGE_MODEL ($(date +%T))"
    "$ASP_PYTHON" -u -m agent_state_profiler.memoryarena_math judge "$OUT/configs/passE_$B.json" \
        --paper_name "$PAPER" --judge_model "$JUDGE_MODEL" > "$OUT/judge_$B.log" 2>&1 \
        || echo "  judge $B reported errors (see judge_$B.log)"
done
"$ASP_PYTHON" - "$OUT/results" <<'PY' | tee "$OUT/summary.txt"
import json, sys, pathlib
files = sorted(pathlib.Path(sys.argv[1]).rglob("result.jsonl"))
if not files:
    print("no result.jsonl written")
for f in files:
    rows = [json.loads(l) for l in open(f) if l.strip()]
    ok = sum(1 for r in rows if r.get("is_correct"))
    print(f"{f.relative_to(sys.argv[1])}: {ok}/{len(rows)} subtasks correct")
PY
echo "run dir: $OUT"
