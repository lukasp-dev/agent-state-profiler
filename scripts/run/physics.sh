#!/bin/bash
# Physics: the MemoryArena physics split (paper Pass E), one paper, each memory backend in turn.
# Same setup as the paper's reproduce.sh E: phys_local_qwen32b_base.json with memory_system_name
# set per backend, Qwen3-32B-FP8 + Qwen3-Embedding-0.6B on vLLM. Only the judge differs: it runs
# on the same local LLM, not gpt-4o-mini. Other models: slurm/submit.sh physics --model NAME
# (model_name in the configs and the judge follow ASP_LLM_NAME).
# Run directory: runs/<date-time>_physics-<RUN_LABEL or passE><variant>[_<job id>].
#   bash scripts/run/physics.sh
#   BACKENDS="bm25 mem0" PAPER=2310.20045 bash scripts/run/physics.sh
#   bash scripts/slurm/submit.sh physics
# Backends (BACKENDS, default "bm25 hipporag mem0 letta"): bm25 long_context mem0 letta (MemGPT)
# hipporag memorag.
# Options that leave Pass E to get answers right (see math_runner.py); they name the variant:
#   THINKING=1     Qwen3 reasoning on for every call; output cap raised to ASP_LLM_MAX_TOKENS (16384)
#   THINKING=agent Qwen3 reasoning on for the agent only (memory backends and judge off)
#   ASP_AGENT_REASONING_EFFORT=low|medium|high   gpt-oss: the agent's reasoning effort
#   STEP_JUDGE=1   judge each subtask during the run, verdict written into memory
# ASP_DRY_RUN=1 stops after the run directory and configs are written (no GPU needed).
set -euo pipefail
ASP_ROOT="${ASP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
. "$ASP_ROOT/scripts/lib.sh"
load_site
enter_netns "$@"          # re-runs this script in a private network namespace (lib/netns.sh; ASP_NETNS=0 to skip)

# --- options
BACKENDS="${BACKENDS:-bm25 hipporag mem0 letta}"
export PAPER="${PAPER:-2310.20045}"
export JUDGE_MODEL="${JUDGE_MODEL:-$ASP_LLM_NAME}"
export THINKING="${THINKING:-0}" STEP_JUDGE="${STEP_JUDGE:-0}"
if [[ "$THINKING" == 1 ]]; then
    export ASP_LLM_MAX_TOKENS="${ASP_LLM_MAX_TOKENS:-16384}" ASP_JUDGE_NO_THINK=1
    # Qwen3 recommends sampling (not greedy) in thinking mode.
    export AGENT_TEMPERATURE="${AGENT_TEMPERATURE:-0.6}"
fi
# Agent-only reasoning (THINKING=agent for Qwen3, ASP_AGENT_REASONING_EFFORT for gpt-oss;
# math_runner.py adds them to the agent's requests): raise the agent's output cap too.
if [[ "$THINKING" == agent || -n "${ASP_AGENT_REASONING_EFFORT:-}" ]]; then
    export ASP_LLM_MAX_TOKENS="${ASP_LLM_MAX_TOKENS:-${ASP_AGENT_MAX_TOKENS:-40960}}"
fi
[[ "$THINKING" == agent ]] && export ASP_AGENT_THINK_BUDGET="${ASP_AGENT_THINK_BUDGET:-32768}"   # thinking cap, then forced answer (llm_options.ThinkBudget); see run/shopping.sh
if [[ "$STEP_JUDGE" == 1 ]]; then
    export ASP_STEP_JUDGE=1 ASP_JUDGE_MODEL="$JUDGE_MODEL"
fi

# --- run directory: one config per backend in configs/passE_<backend>.json, run_manifest.json
variant=""; [[ "$THINKING" == 1 ]] && variant+="-think"; [[ "$THINKING" == agent ]] && variant+="-agentthink"
[[ -n "${ASP_AGENT_REASONING_EFFORT:-}" ]] && variant+="-effort${ASP_AGENT_REASONING_EFFORT}"; [[ "$STEP_JUDGE" == 1 ]] && variant+="-stepjudge"
new_run_dir "physics-${RUN_LABEL:-passE}$variant"
mkdir -p "$OUT/configs" "$OUT/results"
MA="$ASP_MEMORYARENA"
cd "$MA"
# Built the way reproduce.sh E builds them, with our ports.
# shellcheck disable=SC2086  # BACKENDS is a list
"$ASP_PYTHON" - "$MA" "$OUT" $BACKENDS <<'PY'
import json, os, sys
ma, out, *backends = sys.argv[1:]
env = os.environ
llm, emb = f"http://127.0.0.1:{env['ASP_LLM_PORT']}/v1", f"http://127.0.0.1:{env['ASP_EMBED_PORT']}/v1"
base = json.load(open(f"{ma}/configs/formal_reasoning_configs/phys_local_qwen32b_base.json"))
IK = {"bm25": None, "long_context": {"max_tokens": int(env["ASP_MAX_MODEL_LEN"]) - int(env.get("ASP_LLM_MAX_TOKENS") or 8192) - 16384}, "hipporag": {"chunk_size_tokens": 4096}, "mem0": {"chunk_size_tokens": 4096},
      "letta": {"letta_mode": "chat", "chunk_size_tokens": 4096},
      # MemoRAG: the run's model as its memory model; embeddings go to the embedding server
      # (memory_hooks._memorag points its retriever there; MemoRAG has one client for both)
      "memorag": {"memory_model": env["ASP_LLM_NAME"], "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
                  "api_endpoint": llm, "api_key": "local-placeholder"}}
LLM_USING = {"mem0", "letta", "hipporag", "graphrag", "amem", "simplemem", "mirix"}
for b in backends:
    c = json.loads(json.dumps(base))
    c["agent"]["base_url"] = llm
    c["agent"]["model_name"] = c["env"]["env_config"]["model_name"] = env["ASP_LLM_NAME"]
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
        if b == "letta":
            # Letta compresses when its context fills; tell it the server's real limit
            # (upstream default 128000 > vLLM --max-model-len, so it only summarized after 400s)
            ik["letta_context_window"] = int(env.get("LETTA_CONTEXT_WINDOW") or env.get("ASP_MAX_MODEL_LEN") or 32768)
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
           "backends": backends, "judge_model": env.get("JUDGE_MODEL"),
           "thinking": env.get("THINKING"), "agent_reasoning_effort": env.get("ASP_AGENT_REASONING_EFFORT"),
           "memory_llm_options": {"max_tokens_floor": env.get("ASP_MEMORY_MAX_TOKENS"),
                                  "reasoning_effort": env.get("ASP_MEMORY_REASONING_EFFORT")}, "step_judge": env.get("STEP_JUDGE") == "1",
           "agent_temperature": env.get("AGENT_TEMPERATURE"), "llm_max_tokens": env.get("ASP_LLM_MAX_TOKENS"),
           "slurm_job_id": env.get("SLURM_JOB_ID"), "llm": f"{os.path.basename(env['ASP_LLM_MODEL'])} (served as {env['ASP_LLM_NAME']}, max-model-len {env['ASP_MAX_MODEL_LEN']})",
           "embedding": "Qwen3-Embedding-0.6B", "vllm_tp": env["ASP_VLLM_TP"]},
          open(f"{out}/run_manifest.json", "w"), indent=2)
PY

# --- model servers, then memory + env servers
trap cleanup_children EXIT TERM INT
start_models
# Memory and env servers as reproduce.sh E starts them (memory/server.py, env.env_server:app),
# with trace hooks: agent_state_profiler.workloads.memoryarena.services (memory_hooks.py for the
# backends). Backends keep their stores in TMPDIR; they end up in $OUT/memory-state (state_dir).
ASP_MEMORY_PREIMPORT="$BACKENDS" TMPDIR="$(state_dir memory-state)" "$ASP_PYTHON" -u -m agent_state_profiler.workloads.memoryarena.services memory --port "$ASP_MEM_PORT" \
    > "$OUT/memory-server.log" 2>&1 &
CHILDREN+=("$!")
"$ASP_PYTHON" -u -m agent_state_profiler.workloads.memoryarena.services env --port "$ASP_ENV_PORT" > "$OUT/env-server.log" 2>&1 &
CHILDREN+=("$!")
wait_health memory "http://127.0.0.1:$ASP_MEM_PORT/openapi.json" "${CHILDREN[-2]}" 60
wait_health env "http://127.0.0.1:$ASP_ENV_PORT/openapi.json" "${CHILDREN[-1]}" 60

# --- each backend: run the paper, then judge it; a failed backend does not stop the rest
for B in $BACKENDS; do
    echo "=== $B on $PAPER ($(date +%T))"
    ASP_SESSION_ID="physics-$B" "$ASP_PYTHON" -u -m agent_state_profiler.workloads.memoryarena.math_runner run -c "$OUT/configs/passE_$B.json" --paper_names "$PAPER" \
        > "$OUT/run_math_$B.log" 2>&1 || echo "  $B failed (see run_math_$B.log)"
    echo "=== judging $B with $JUDGE_MODEL ($(date +%T))"
    "$ASP_PYTHON" -u -m agent_state_profiler.workloads.memoryarena.math_runner judge "$OUT/configs/passE_$B.json" \
        --paper_name "$PAPER" --judge_model "$JUDGE_MODEL" > "$OUT/judge_$B.log" 2>&1 \
        || echo "  judge $B reported errors (see judge_$B.log)"
done

# --- summary.txt: subtasks correct per result file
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
echo "run dir: ${ASP_OUT_FINAL:-$OUT}"
