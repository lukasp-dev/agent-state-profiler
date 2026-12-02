# Agent State Profiler

Profiles long-horizon LLM agents on your own hardware. It runs agent-memory
benchmarks (MemoryArena, AMA-Bench) with real memory backends (Mem0, MemGPT/Letta,
HippoRAG2, BM25, long context, …) against locally served models. Then it records which logical state each action
creates, reads and updates, and which process runs that action.

It also records where the time and the machine's resources go: LLM compute (vLLM queue /
prefill / decode per call), memory retrieval, update and summarization per backend,
IPC between processes, queueing and idle time, memory footprint, page faults, reclaim
and storage I/O, and optionally GPU kernels and host-device copies with Nsight Systems.

Output per run: a time-ordered trace (`trace-*.jsonl`), resource samples
(`resources.jsonl`), an Action–State graph (`graph.json`, `graph.mmd`, `actions.csv`),
state snapshots, and a report. MemoryArena's own per-phase timings (`metric.json`) and
results are also kept.

## Setup

```bash
git clone --recurse-submodules <this repo> && cd agent-state-profiler
bash scripts/setup.sh                 # fetch MemoryArena (+ paper port) and AMA-Bench @ pinned commits
cp configs/site.example.env configs/site.env   # then edit for your machine
```

`setup.sh` checks the patch checksum and the pinned commit, and refuses a
checkout that differs from upstream + port. Nothing is modified by hand.

You also need:

- A Python environment with vLLM and MemoryArena's dependencies, set as `ASP_PYTHON`.
- Model weights `Qwen/Qwen3-32B-FP8` and `Qwen/Qwen3-Embedding-0.6B`, set in
  `ASP_LLM_MODEL` / `ASP_EMBED_MODEL`.
- For shopping: Java 17 (`JAVA_HOME`) and the product DB from
  `python -m agent_state_profiler.shopping.prepare`, which needs
  `ASP_SHOPPING_INPUTS` and `ASP_SHOPPING_DATA`.

## Workloads

| Workload | Command | What it runs |
| --- | --- | --- |
| Physics (paper Pass E) | `bash scripts/run_physics.sh` | `formal_reasoning_phys`, paper `2310.20045`, backends `bm25 hipporag mem0 letta` |
| Shopping | `bash scripts/run_shopping.sh` | One bundled-shopping task with Mem0, fully traced |
| AMA-Bench | `METHOD=mem0 bash scripts/run_ama_bench.sh` | Open-ended QA over long agent trajectories, one memory method |

Run them directly on a GPU node, or submit them to Slurm with
`bash scripts/submit_slurm.sh physics|shopping|ama-bench`. Cluster flags come from
`ASP_SLURM_ARGS`. Results go to `$ASP_RUNS_DIR/<timestamp>_<workload>[_<jobid>]/`.

Physics follows the paper's `reproduce.sh E` except for the judge. It uses
the same local Qwen3-32B instead of gpt-4o-mini, so accuracy is not directly
comparable to the paper.

### AMA-Bench methods

| `METHOD` | Implementation |
| --- | --- |
| `longcontext`, `bm25`, `embedding`, `ama_agent` | AMA-Bench's own |
| `mem0`, `memgpt` (Letta), `hipporag2`, `server-bm25`, `server-longcontext` | The shared memory server, the same code the MemoryArena runs use |
| `memorag` | Not ported to local models yet: upstream defaults to gpt-4.1-mini |

The model setup follows AMA-Bench's own: Qwen3-32B with its default template
(thinking on), 32000-token context, 8192 output tokens, temperature 0, and
Qwen3-32B as judge. Two things differ. The weights are FP8, and the embedding
model is Qwen3-Embedding-0.6B instead of 4B. AMA-Bench's paper results for
Mem0, MemGPT, HippoRAG2 and MemoRAG came from the authors' own implementations,
which are not public, so our numbers for those methods can differ from theirs.

## Profiling

Analysis runs offline on a finished run directory (no GPU needed):

| Command | Answers |
| --- | --- |
| `python -m agent_state_profiler.breakdown <run>` | Is the instrumentation complete? Time per category, resources per process group. |
| `python -m agent_state_profiler.critical_path <run>` | Where does the agent's wall time go, across processes? What does it wait on, how idle is each server, where is queueing? |
| `python -m agent_state_profiler.event_cost <run> [--op letta.summarize]` | For each event (a summarization, a memory update, ...): why it happened, how long it took, what it used meanwhile, what it changed. |
| `python -m agent_state_profiler.gpu_transfers <run>` | With `ASP_NSYS=1`: GPU busy time and H2D / D2H copies per LLM call. |

Example output (`event_cost`, one Letta context summarization; illustrative values):

```text
--- letta.summarize 9.00s at +6s  [agent blocked]
  why    runner:memory.http > memory:memory.retrieval.letta > letta.agent.step > letta.agent.inner_step > letta.agent.llm > letta.summarize
         reason=LLM reply tokens exceeded the context window, reply_total_tokens=9100, context_window=8192, episode_step=3, turn=2
  time   llm.memory.summarize.decode 4.50s, llm.memory.summarize.prefill 3.00s, letta.summarize 1.00s, ...
  llm    calls 1, prompt_tokens 7000, completion_tokens 600, vllm_queue_s 0.2, vllm_prefill_s 3, vllm_decode_s 4.5
  effect {"before": {"messages": 40, "tokens": 9100}, "after": {"messages": 6, "tokens": 1900}, ...}
```

What each file and field means, the operation names per backend, the attribution rules
and the limits (no kernel event tracing without privileges; 1 s resource samples) are in
[docs/profiling.md](docs/profiling.md).

## Layout

```text
third_party/MemoryArena/       upstream MemoryArena (submodule, pinned)
third_party/AMA-Bench/         upstream AMA-Bench (submodule, pinned, unmodified)
patches/memoryarena/port.patch paper port, applied by scripts/setup.sh
src/agent_state_profiler/      trace hooks, hooked service launchers, shopping runner + graph export
  trace.py                     action spans, cross-process links, per-call vLLM counters
  memory_hooks.py              memory-server hooks for every backend (Mem0, Letta, HippoRAG internals)
  resources.py                 resource sampler (resources.jsonl)
  breakdown.py, critical_path.py, event_cost.py, gpu_transfers.py   offline analysis
  ama_bench/                   extra AMA-Bench methods on the shared memory server, traced runner
scripts/                       setup, run_physics.sh, run_shopping.sh, run_ama_bench.sh, submit_slurm.sh
configs/                       site.example.env, shopping config template
docs/                          profiling.md (outputs and analysis), design notes
```

The tracing hooks wrap MemoryArena's classes at run time. `services.py`
starts the memory and env servers with them installed (all three workloads). `webshop_lite.py` is
named as the WebShop launch module in the run config. MemoryArena itself
carries no changes beyond `port.patch`.

## License

Apache-2.0. See `NOTICE` for the bundled port patch and third-party code.
MemoryArena is not redistributed.
