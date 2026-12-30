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
bash scripts/setup/setup.sh                 # fetch MemoryArena (+ paper port) and AMA-Bench @ pinned commits
cp configs/site.example.env configs/site.env   # then edit for your machine
```

`setup.sh` checks the patch checksum and the pinned commit, and refuses a
checkout that differs from upstream + port. Nothing is modified by hand.

You also need:

- A Python environment with vLLM and MemoryArena's dependencies, set as `ASP_PYTHON`.
- Model weights `Qwen/Qwen3-32B-FP8` and `Qwen/Qwen3-Embedding-0.6B`, set in
  `ASP_LLM_MODEL` / `ASP_EMBED_MODEL`.
- For shopping: Java 17 (`JAVA_HOME`) and the product DB from
  `python -m agent_state_profiler.workloads.shopping.prepare`, which needs
  `ASP_SHOPPING_INPUTS` and `ASP_SHOPPING_DATA`.
  Then `python -m agent_state_profiler.workloads.shopping.slim_catalog $ASP_SHOPPING_DATA`
  once: it writes `items_names.json`, the ASIN-to-name subset the runner reads instead of
  parsing the full 5.5 GB catalog every run (saves about 40 s and 11 GiB per run).

## Workloads

| Workload | Command | What it runs |
| --- | --- | --- |
| Physics (paper Pass E) | `bash scripts/run/physics.sh` | `formal_reasoning_phys`, paper `2310.20045`, backends `bm25 hipporag mem0 letta` (also `long_context memorag`) |
| Shopping | `ASP_MEMORY_SYSTEM=mem0 bash scripts/run/shopping.sh` | One bundled-shopping task, fully traced; memory system `mem0` (default) `letta` `hipporag` `memorag` `long_context` `bm25` |
| AMA-Bench | `METHOD=mem0 bash scripts/run/ama_bench.sh` | Open-ended QA over long agent trajectories, one memory method |
| BEAM | `METHOD=longcontext SIZE=100K CHATS=1 bash scripts/run/beam.sh` | Probing questions over long chats (100K/500K/1M/10M), BEAM's LLM-judge scoring; methods `longcontext` `rag` `light` (BEAM's own) and `mem0` `memgpt` `hipporag2` `memorag` `server-bm25` `server-longcontext` (memory server) |

Run them directly on a GPU node, or submit them to Slurm with
`bash scripts/slurm/submit.sh physics|shopping|ama-bench|beam`. Cluster flags come from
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
| `python -m agent_state_profiler.analysis.breakdown <run>` | Is the instrumentation complete? Time per category, resources per process group. |
| `python -m agent_state_profiler.analysis.critical_path <run>` | Where does the agent's wall time go, across processes? What does it wait on, how idle is each server, where is queueing? |
| `python -m agent_state_profiler.analysis.event_cost <run> [--op letta.summarize]` | For each event (a summarization, a memory update, ...): why it happened, how long it took, what it used meanwhile, what it changed. |
| `python -m agent_state_profiler.views.resource_view <run>` | Monitoring-style HTML (`resource_view.html`): every resource series over time with filters, event timeline, actions table. Each chart names the capacity its values are a share of (GPU memory total, cores allocated, cgroup limit, KV-cache size). |
| `python -m agent_state_profiler.analysis.hardware <run>` | What the machine had: GPU model, memory, power cap and max clocks; the job's and the node's cores; RAM and the cgroup limit; each vLLM server's context length and KV-cache size. |
| `python -m agent_state_profiler.analysis.gpu_transfers <run>` | With `ASP_NSYS=1`: GPU busy time and H2D / D2H copies per LLM call. |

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
third_party/BEAM/              upstream BEAM (submodule, pinned, unmodified; data in chats/)
patches/memoryarena/port.patch paper port, applied by scripts/setup/setup.sh
scripts/
  run/                         entry points: shopping, physics, ama_bench, beam, label, matrix
  lib.sh, lib/                 shared shell library of the run scripts (lib.sh sources lib/*.sh)
  slurm/                       submit.sh, update_site.sh (run website), one_chip.py
  site/                        manage_runs.sh: hide / show / trash / restore runs of the run website
  setup/                       setup.sh (benchmarks at pinned commits), download_model.sh
  dev/                         test_netns.sh
configs/
  site.example.env             cluster paths (copy to site.env)
  shopping/                    shopping run config template
  taxonomy/
    kind_taxonomy_states.json  per object kind: a fixed taxonomy state, by_content or composite
    label_prompt.md            LLM prompt that labels a segment with its taxonomy state
docs/                          profiling.md (outputs and analysis), scope.md, architecture.md

src/agent_state_profiler/
  paths.py, opnames.py         repo root / run directory; operation names renamed over time
  tracing/                     runs inside the traced processes and writes trace-*.jsonl
    trace.py                   observe(): action spans around wrapped methods
    events.py, action_context.py, streams.py, cross_process.py, llm_metrics.py
                               event writing, current action, streamed LLM replies, caller ids
                               over HTTP, per-call vLLM counters
    state_access.py, states/   which state each action creates / reads / updates / deletes
                               (states/: core, memory backends, runner, environment)
    memory_hooks.py            memory-server hooks for every backend (Mem0, Letta, HippoRAG, MemoRAG)
    action_counters.py         per-action CPU / hardware counters
  monitor/                     live, outside the agent, while the run goes
    progress.py, ticks.py, tick_hardware.py   human-readable progress.log
    resources.py               1 s resource samples (resources.jsonl): processes, GPU, node
    system_readers.py, background_readers.py, machine.py, processes.py, prometheus.py
                               /proc + cgroup, PSS / PCIe / vLLM readers, GPUs, process groups
    hwcounters.py              per-thread hardware counters (perf_event_open)
    gpu_check.py               GPU health check before a run
  taxonomy/                    taxonomy state of each state (Semantic / Episodic / Procedural / Execution / Persona)
    segments.py                split a state's text into labeling units
    offline_labeler.py         label a finished run, review sample, agreement with people
    runtime_labeler.py         label states while the run goes (used by the adapter daemon)
  adapter/                     real-time hints to the OS
    daemon.py                  live adapter process (socket -> Adapter -> backend)
    core.py, model.py          Action-State graph kept online, taxonomy state per state
    hints.py, backend.py       hint words and where they go (log / shared memory)
    live.py                    what traced processes send to the daemon
    replay.py                  same adapter over a finished run's trace (evaluation)
  analysis/                    offline, after a run (each module: python -m ... <run dir>)
    state_graph.py             Action-State graph and per-kind / per-taxonomy-state statistics
      state_taxonomy.py, state_hints.py   its taxonomy-state and hint-field parts
    turn_table.py              per agent turn: where the time went
    mem0_ops.py                per Mem0 operation: its steps, LLM parts, machine state
      mem0_steps.py, mem0_series.py
    hardware.py                the capacities behind the percentages: GPU model and memory, cores, RAM, KV cache
    breakdown.py, critical_path.py, span_tree.py, event_cost.py, gpu_transfers.py,
    memory_split.py, llm_calls.py   time and resource attribution
    run_files.py               shared readers of trace-*.jsonl and resources.jsonl
  views/                       what people look at
    graph_view.py              interactive HTML view of the state graph
    resource_view.py           monitoring-style HTML of resources.jsonl + trace
      resource_series.py, resource_panels.py, resource_trace.py, *.html (page templates)
    site.py                    encrypted data of the run website (web/, React + Vite)
    manage_runs.py             hide, show, trash, restore runs (the site's Manage page writes the commands)
  workloads/                   how each benchmark is run with tracing on
    llm_options.py             agent LLM request options (thinking budget, caps)
    memoryarena/               traced memory/env servers, WebShop launcher, formal-reasoning runner
    shopping/                  shopping runner, graph export, report
    ama_bench/                 extra AMA-Bench methods on the shared memory server, traced runner
    beam/                      BEAM runner: its own methods and the memory-server ones, traced
web/                           run website (React + Vite), deployed to Vercel by slurm/update_site.sh:
                               run list with filters, New runs (sbatch lines), Manage (hide / trash lines)
```

Terms: a **state** is one piece of data in a run (a memory record, a prompt, an observation);
its **kind** is where and what it is (`mem0.memory`, `env.observation`); its **taxonomy state**
is which of the five taxonomy categories its content belongs to.

The tracing hooks wrap MemoryArena's Python classes at run time. `workloads/memoryarena/services.py`
starts the memory and env servers with them installed (all three workloads).
`workloads/memoryarena/webshop_lite.py` is named as the WebShop launch module in the run config.
MemoryArena itself carries no changes beyond `port.patch`.

## License

Apache-2.0. See `NOTICE` for the bundled port patch and third-party code.
MemoryArena is not redistributed.
