# Profiling: what is recorded and how to read it

Every run records what the agent does (actions, across processes) and what the machine
does meanwhile (resource counters, optionally GPU activity). Analysis is offline: the
`python -m agent_state_profiler.<tool> <run dir>` tools read only the files below and
need no GPU, so a run can be re-analysed as often as needed.

## What is covered

| Question | Recorded by | Granularity |
| --- | --- | --- |
| LLM compute: time, tokens, vLLM queue / prefill / decode, prefix-cache hits, preemptions | LLM-call spans + vLLM `/metrics` read before and after each call | per call (split only when no other request was in flight) |
| Memory retrieval and update, per backend | `memory.retrieval.*`, `memory.update.*` spans; Mem0, Letta and HippoRAG internals | per call |
| Compression / summarization / consolidation | Mem0 extraction LLM calls, `letta.summarize` (with context before / after), HippoRAG OpenIE and graph steps | per call |
| Network and IPC | client HTTP span + server request span (linked by a header), bytes each way, loopback traffic | per request |
| Queueing | vLLM queue time, transport time, server time outside handlers, concurrency | per call / per session |
| Idle, waiting, synchronization | the agent's state (own compute, waiting on LLM / memory / env), idle stretches of every server, thread overlap, context switches | per instant / per process |
| Memory footprint | RSS / PSS / swap per process, job cgroup, GPU memory per process, KV-cache use, backend `footprint_bytes` | 1 s samples |
| Storage I/O | bytes to storage and syscall bytes per process | 1 s samples |
| Page faults, reclaim | minor / major faults per process; node and cgroup pgscan / pgsteal / refaults; PSI where exposed | 1 s samples |
| Host <-> device transfers, GPU busy | Nsight Systems on the vLLM server (`ASP_NSYS=1`); NVML PCIe throughput | per memcpy (nsys) / 1 s (NVML) |

Not covered: per-event kernel tracing (page-fault or reclaim events, block I/O per
request, lock contention). It needs perf / eBPF / tracefs, which unprivileged cluster
jobs usually cannot use; faults and reclaim are therefore counters, attributed to
actions by time overlap.

## Files in a run directory

| File | Written by | Content |
| --- | --- | --- |
| `trace-<pid>.jsonl` | every traced process (runner, memory server, env server, WebShop) | action spans, HTTP request spans, session / episode markers |
| `resources.jsonl` | `resources.py` sampler, started with the model servers | raw cumulative counters every `ASP_RES_PERIOD_S` (1 s) |
| `progress.log` | `progress.py` | human-readable live view (`tail -f`) |
| `nsys-llm.nsys-rep` | nsys, only with `ASP_NSYS=1` | CUDA kernels, memcpy, memset, NVTX of the LLM server |
| `breakdown.json`, `critical_path.json`, `event_cost.json`, `gpu_transfers.json` | the analysis tools | see below |

### Clocks

Every trace event has `time_ns` (wall clock) and `mono_ns` (`CLOCK_MONOTONIC`).
Resource samples carry both as well. Intervals and alignment between sources use
`mono_ns`. nsys timestamps are converted to wall clock with the report's session start
time and matched on `time_ns` (same host; checked to a few microseconds).

## Trace events

`action_start` / `action_end` / `action_error` — one traced call:

| Field | Meaning |
| --- | --- |
| `action_id` | `A<pid>_<n>`, unique in the run |
| `operation` | operation name, see below |
| `parent_action_id` | enclosing action in the same thread / task |
| `remote_parent_action_id` | on a server's root actions: the client action that sent the request (`X-ASP-Action` header) |
| `args`, `kwargs`, `result` | arguments and result; for large library objects (Letta, HippoRAG internals, embeddings) only their shape (type, length; strings up to 80 characters kept) |
| `context` | runner only: episode step, turn, retained objects |
| `vllm` | LLM calls: change of vLLM's counters over the call (queue / prefill / decode / e2e seconds, tokens, prefix-cache hits, preemptions), `in_flight_at_start` |
| `state` | state before and after the event, where a hook records it (see below) |

`http_request` — one request handled by the memory or env server: path, server-side
duration, request / response bytes, status, and the calling action.

`session_start` / `session_end`, `episode_start` / `episode_end` — runner markers. A
physics run has one session per backend (`ASP_SESSION_ID=physics-<backend>`).

### Operation names

| Process | Operations |
| --- | --- |
| runner | `agent.generate_action`, `agent.retain_turn`, `LLM.chat.completions.create`, `memory.http`, `environment.http` |
| memory server, any backend | `memory.init.<backend>`, `memory.update.<backend>` (add_chunk), `memory.retrieval.<backend>` (wrap_user_prompt), `memory.footprint.<backend>`, `embedding.openai`, `LLM.chat.completions.create` |
| Mem0 | `mem0.add` (state: ADD / UPDATE / DELETE counts), `mem0.search`, `mem0._add_to_vector_store`, `qdrant.<op>`, `mem0.embed` (Mem0's embedding function; `embedding.local` before 2026-12-21), `embedding.http` (its request to the embedding server; was `embedding.openai`) |
| Letta / MemGPT | `letta.agent.step` (one turn), `letta.agent.inner_step` (one LLM round), `letta.agent.llm` (state: reply tokens, context window), `letta.tool`, `letta.summarize` (state: in-context messages and tokens before / after), `letta.passage.insert`, `letta.passage.list` |
| HippoRAG | `hipporag.index` (state: graph nodes / edges and embedding counts before / after), `hipporag.openie`, `hipporag.embed_store.insert`, `hipporag.graph.{augment,synonymy,save}`, `hipporag.retrieve` and `hipporag.retrieve.{prepare,query_embed,fact_scores,rerank,graph_search,ppr,dense}` |
| env server, WebShop | `webshop.reset`, `webshop.step`, `webshop.runtime.<op>` |

Memory-server hooks are installed when the server first constructs a backend
(`memory_hooks.py`), so only backends in use are imported. Backends listed in
`ASP_MEMORY_PREIMPORT` are imported before the server binds its port (HippoRAG starts a
`multiprocessing.Manager` at import, which must not inherit the listen socket);
`run/physics.sh` sets it to `$BACKENDS`.

## Resource samples (`resources.jsonl`)

One `res_meta` record, then `res_sample` records with cumulative counters. `res_meta.capacity`
(runs from 2026-12-22) holds the machine's static limits: each GPU's name, memory total, power
cap, max clocks and NUMA node; the node's and the job's CPU counts; RAM, swap and the cgroup's
memory and CPU limits. `analysis/hardware.py` reads them (and, for older runs, `gpu-info.txt`,
`placement.txt`, the first sample and the vLLM logs) so every view can say what a percentage
or a GB figure is a share of. Diff two samples per pid (a process's counters vanish when it
exits):

- `procs.<pid>`: `group` (llm, embed, runner, memory, env, webshop, java, job), `rss`, `pss`,
  `pss_anon`, `pss_file`, `swap`, `hwm`, `minflt`, `majflt`, `utime`, `stime` (ticks),
  `vcsw`, `nvcsw`, `threads`, `io` (`rchar`, `wchar`, `syscr`, `syscw`, `read_bytes`,
  `write_bytes`).
- `vmstat`: faults, `pgscan_*` / `pgsteal_*` (kswapd and direct), refaults, swap in / out,
  allocation stalls, compaction, THP.
- `cgroup`: the job's memory cgroup: `current`, `max`, `peak`, `memory.stat` subset,
  `memory.events`, PSI totals if present.
- One chip (`ASP_ONE_CHIP=1` on slurm/submit.sh): 4 GPUs + 32 cores with `--gres-flags=enforce-binding`,
  half an H200 node. `require_one_chip` (scripts/lib/placement.sh, with scripts/slurm/one_chip.py) checks at start-up that the
  GPUs and all 32 cores of one chip are the job's; otherwise it requeues the job (eligible again
  after `ASP_ONE_CHIP_RETRY_MIN`, up to `ASP_ONE_CHIP_MAX_RETRIES`). placement.txt records
  `one chip: yes chip N`. The chip's L3, memory controllers and PCIe are then the job's alone;
  power, cooling, NVMe and Lustre stay shared, so the shared-node marks below still apply.
- Who was working (resource view tiles, timeline lanes; analysis/memory_split.py for the run
  list): the episodes' wall time split into the agent's own LLM calls, the memory system (the
  runner's memory.* calls, with what the memory service did meanwhile: its LLM calls, embedding
  calls, store writes, its Python) and the environment. The backend name comes from the memory
  service's root operations memory.update.<backend> / memory.retrieval.<backend>, so mem0, letta,
  hipporag and the store/vector baselines get the same numbers; the site's Summary tab lists every
  run of the workload side by side. GPU and vLLM charts carry LLM-caller bands (blue agent,
  orange memory system; overlay toggle). In the 2026-12-22 shopping run mem0's LLM calls took
  53% of the episode time, the agent's own 46%.
- Shared-node marks: when the job had fewer cores than the node (so other jobs could run beside
  it), the resource view tags each chart that they can reach: *node-wide: others included* for
  counters that sum the whole node (`/proc/net/dev`, `/proc/meminfo`, `/proc/vmstat`), *shared
  hardware* for our own counters whose hardware is shared (L3 and memory controllers per chip,
  PCIe, the chassis' power and cooling, the storage paths): IPC, LLC and dTLB misses, GPU clocks,
  power, temperature, utilization and token rates, storage I/O, major faults, reclaim, sampler
  cost; and the actions table notes that durations can be lengthened. Unmarked charts are decided
  by the job alone: CPU time on its cpuset cores, involuntary switches, RSS, cgroup memory, GPU
  memory, KV cache, request and action counts. Exclusive runs (`ASP_EXCLUSIVE=1`) carry no marks.
- `cgroup.stat` anon / file / kernel: the Job memory tile shows what the processes hold (anon)
  against the limit, apart from the page cache (file), which is reclaimable; `memory.current`
  reaching the limit while staging the models only means the cache was trimmed.
- `net`: `/proc/net/dev` per interface. Runs from 2026-12-22 live in a private network namespace
  (`enter_netns`, scripts/lib/netns.sh; `placement.txt` says so), so `lo` is the job's IPC alone: HTTP between
  runner, memory server, env server and vLLM, plus the sampler's two ~50 KB `/metrics` scrapes per
  second. Earlier runs read the node's `lo`, which on a shared node also carried other jobs (1 MB/s
  before this job had a server up, 2026-12-21); there is no per-process view of it.
- `gpu`: NVML per device: utilisation, memory, PCIe rx / tx, power, SM clock, memory per process.
- `vllm`: running / waiting requests, KV-cache use, token and timing counters of both servers.

The sampler costs about 0.4 % of one core.

## Nsight Systems (`ASP_NSYS=1`)

```bash
ASP_NSYS=1 bash scripts/slurm/submit.sh shopping
python -m agent_state_profiler.analysis.gpu_transfers <run dir>
```

The vLLM server runs under `nsys profile`. Capture starts when the model servers are
ready and stops at teardown (vLLM's `/start_profile` / `/stop_profile` with
`--profiler-config profiler=cuda`, nsys `--capture-range=cudaProfilerApi`), so model
loading and compilation are not in the report. Options are documented at
`nsys_prefix` in `scripts/lib/nsys.sh`: `ASP_NSYS_BIN` (2025.x or newer for CUDA 12.8),
`ASP_NSYS_TARGETS` (`llm`, `llm embed`), `ASP_NSYS_MAX_ITERS`, `ASP_NSYS_GRAPH`
(`graph` or `node`), `ASP_NSYS_WAIT_S`. Use it on short runs: the report grows with
the run and nsys adds overhead to the profiled server.

## Analysis tools

### `breakdown` — sanity checks and per-category totals

```bash
python -m agent_state_profiler.analysis.breakdown <run dir>
```

Checks first (events without `mono_ns`, server actions whose caller is missing, LLM
calls without vLLM counters or with other requests in flight). Then per category:
count, inclusive and exclusive seconds (exclusive subtracts child actions and, for an
HTTP client span, the server's handling of the request; what remains is transport).
Then per process group: faults, CPU, context switches, I/O, peak RSS / PSS, and node /
cgroup reclaim over the session.

### `critical_path` — where the agent's time goes

```bash
python -m agent_state_profiler.analysis.critical_path <run dir>
```

The runner's session is the critical path. Every instant of it is attributed to one leaf,
following calls across processes: e.g. `memory.http > server request > mem0.add > LLM >
decode`. Rules:

- Children that overlap (threads) share the overlap equally, so leaves add up to the session.
- LLM calls are split into vLLM queue, prefill and decode, placed at the end of the call;
  the rest is `client` (HTTP, tokenization, parsing). Calls with other requests in flight
  stay `unsplit`.
- Memory-server LLM calls are named after the memory operation around them:
  `llm.memory.update`, `llm.memory.retrieval`, `llm.memory.summarize`; the runner's are `llm.agent`.
- `ipc.*.transport` = client span minus server request; `<server>.server_untraced` = server
  request outside any traced action (FastAPI, validation, thread-pool wait).
- `runner.untraced` = the runner's own Python between calls.
- Older traces without the header: a server root action is attached to the tightest action
  that contains it in time (another process, or another thread of the same one).

Also reported: the runner's state shares (`compute`, `wait.llm`, `wait.memory`,
`wait.env`), per-episode splits, idle fraction and longest idle stretch of each server,
queueing figures, actions not under the runner (`background`, e.g. WebShop start-up),
and fault / I/O counters split pro rata over the leaves.

### `event_cost` — why an event happened and what it cost

```bash
python -m agent_state_profiler.analysis.event_cost <run dir>                       # default events
python -m agent_state_profiler.analysis.event_cost <run dir> --op letta.summarize --top 10
```

For each occurrence of an event (default: `letta.summarize`, `memory.update.*`,
`memory.retrieval.*`, `mem0.add`, `hipporag.index`, `hipporag.graph.*`):

| Line | Content |
| --- | --- |
| why | call chain from the agent down to the event, episode / turn, and the trigger where known (Letta summarization: reply tokens over the context window, or a context-overflow error before a retry) |
| time | duration, whether the agent was blocked on it, and its own time split into leaves as in `critical_path` |
| llm | LLM calls inside it: count, prompt / completion tokens, vLLM queue / prefill / decode |
| res | over the event's interval: CPU, faults, disk and syscall bytes per process group; memory-server RSS before -> after; GPU utilisation; KV-cache use before -> after; node / cgroup reclaim. From 1 s samples pro rata, marked approximate below 2 s |
| gpu | with an nsys report: GPU busy time, H2D / D2H bytes |
| effect | state before -> after recorded by the hooks |

Then per operation: count, total, share of session, mean / p50 / p90 / max, tokens.

### `gpu_transfers` — GPU work per LLM call (nsys runs)

```bash
python -m agent_state_profiler.analysis.gpu_transfers <run dir>
```

GPU busy time (kernels, graph launches, copies, memsets), memcpy count / bytes / time per
direction, and per traced call: GPU busy, GPU idle inside the call (time the request
spent outside the GPU), H2D / D2H bytes, summed per caller (agent, memory server).

## Overheads and caveats

- Each LLM call reads vLLM's `/metrics` twice (a few ms, inside the call's span).
- `letta.summarize` and `hipporag.index` hooks query the backend's state before and after
  (in the span; small next to the LLM work they wrap).
- Resource attribution to actions shorter than a sample period is approximate.
- vLLM's per-request counters are exact for a call only when it was alone on the server;
  `in_flight_at_start` tells.
- Runs with speculative decoding (MTP) change the LLM share of every breakdown; state the
  setting with any reported fraction.

## State graph and taxonomy states

The action spans say what ran and what it cost; the state layer says which logical state
each action created, read, updated or deleted, so costs can be reported per kind of state.

### Recording (`state_access.py`, attached by `memory_hooks.py` and the runners)

`state_access` events (one per access):

| Field | Meaning |
| --- | --- |
| `action_id` | innermost traced action |
| `access` | CREATE / READ / UPDATE / DELETE (for a context window, DELETE = evicted from it) |
| `state_id` | the backend's own id where it has one (Mem0 memory, Letta message / block / passage), else a content hash (HippoRAG ids, chunks `chunk:<md5>`) |
| `object` | object kind, e.g. `runner.memory_chunk`, `mem0.memory`, `letta.in_context_message`, `hipporag.fact` |
| `native_type` | the backend's own category (Letta tier, HippoRAG store, MIRIX table); a signal, never the taxonomy state |
| `size`, `location` | bytes / tokens; where it lives |

`state_derive` events link a state to its sources: COPY_OF (same content in another store),
EXTRACTED_FROM (rewritten by an LLM or OpenIE), SUMMARY_OF (Letta summaries), CONTAINS
(prompts and memory contexts). `state_graph.py` adds SPLIT_OF (server-side pieces of a chunk)
and CONTAINS (states read while serving a memory request). The full text of states that need
a content label goes to `state_content-<pid>.jsonl` (`ASP_STATE_CONTENT=1`, default); the
trace keeps ids and sizes only.

Hooked: Mem0 add / search; Letta turns (in-context messages and core blocks read, added,
evicted, edited), summarization, archival insert / search; HippoRAG index (new chunks,
entities, facts, graph growth), retrieve, rerank; the runner's memory requests and LLM calls.

### Taxonomy states

Two axes and one attribute (configs/taxonomy/kind_taxonomy_states.json):

| | Values | Assigned by |
| --- | --- | --- |
| function | Semantic (what is known), Episodic (what happened), Procedural (how to do it), Execution (what is valid in the current task), Persona (who the user / agent is and their traits) | content, per state or per segment of a chunk; a few kinds fixed by definition (Letta persona / human blocks = Persona, hipporag.graph = Semantic) |
| location | internal (held by the agent) / external (the world itself: files, page, DB, GPU objects) | object kind (`external_objects`) |
| volatile | the unit holds values the world can change (price, stock, result lists) | the labeler, per segment |

A taxonomy state never comes from the backend or the storage location. Copies (COPY_OF) share their
source's label; composite states (prompts, memory contexts) get a taxonomy state mix of what they
contain, weighted by bytes.

### Labeling (`segments.py`, `offline_labeler.py`)

Chunks are split into segments (instruction / action / observation, then rules, goal,
options, each search result, status); a segment's logical id is its normalized content, so a
rule repeated in every step is one logical segment with many physical copies. Each unique
segment is labeled once by an LLM with `configs/taxonomy/label_prompt.md` (temperature 0;
labels are tied to the prompt's hash). A stratified, blind sample is labeled by a person and
the agreement (accuracy, Cohen's kappa, confusion matrix, volatile agreement) is reported.

```bash
python -m agent_state_profiler.taxonomy.offline_labeler <run> stats
python -m agent_state_profiler.taxonomy.offline_labeler <run> label --base-url http://127.0.0.1:<port>/v1
python -m agent_state_profiler.taxonomy.offline_labeler <run> review-sample --n 100 --out review.csv
python -m agent_state_profiler.taxonomy.offline_labeler <run> agreement review.csv
python -m agent_state_profiler.analysis.state_graph <run>
```

`state_graph` reports, per object kind, per taxonomy state and per taxonomy state x location: states, accesses
by type, lifetime, reads per state, reuse interval, size, cost (time of the actions that
touched the states, split equally among the states each action touched), and per taxonomy state the
unique / physical segment counts and duplication factor.
