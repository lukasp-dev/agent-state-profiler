# MemoryArena patches

`port.patch` is the MemoryArena fork used by the agent-memory-profiling paper
(§4.6), copied unmodified from
[Tambe-Lab/agent-memory-profiling](https://github.com/Tambe-Lab/agent-memory-profiling)
`external/memoryarena_port/port.patch` at commit `30a157b`.

| | |
| --- | --- |
| Applies to | `ZexueHe/MemoryArena` @ `6cd9de14b71915e39ac742a20dc33785e14b6aab` |
| sha256 | `e7e835cb2ba4b61a210a53674144a873f40a27ea74c7a007d5a0d339b94d3cb0` |
| License | Apache-2.0 (vendored third-party code inside keeps its own license) |

It adds profiler hooks, local vLLM serving support, robustness fixes, and
extra memory backends (bm25, hipporag, embed_rag, …). It does not change any
memory system's algorithm.

`scripts/setup.sh` applies it and refuses to run on a checkout that differs
from upstream + this patch. agent-state-profiler carries **no other changes to
MemoryArena**: its tracing hooks are installed from outside, by
`agent_state_profiler.workloads.memoryarena.services` and `agent_state_profiler.workloads.memoryarena.webshop_lite`.

To update: copy the new `port.patch`, update the commit and checksum here and
in `scripts/setup.sh`, and move the submodule if the patch's base changed.
