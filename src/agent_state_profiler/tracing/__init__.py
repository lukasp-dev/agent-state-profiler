"""In-process tracing: runs inside the traced processes (agent runner, memory server, env server,
WebShop) and writes trace-*.jsonl and state_content-*.jsonl into the run directory.

  trace.py            observe(): method calls -> action_start / action_end events
  events.py           writing events; action_context.py: the current action (ContextVars)
  streams.py          streamed LLM responses; llm_metrics.py: vLLM counters per LLM call
  cross_process.py    caller action ids over HTTP (X-ASP-Action)
  action_counters.py  per-action CPU / hardware counters of the calling thread
  state_access.py     state_access / state_derive events (code in states/)
  memory_hooks.py     memory-server hooks for every backend (Mem0, Letta, HippoRAG, MemoRAG)
"""
