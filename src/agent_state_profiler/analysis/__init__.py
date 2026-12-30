"""Offline analysis of a finished run directory (no GPU needed).

Reports (each a `python -m agent_state_profiler.analysis.<module> <run dir>` command):
  breakdown       is the instrumentation complete? time per category, resources per process group
  critical_path   where the agent's wall time goes across processes: waits, queueing, idle
  event_cost      per event (a summarization, a memory update, ...): why, how long, what it used and changed
  state_graph     the Action-State graph with taxonomy states and observed hint fields (state_graph.json)
  turn_table      one row per agent turn (turn_table.json, the website's Turns view)
  mem0_ops        one record per Mem0 operation with the machine's samples (mem0_ops.json, Mem0 view)
  memory_split    episode time: agent LLM vs memory system vs environment
  hardware        the machine's capacities (GPUs, cores, RAM, vLLM KV cache)
  gpu_transfers   GPU busy time and host<->device copies per LLM call (runs with ASP_NSYS=1)

Shared pieces:
  run_files       readers of trace-*.jsonl and resources.jsonl
  span_tree       the cross-process call tree and the attribution of time to its leaves
  state_taxonomy, state_hints   the taxonomy-state and hint-field parts of state_graph
  mem0_steps, mem0_series       the action-tree and resource-sample parts of mem0_ops
  llm_calls       what each LLM call was given and answered (for views/resource_view.py)

graph_view, resource_view and site here only forward to agent_state_profiler.views (moved there).
"""
