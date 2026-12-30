"""Adapter layer: typed state objects + Action-State graph + hints to the OS.

    Agent framework --(execution & state events)--> Adapter --(object requests & hints)--> OS

The Action-State graph has actions (LLM calls, memory operations, environment steps) and
states (units of data at API boundaries), joined by create / read / update / delete edges.
The adapter keeps that graph (actions, states, edges, state relations) with the same schema
as state_graph.json, gives every state a handle and a hint word (the integer the OS gets
about the state), and sends object requests (create / update hints / release) to a backend
that stands in for the kernel interface:

  model.py    StateObject, Action, Edge, Relation (the graph's nodes and edges)
  hints.py    hint vocabulary, the online hint policy (what can be known at run time, no
              future), and the bit encoding of a hint word (FULL: 16 bits per state / PTE3: 3 bits per page)
  backend.py  OS-side interface. LogBackend writes the request stream (what a kernel module
              would receive); ShmBackend keeps every state as a process-decoupled shared-memory
              object (survives the process that created it) and maps hints onto madvise
  core.py     Adapter: begin/end actions, access (CREATE/READ/UPDATE/DELETE, also planned
              uses), derive, task boundaries, release; recomputes hints and tells the backend
              when a hint word changes
  live.py     what traced processes send to the live adapter (state_access events)
  daemon.py   the live adapter process: socket -> Adapter -> backend, with the run-time
              taxonomy labeler (taxonomy/runtime_labeler.py)
  replay.py   drive the Adapter from a finished run and score its online hints against the
              observed values in state_graph.json (the oracle)

    python -m agent_state_profiler.adapter.replay <run dir> [--policy rules|history] [--backend log|shm]

Offline the adapter is fed by the profiler's events; in a real deployment the framework
(MemGPT, Mem0, ...) calls the same Adapter methods. The OS side (process-decoupled state
objects in the kernel) is not built yet: the backends are user-space stand-ins with the
same interface.
"""
from agent_state_profiler.adapter.core import Adapter

__all__ = ['Adapter']
