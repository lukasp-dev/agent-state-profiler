"""State-access events: which logical state each action creates, reads, updates or deletes.

Runs inside the traced processes; the `around` hooks here plug into trace.observe(...,
around=...), attached by memory_hooks.py (memory server) and by the runners and servers under
workloads/. combine() chains several hooks on one method. The code lives in tracing/states/
(core, memory, runner, environment); this module is the one place to import it from:

    from agent_state_profiler.tracing import state_access as st
    install_llm_observer(around=st.around_runner_llm)

Emitted into the same trace-<pid>.jsonl as the action spans:

    {"kind": "state_access", "action_id": "A2_51", "access": "CREATE",
     "state_id": "letta:message:message-8f3a...", "object": "letta.in_context_message",
     "backend": "letta", "location": "letta db", "size": {"bytes": 1830, "tokens": 412}, ...}

  action_id   the innermost traced action (trace.current_action) when it happened
  access      CREATE | READ | UPDATE | DELETE. For a context window, DELETE means "evicted
              from the in-context set" (the record may still exist in recall storage).
  state_id    stable identity: the backend's own id where it has one (Mem0 memory id, Letta
              message / block / passage id), else a content hash (HippoRAG's own md5 ids,
              runner chunks).
  object      what kind of object it is; state_graph.py maps objects to the user's state
              taxonomy states (configs/taxonomy/kind_taxonomy_states.json). No taxonomy state
              is assigned here.
  size        bytes of the text, and tokens where the backend counts them.
  location    where the state lives (process memory, SQLite, Qdrant, HippoRAG files, ...).
  native_type the backend's own category, kept as a signal only, never used as our taxonomy
              state (Letta tier: in_context / core / archival; HippoRAG: chunk / entity / fact /
              graph; MIRIX: its memory table; Mem0: none).

`state_derive` events link a state to the states it was made from:

    {"kind": "state_derive", "state_id": "mem0:memory:...", "sources": ["chunk:<md5>"],
     "relation": "EXTRACTED_FROM", "action_id": ...}

  relation   COPY_OF (same content, other store: HippoRAG chunk, Letta passage of a chunk),
             EXTRACTED_FROM (rewritten by an LLM or OpenIE: Mem0 facts, HippoRAG entities and
             facts), SUMMARY_OF (Letta summary of evicted messages), CONTAINS (a memory context
             or prompt built from other states; added by state_graph.py from the call tree).
  Chunks are identified by content (chunk:<md5>) in the runner and in the memory server, so a
  chunk the server passes on unsplit is one state across both processes; server-side pieces of
  a split chunk are linked to it by state_graph.py (SPLIT_OF).

Content for taxonomy labeling: with ASP_STATE_CONTENT=1 (default) the full text of every state
that needs a content label (chunks, Mem0 memories, Letta messages / blocks / passages,
HippoRAG entities / facts) goes to state_content-<pid>.jsonl, once per (state, text version);
the trace keeps only ids and sizes, plus a short `preview` (first 80 characters) to help label
objects whose kind alone is mixed (Mem0 records). The agent's prompts (runner.llm_prompt) are
stored as message parts (content_messages), each distinct message once; completions as text.
"""
# Everything below is re-exported (used by memory_hooks.py, the workloads and the tests).
from agent_state_profiler.tracing.action_context import current_action
from agent_state_profiler.tracing.states.core import (
    CONTENT, INPUT_PIECE, PREVIEW, chunk_id, combine, content, content_messages, derive, emit,
    first_seen, md5, message_text, text_size)
from agent_state_profiler.tracing.states.environment import (
    around_env_observation, around_env_reset, around_env_step, around_webshop_close,
    around_webshop_create, around_webshop_reset, around_webshop_step)
from agent_state_profiler.tracing.states.memory import (
    MEM0_ACCESS, around_add_chunk, around_hipporag_index, around_hipporag_rerank,
    around_hipporag_retrieve, around_letta_insert_passage, around_letta_list_passages,
    around_letta_step, around_letta_summarize, around_mem0_add, around_mem0_search,
    around_memorag_memorize, around_memorag_search, around_qdrant_search, mem0_mark_update_lookup)
from agent_state_profiler.tracing.states.runner import (
    around_runner_env_post, around_runner_llm, around_runner_memory_post, observation_id, prompt_parts)
