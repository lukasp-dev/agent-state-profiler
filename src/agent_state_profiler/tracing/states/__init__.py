"""State-access recording, split by where the state lives. Import it through
tracing/state_access.py, which re-exports every hook and helper:

  core.py         emit / derive / content: the state_access and state_derive events
  memory.py       inside the memory server: Mem0, Letta, HippoRAG, MemoRAG, input pieces
  runner.py       the agent runner: memory chunks and contexts, prompts, completions
  environment.py  the shopping environment: env server and WebShop process
"""
