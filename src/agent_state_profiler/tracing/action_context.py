"""Which traced action is running right now, in this thread or asyncio task.

Runs inside every traced process (agent runner, memory server, env server, WebShop). The
values are ContextVars, not threading.local, so they follow a request into Starlette's thread
pool and into asyncio tasks.

    from agent_state_profiler.tracing.action_context import current_action
    current_action()        # -> 'A1234_17' inside a traced call, None outside
"""
import contextvars

# HTTP header that carries the caller's action id from one process to the next
# (cross_process.py sends and reads it).
ACTION_HEADER = 'X-ASP-Action'

# Innermost traced action of the current thread / task (set by trace.observe).
CURRENT_ACTION = contextvars.ContextVar('asp_action', default=None)

# Action of another process that this one is serving (from the X-ASP-Action header).
REMOTE_ACTION = contextvars.ContextVar('asp_remote_action', default=None)

# One logical LLM call made of several requests (llm_options.ThinkBudget: thinking capped,
# then a continuation): {'id', 'part', ...}. The observer records it on each request's
# action_start, and state_access merges the parts into one prompt / completion state.
LOGICAL_CALL = contextvars.ContextVar('asp_logical_call', default=None)


def current_action():
    """Id of the innermost traced action running here, or None."""
    return CURRENT_ACTION.get()
