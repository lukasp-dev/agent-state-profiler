"""Send each WebShop observation to the agent once.

MemoryArena's run_episode ends a turn with
    conversation = input_messages + [output_message, observation_message]
and starts the next one by appending the same observation again as `prompt`, so from turn 2 on every
observation is in the agent's prompt twice (36-46 % of its characters in our runs). The benchmark's
files stay as they are; the shopping runner drops the second copy just before the LLM call.
ASP_KEEP_REPEATED_OBSERVATION=1 keeps the upstream prompt (all runs before 2026-12-23).
What is stored in memory does not change: its entries are built from the turns, not from the prompt.
"""
import functools
import os


def enabled():
    return os.environ.get('ASP_KEEP_REPEATED_OBSERVATION', '0') != '1'


def drop(messages):
    """Remove the last message when it repeats the user message before it. In place: the runner builds
    the next turn's conversation and the turn record from this same list."""
    if len(messages) > 1 and messages[-1].get('role') == 'user' and messages[-1] == messages[-2]:
        messages.pop()
    return messages


def install(agent_cls):
    """Wrap act_with_messages. Install after trace.observe, so the trace records what is sent."""
    if not enabled():
        return
    old = agent_cls.act_with_messages

    @functools.wraps(old)
    def act_with_messages(self, messages, *a, **k):
        return old(self, drop(messages), *a, **k)
    agent_cls.act_with_messages = act_with_messages
