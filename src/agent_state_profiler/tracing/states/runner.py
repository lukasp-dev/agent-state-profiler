"""State accesses on the agent runner's side: memory chunks, memory contexts, prompts, replies.

Runs in the agent runner process (workloads/shopping/run.py, beam/run.py, ama_bench/run.py,
memoryarena/math_runner.py), attached to the runner's HTTP clients and its LLM calls:

    install_llm_observer(around=around_runner_llm)
    observe(MemoryClient, '_post', 'memory.http', around=around_runner_memory_post)
    observe(EnvironmentClient, '_post', 'environment.http', around=around_runner_env_post)

A prompt (runner.llm_prompt) is linked by CONTAINS to the states it is made of
(prompt_parts): memory contexts, observations and earlier replies the runner has seen
recently are found in its messages by their text.
"""
import json
import re

from agent_state_profiler.tracing.action_context import LOGICAL_CALL, current_action
from agent_state_profiler.tracing.states.core import (
    PREVIEW, chunk_id, content_messages, derive, emit, md5, message_text, text_size)

RECENT_CONTEXTS = 8              # memory contexts kept to be found in prompts
RECENT_COMPLETIONS = 64          # earlier replies kept to be found in prompts
RECENT_OBSERVATIONS = 64         # env observations kept to be found in prompts
MEMORY_CONTEXT_END = '</memory_context>'

_recent_contexts = {}       # memory contexts the runner received lately, to find them in prompts
_recent_completions = {}    # completions of earlier calls: the next prompts carry them as assistant messages
_recent_observations = {}   # observation text the runner received from the env server, by md5
_prompt_messages_seen = set()
_FILLER = re.compile(r'(\s|User:)+')


def _remember(recent, key, value, limit):
    """recent[key] = value, dropping the oldest entries beyond limit."""
    recent[key] = value
    while len(recent) > limit:
        recent.pop(next(iter(recent)))


def observation_id(text):
    return f'env:observation:{md5(text)}'


# ------------------------------------------------------------------ memory server
def _memory_context_block(prompt):
    """wrap_user_prompt returns "<memory_context>...</memory_context>\\nUser: <prompt>": the
    state is the memory block; the user's text (an observation) is its own state."""
    end = prompt.find(MEMORY_CONTEXT_END)
    return prompt[:end + len(MEMORY_CONTEXT_END)] if end >= 0 else prompt


def around_runner_memory_post(client, args, kwargs):
    """Runner side of memory HTTP: chunks it writes, memory context it receives."""
    action_id = current_action()
    path = args[0] if args else kwargs.get('path', '')
    payload = (args[1] if len(args) > 1 else kwargs.get('payload')) or {}

    if path.endswith('/add'):      # before the request: the server reads it while we wait
        text = payload.get('chunk') or payload.get('content') or json.dumps(payload.get('messages', ''))
        emit('CREATE', chunk_id(text), 'runner.memory_chunk', 'runner', 'runner process -> memory server',
             text_size(text), action_id=action_id, preview=text[:PREVIEW], text=text)

    def finish(result):
        if 'wrap_user_prompt' not in path and 'search' not in path:
            return {}
        prompt = result.get('prompt') if isinstance(result, dict) else None
        if isinstance(prompt, str):
            memory_context = _memory_context_block(prompt)
            state_id = f'runner:memory_context:{md5(memory_context)}'
            tokens = (result or {}).get('memory_context_tokens')
            emit('CREATE', state_id, 'runner.memory_context', 'runner', 'runner process (from memory server)',
                 text_size(memory_context, tokens), action_id=action_id)
            _remember(_recent_contexts, state_id, memory_context, RECENT_CONTEXTS)
        return {}
    return finish


# --------------------------------------------------------------------- env server
def around_runner_env_post(client, args, kwargs):
    """Runner side of env HTTP: remember the observation text, to find it in later prompts."""
    def finish(result):
        observation = result.get('observation') if isinstance(result, dict) else None
        text = observation.get('state') if isinstance(observation, dict) else None
        if isinstance(text, str) and text:
            _remember(_recent_observations, md5(text), text, RECENT_OBSERVATIONS)
        return {}
    return finish


# ------------------------------------------------------------------------ prompts
def prompt_parts(messages, action_id):
    """The states a prompt is made of (CONTAINS sources), in message order:
      runner.memory_context  the memory block a user message carries
      env.observation        the WebShop page text the env server returned (created there)
      runner.llm_completion  an earlier reply of the agent
      runner.prompt_message  anything else: system prompt, task rules, fixed turns ("Ok.");
                             created here the first time it is seen, with its text for the
                             run-time labeler
    A message is matched by the known parts it contains; what is left (beyond whitespace and
    the 'User:' prefix) is a prompt message."""
    parts = []
    completions = {text.strip(): state_id for state_id, text in _recent_completions.items()
                   if text and text.strip()}
    for message in messages:
        if not isinstance(message, dict):
            continue
        rest = message_text(message)
        if message.get('role') == 'assistant' and rest.strip() in completions:
            parts.append(completions[rest.strip()])
            continue
        for state_id, memory_context in list(_recent_contexts.items()):
            if memory_context and memory_context in rest:
                parts.append(state_id)
                rest = rest.replace(memory_context, '')
        for observation in list(_recent_observations.values()):
            if observation in rest:
                parts.append(observation_id(observation))
                rest = rest.replace(observation, '')
        if not _FILLER.sub('', rest):
            continue
        parts.append(_prompt_message_state(rest.strip(), message.get('role'), action_id))
    return list(dict.fromkeys(parts))


def _prompt_message_state(text, role, action_id):
    """State id of a prompt message; created (with its text) the first time it is seen."""
    state_id = f'runner:msg:{md5(text)}'
    if state_id not in _prompt_messages_seen:
        _prompt_messages_seen.add(state_id)
        emit('CREATE', state_id, 'runner.prompt_message', 'runner', 'runner process (agent prompt)',
             text_size(text), action_id=action_id, role=role, preview=text[:PREVIEW], text=text)
    return state_id


# ---------------------------------------------------------------------- LLM calls
PROMPT_LOCATION = 'runner process -> LLM server'
COMPLETION_LOCATION = 'runner process (from LLM server)'


def _create_completion(state_id, text, usage, action_id, **meta):
    _remember(_recent_completions, state_id, text, RECENT_COMPLETIONS)
    emit('CREATE', state_id, 'runner.llm_completion', 'runner', COMPLETION_LOCATION,
         text_size(text, getattr(usage, 'completion_tokens', None)), action_id=action_id, text=text, **meta)


def _answer_and_finish_reason(result):
    try:
        return result.choices[0].message.content or '', getattr(result.choices[0], 'finish_reason', None)
    except Exception:
        return '', None


def around_runner_llm(completions, args, kwargs):
    """Prompt sent and completion received by the agent's LLM call.

    One agent call split into requests by llm_options.ThinkBudget (part 1: thinking cut at
    the budget, part 2: continuation) is one prompt state and one completion state: part 1
    reads the prompt and, when it stops on length, leaves no completion; part 2 reads the
    same prompt (its extra assistant turn is our forcing, not the agent's) and creates the
    completion, keyed by the logical call. Both requests stay as LLM spans in the trace.
    """
    action_id = current_action()
    messages = kwargs.get('messages') or []
    prompt_json = json.dumps(messages, default=str)
    logical_call = LOGICAL_CALL.get()
    part = logical_call['part'] if logical_call else 0

    def finish(result):
        usage = getattr(result, 'usage', None)
        prompt_tokens = getattr(usage, 'prompt_tokens', None)
        if part >= 2 and logical_call.get('prompt_state'):
            _finish_continuation(logical_call, part, result, usage, prompt_json, prompt_tokens,
                                 len(messages) - 1, action_id)
            return {}
        prompt_id = f'runner:prompt:{md5(prompt_json)}'
        emit('READ', prompt_id, 'runner.llm_prompt', 'runner', PROMPT_LOCATION,
             text_size(prompt_json, prompt_tokens), action_id=action_id, messages=len(messages))
        derive(prompt_id, prompt_parts(messages, action_id), 'CONTAINS', action_id=action_id)
        content_messages(prompt_id, 'runner.llm_prompt', messages)
        text, finish_reason = _answer_and_finish_reason(result)
        if part == 1 and finish_reason == 'length':      # ThinkBudget continues it: no completion yet
            logical_call['prompt_state'], logical_call['partial'] = prompt_id, text
            return {}
        # one state per call: streamed summaries carry no response id, and keying on the text
        # merged every empty (truncated) completion, or any repeated reply, into one state
        completion_key = getattr(result, 'id', None) or action_id or md5(text)
        _create_completion(f'runner:completion:{completion_key}', text, usage, action_id)
        return {}
    return finish


def _finish_continuation(logical_call, part, result, usage, prompt_json, prompt_tokens,
                         message_count, action_id):
    """Part 2+ of a ThinkBudget call: reads part 1's prompt, creates the whole completion."""
    emit('READ', logical_call['prompt_state'], 'runner.llm_prompt', 'runner', PROMPT_LOCATION,
         text_size(prompt_json, prompt_tokens), action_id=action_id, messages=message_count,
         logical_call=logical_call['id'], logical_part=part)
    try:
        text = logical_call.get('partial', '') + (result.choices[0].message.content or '')
    except Exception:
        text = logical_call.get('partial', '')
    _create_completion(f'runner:completion:{logical_call["id"]}', text, usage, action_id,
                       logical_call=logical_call['id'], logical_part=part)
