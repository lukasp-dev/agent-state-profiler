"""The in-process observer: wrap methods so every call becomes an action in the trace.

Runs inside every traced process. The workload entry points import it and wrap the methods
they care about (workloads/memoryarena/services.py and webshop_lite.py, the runners under
workloads/, tracing/memory_hooks.py for the memory backends):

    from agent_state_profiler.tracing.trace import observe, install_llm_observer
    observe(MemoryClient, '_post', 'memory.http', around=state_access.around_runner_memory_post)
    install_llm_observer()      # every OpenAI-SDK chat call -> 'LLM.chat.completions.create'

Each call of a wrapped method writes (events.py, into trace-<pid>.jsonl):
  action_start  action_id ('A<pid>_<n>'), parent_action_id (innermost traced action of this
                thread / task), operation, args, kwargs, context (episode step / turn and
                the runner's retained objects, see episode_locals), external_before, and
                remote_parent_action_id (a root action of a server request, from the
                caller's X-ASP-Action header) or logical_call (a ThinkBudget part)
  action_end    action_id, result, context, the action's thread counters
                (action_counters.py) and whatever the `around` hook returns
  action_error  action_id, error, thread counters

Events are observations; mapping them to a graph is left to the analysis code. The pieces:
  events.py          writing events (event, add_listener)
  action_context.py  the current action, remote parent and logical LLM call (ContextVars)
  streams.py         streamed LLM responses: the action ends when the stream does
  cross_process.py   X-ASP-Action propagation over HTTP, RemoteActionMiddleware
  llm_metrics.py     vLLM counters around each LLM call
  state_access.py    which state an action creates / reads / updates / deletes
"""
import functools
import itertools
import os
import sys

from agent_state_profiler.tracing import action_counters
from agent_state_profiler.tracing.action_context import (  # noqa: F401  (re-exported)
    ACTION_HEADER as HEADER, CURRENT_ACTION, LOGICAL_CALL, REMOTE_ACTION, current_action)
from agent_state_profiler.tracing.cross_process import (  # noqa: F401  (re-exported)
    RemoteActionMiddleware, install_http_propagation)
from agent_state_profiler.tracing.events import (  # noqa: F401  (re-exported)
    OUT, SESSION, add_listener, event, safe, watch_log_writes)
from agent_state_profiler.tracing.llm_metrics import vllm_delta_around
from agent_state_profiler.tracing.streams import ObservedStream, is_stream

_action_numbers = itertools.count(1)

SHORT_STRING_CHARS = 80           # light observation keeps strings up to this long (names, ids)
EPISODE_FUNCTION = 'run_episode'  # the benchmark function whose locals tag each action
EPISODE_OBJECTS = ['conversation', 'turns', 'observation', 'input_messages']
RETAINED_ENV_ATTRIBUTES = ['completed_steps', 'purchased_asins', 'purchased_prices',
                           'current_total_expense', 'agent_outputs']


# ------------------------------------------------------------------ what a call is about
def episode_locals(frame):
    """Episode step, turn and retained objects of the nearest `run_episode` frame up the stack.

    MemoryArena's run_episode (and BEAM's runner, named after it on purpose) keeps the
    conversation, the turn records and the current observation in local variables; each
    action records their Python ids and values, so the shopping export can follow those
    objects. Returns {} outside an episode.
    """
    while frame:
        if frame.f_code.co_name == EPISODE_FUNCTION:
            return _episode_context(frame.f_locals)
        frame = frame.f_back
    return {}


def _episode_context(local_vars):
    has_agent = 'agent' in local_vars
    agent = local_vars['agent'] if has_agent else None
    objects = {name: {'python_id': id(local_vars[name]), 'value': safe(local_vars[name])}
               for name in EPISODE_OBJECTS if name in local_vars}
    turn_lists = [('runner_turns', local_vars.get('turns', [])),
                  ('agent_turns', agent.turns if has_agent else [])]
    observation_aliases = {
        name: [id(turn['observation']) for turn in turns
               if isinstance(turn, dict) and isinstance(turn.get('observation'), dict)]
        for name, turns in turn_lists}
    agent_turns = {'python_id': id(agent.turns), 'value': safe(agent.turns)} if has_agent else None
    return {'episode_step': local_vars.get('step_num'), 'turn_idx': local_vars.get('turn_idx'),
            'objects': objects, 'observation_aliases': observation_aliases, 'agent_turns': agent_turns}


def upstream_sessions(env_client, args, result=None):
    """WebShop sessions behind a MemoryArena env client (include_self=True observations):
    [{'env_idx', 'upstream_session', 'python_id', 'value'}, ...] of env_client.env[idx]."""
    envs = getattr(env_client, 'env', None)
    if not isinstance(envs, dict):
        return []
    env_idx = args[0] if args else result
    env = envs.get(env_idx)
    if env is None:
        return []
    sessions = getattr(getattr(env, 'server', None), 'user_sessions', {})
    return [{'env_idx': env_idx, 'upstream_session': str(key), 'python_id': id(value), 'value': safe(value)}
            for key, value in sessions.items()]


def shape(value):
    """Size-only summary for light observation (no content)."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str) and len(value) <= SHORT_STRING_CHARS:
        return value
    if isinstance(value, (str, bytes)):
        return {'type': type(value).__name__, 'len': len(value)}
    if isinstance(value, (list, tuple, set, dict)):
        return {'type': type(value).__name__, 'len': len(value)}
    return {'type': type(value).__name__}


def _retained_env_state(env_client):
    return {name: {'python_id': id(getattr(env_client, name)), 'value': safe(getattr(env_client, name))}
            for name in RETAINED_ENV_ATTRIBUTES if hasattr(env_client, name)}


# ------------------------------------------------------------------------ around hooks
def chain_arounds(arounds, error_key='around_errors'):
    """One `around` hook that runs several; their action_end fields are merged.

    A hook that fails to start is skipped; one whose finish fails adds repr(error) to the
    list under error_key. Returns None (no finish) when no hook started.
    """
    arounds = [around for around in arounds if around]

    def around(self, args, kwargs):
        finishes = []
        for each in arounds:
            try:
                finish = each(self, args, kwargs)
            except Exception:
                finish = None
            if finish:
                finishes.append(finish)
        if not finishes:
            return None

        def finish_all(result):
            fields = {}
            for finish in finishes:
                try:
                    fields.update(finish(result) or {})
                except Exception as e:
                    fields.setdefault(error_key, []).append(repr(e))
            return fields
        return finish_all
    return around


def _start_around(around, self, args, kwargs):
    if not around:
        return None
    try:
        return around(self, args, kwargs)
    except Exception:
        return None


def _apply_finish(finish, result, fields):
    if finish:
        try:
            fields.update(finish(result))
        except Exception as e:
            fields['around_error'] = repr(e)


# ------------------------------------------------------------------------------ observe
def observe(cls, name, label=None, include_self=False, around=None, light=False):
    """Wrap cls.name so each call emits action_start / action_end (or action_error).

    label         operation name (default '<class>.<method>')
    around        around(self, args, kwargs) -> finish(result) -> dict of extra action_end
                  fields; it runs inside the action (its own events get this action's id)
    light         record only the shape of args / result (for large library objects)
    include_self  self is a MemoryArena env client: record its WebShop sessions before and
                  after, and its purchase tracking ('retained') at the end
    A method is wrapped only once; later calls for the same method do nothing.
    """
    original = getattr(cls, name)
    if getattr(original, '_asp_observed', False):
        return
    operation = label or f'{cls.__name__}.{name}'

    @functools.wraps(original)
    def wrapped(self, *args, **kwargs):
        caller = sys._getframe(1)
        action_id = f'A{os.getpid()}_{next(_action_numbers)}'
        _emit_action_start(action_id, operation, self, args, kwargs, caller, include_self, light)
        token = CURRENT_ACTION.set(action_id)
        finish = _start_around(around, self, args, kwargs)
        counters = action_counters.begin()     # this thread's counters, around the call only
        try:
            result = original(self, *args, **kwargs)
            if kwargs.get('stream') and is_stream(result):
                # A streamed call returns at once; the action ends when the caller has
                # consumed or closed the stream (the agent, vendored Mem0 / Letta).
                return ObservedStream(result, _stream_end_handler(action_id, counters, finish))
            fields = action_counters.end(counters)
            _apply_finish(finish, result, fields)
            if isinstance(result, dict) and isinstance(result.get('observation'), dict):
                fields['observation_python_id'] = id(result['observation'])
            if include_self:
                fields['external_after'] = upstream_sessions(self, args, result)
                fields['retained_owner_python_id'] = id(self)
                fields['retained'] = _retained_env_state(self)
            event('action_end', action_id=action_id, result=shape(result) if light else result,
                  context=episode_locals(caller), **fields)
            return result
        except BaseException as e:
            event('action_error', action_id=action_id, error=type(e).__name__ + ': ' + str(e),
                  **action_counters.end(counters))
            raise
        finally:
            CURRENT_ACTION.reset(token)

    wrapped._asp_observed = True
    setattr(cls, name, wrapped)


def _emit_action_start(action_id, operation, self, args, kwargs, caller, include_self, light):
    context = episode_locals(caller)
    parent = CURRENT_ACTION.get()
    link = {} if parent else {'remote_parent_action_id': REMOTE_ACTION.get()}
    logical_call = LOGICAL_CALL.get()
    if logical_call:
        link = dict(link, logical_call={'id': logical_call['id'], 'part': logical_call['part']})
    if light:
        recorded_args = [shape(arg) for arg in args]
        recorded_kwargs = {key: shape(value) for key, value in kwargs.items()}
    else:
        recorded_args, recorded_kwargs = args, kwargs
    event('action_start', action_id=action_id, parent_action_id=parent, operation=operation,
          args=recorded_args, kwargs=recorded_kwargs, context=context,
          external_before=upstream_sessions(self, args) if include_self else [], **link)


def _stream_end_handler(action_id, counters, finish):
    """done(summary) for ObservedStream: writes the action_end of a streamed call."""
    def done(summary):
        fields = action_counters.end(counters)     # thread_moved when consumed on another thread
        _apply_finish(finish, summary, fields)
        usage = summary.usage
        usage = usage.model_dump() if hasattr(usage, 'model_dump') else safe(usage)
        event('action_end', action_id=action_id,
              result={'stream': True, 'content': summary.choices[0].message.content, 'usage': usage},
              context={}, stream_timeline=getattr(summary, 'timeline', None), **fields)
    return done


# ------------------------------------------------------------------------- LLM calls
def install_llm_observer(around=None):
    """Trace every OpenAI-SDK chat call of this process as 'LLM.chat.completions.create',
    with vLLM's counters around it, and send action ids with every HTTP request.
    around: an extra hook for this process's LLM calls (runners pass
    state_access.around_runner_llm)."""
    from openai.resources.chat.completions import Completions
    install_http_propagation()
    observe(Completions, 'create', 'LLM.chat.completions.create',
            around=chain_arounds([vllm_delta_around, around]))


# ------------------------------------------------------------------- at import time
try:
    watch_log_writes()
except Exception:
    pass

# Real-time adapter (adapter/live.py): forward this process's events when the daemon runs.
if os.environ.get('ASP_ADAPTER_SOCKET'):
    try:
        from agent_state_profiler.adapter import live as _adapter_live
        _adapter_live.install()
    except Exception as _e:
        print(f'[asp] adapter forwarding disabled: {_e!r}')
