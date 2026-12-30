"""The trace side of the resource view (resource_view.py): actions, episodes and LLM calls.

    read_trace(run, t0, pid_group) -> (actions, episodes, open_episodes, llm)

Times are seconds since t0 (the first resource sample, CLOCK_MONOTONIC). Each action is a
list (the page reads it by position):
    [0] start s   [1] end s   [2] operation   [3] process group   [4] pid
    [5] 1 = root action (no parent)   [6] 1 = LLM call   [7] info dict or None
    [8] 1 = leaf (nothing nested inside; the memory lanes count leaves)
    [9] action id, LLM calls only: the key into llm['calls'] (analysis/llm_calls.py)
info holds the vLLM counters of an LLM call (prompt / generated tokens, queue / prefill /
decode s, prefix-cache hit tokens, other requests in flight), the first words of its prompt,
and error=True for a failed action.
"""
import glob
import json

from agent_state_profiler.analysis.llm_calls import Calls
from agent_state_profiler.opnames import canon

NS_PER_S = 1e9
PROMPT_HEAD_CHARS = 72          # how much of an LLM call's first message names it
# vLLM counter of a call -> key in the action's info
VLLM_INFO = (('prompt_tokens_total', 'prompt_tok'), ('generation_tokens_total', 'gen_tok'),
             ('request_queue_time_seconds_sum', 'queue_s'),
             ('request_prefill_time_seconds_sum', 'prefill_s'),
             ('request_decode_time_seconds_sum', 'decode_s'),
             ('prefix_cache_hits_total', 'prefix_hit_tok'),
             ('in_flight_at_start', 'in_flight'))


def compact(x):
    """A number as short as JSON allows: integral values as int, others to 4 significant digits."""
    if x is None:
        return None
    if isinstance(x, int) or float(x).is_integer() and abs(x) < 1e15:
        return int(x)
    return float(f'{x:.4g}')


def trace_files(run):
    """trace-*.jsonl, or trace.jsonl for runs without per-process files."""
    files = sorted(glob.glob(str(run / 'trace-*.jsonl')))
    return files or ([str(run / 'trace.jsonl')] if (run / 'trace.jsonl').exists() else [])


def _events(run):
    for path in trace_files(run):
        with open(path) as f:
            for line in f:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue


def _action_info(start, end, op):
    """What the page shows about one finished action, besides its times; None when nothing."""
    info = {}
    v = end.get('vllm')
    if isinstance(v, dict):
        for counter, key in VLLM_INFO:
            if counter in v:
                info[key] = compact(v[counter])
    if op.startswith('LLM.'):          # what the call was for: how its first message begins
        msgs = (start.get('kwargs') or {}).get('messages') or []
        if msgs and isinstance(msgs[0], dict) and isinstance(msgs[0].get('content'), str):
            info['prompt'] = ' '.join(msgs[0]['content'].split())[:PROMPT_HEAD_CHARS]
    if end.get('kind') == 'action_error':
        info['error'] = True
    return info


def _episode_rows(eps):
    """[start, end, label]; the label names the session when the run has more than one."""
    sessions = {e[2] for e in eps}
    eps.sort()
    return [[s, e, (f'{sess} · ' if len(sessions) > 1 else '') + f'episode {step}'] for s, e, sess, step in eps]


def read_trace(run, t0, pid_group):
    """(actions, episodes, episodes still open at the end, LLM calls); see the module doc."""
    starts, actions, eps, ep_open, parents = {}, [], [], {}, set()
    calls = Calls()
    for e in _events(run):
        k, m = e.get('kind'), e.get('mono_ns')
        if m is None:
            continue
        t = round((m - t0) / NS_PER_S, 4)
        if k == 'action_start':
            starts[e['action_id']] = (t, e)
            if e.get('parent_action_id'):
                parents.add(e['parent_action_id'])
        elif k in ('action_end', 'action_error'):
            st = starts.pop(e.get('action_id'), None)
            if not st:
                continue
            ts, s = st
            op = canon(s.get('operation')) or '?'
            pid = s.get('pid')
            is_llm = op.startswith('LLM.')
            if is_llm:
                calls.add(e.get('action_id'), pid, ts, s.get('kwargs'), e.get('result'))
            info = _action_info(s, e, op)
            actions.append([ts, t, op, pid_group.get(pid, 'other'), pid,
                            1 if s.get('parent_action_id') is None else 0,
                            1 if is_llm else 0, info or None, e.get('action_id')])
        elif k == 'episode_start':
            ep_open[(e.get('session_id'), e.get('step'))] = t
        elif k == 'episode_end':
            key = (e.get('session_id'), e.get('step'))
            if key in ep_open:
                eps.append([ep_open.pop(key), t, key[0] or '', key[1]])
    for a in actions:            # [8]: action id -> leaf flag; LLM calls keep the id as [9]
        action_id = a[8]
        a[8] = 0 if action_id in parents else 1
        if a[6]:
            a.append(action_id)
    episodes = _episode_rows(eps)
    actions.sort(key=lambda a: a[0])
    return actions, episodes, ep_open, calls.result()
