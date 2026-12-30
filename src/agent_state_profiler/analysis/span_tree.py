"""The call tree of a run across processes, and the attribution of wall time to its leaves.

Shared by critical_path.py (where the agent's time goes), event_cost.py (what one event cost),
state_graph.py (which action touched which state) and gpu_transfers.py (who made a GPU call).

    events = run_files.load_trace_events(run)
    nodes, kids, roles = build_span_tree(events)
    attribute_time(node, t0, t1, 1.0, kids, roles, segments, None)

Spans
  action       one traced action (action_start .. action_end / action_error)
  http_server  one request a server handled (http_request event); its parent is the client's
               action named in the X-ASP-Action header
  llm_phase    vLLM queue / prefill / decode of one LLM call, rebuilt from the server's own
               per-request counters and placed back to back at the end of the call

Cross-process links: the X-ASP-Action header (tracing/trace.py) when present; otherwise, for
older traces, a server's root action is attached to the tightest action of another process
(or another thread of its own) that contains it in time (exact for the sequential agent loop).

Roles of the processes: 'runner' (wrote session_start), 'memory' (memory-backend operations),
'env' (webshop.*), 'webshop' (webshop.runtime.*).
"""
from collections import defaultdict

from agent_state_profiler.opnames import canon

LLM_PHASES = ('queue', 'prefill', 'decode')
NS_PER_S = 1e9

# Memory-server work an LLM call can be part of (innermost enclosing operation wins).
MEMORY_CONTEXT = (
    ('summarize', ('letta.summarize',)),
    ('retrieval', ('memory.retrieval', 'mem0.search', 'hipporag.retrieve', 'letta.passage.list')),
    ('update', ('memory.update', 'mem0.add', 'hipporag.index', 'letta.passage.insert')),
)
# Operations only the memory server runs: they mark its process.
MEMORY_SERVER_OPS = ('mem0.', 'qdrant.', 'embedding.', 'memory.init.', 'memory.update.', 'memory.retrieval.',
                     'memory.footprint.', 'letta.', 'hipporag.')
# Client actions the runner waits on, by what it waits for.
WAIT_KIND = {'memory.http': 'wait.memory', 'environment.http': 'wait.env'}


def event_time(e):
    """An event's time in ns: CLOCK_MONOTONIC (mono_ns), or wall time for traces older than it."""
    return e.get('mono_ns', e['time_ns'])


def memory_context(op):
    """'summarize' / 'retrieval' / 'update' when op is that kind of memory-server work, else None."""
    for name, prefixes in MEMORY_CONTEXT:
        if op.startswith(prefixes):
            return name
    return None


def roles_of(events):
    """{pid: role} from what each process emitted ('runner', 'memory', 'env', 'webshop')."""
    roles = {}
    for e in events:
        op = canon(e.get('operation')) or ''
        if e['kind'] == 'session_start':
            roles[e['pid']] = 'runner'
        elif op.startswith(MEMORY_SERVER_OPS):
            roles.setdefault(e['pid'], 'memory')
        elif op.startswith('webshop.runtime.'):
            roles.setdefault(e['pid'], 'webshop')
        elif op.startswith('webshop.'):
            roles.setdefault(e['pid'], 'env')
    return roles


def role_of(pid, roles):
    """The process's role, or 'pid<n>' for a process with none."""
    return roles.get(pid, f"pid{pid}")


# ---------------------------------------------------------------- building the tree

def _action_node(start, end):
    context = start.get('context') or {}
    result = end.get('result')
    return dict(id=start['action_id'], kind='action', op=canon(start['operation']), pid=start['pid'],
                session=start.get('session_id'),
                thread=start.get('thread_id'), t0=event_time(start), t1=event_time(end),
                parent=start.get('parent_action_id'), remote=start.get('remote_parent_action_id'),
                vllm=end.get('vllm'), error=end['kind'] == 'action_error',
                step=context.get('episode_step'),
                turn=context.get('turn_idx'),
                state=end.get('state'), args=start.get('args'),
                usage=(result or {}).get('usage') if isinstance(result, dict) else None)


def _http_server_node(e, index):
    t0 = e['start_mono_ns']
    return dict(id=f"H{e['pid']}_{index}", kind='http_server', op='http ' + str(e.get('path')),
                pid=e['pid'], t0=t0, t1=t0 + e['duration_ns'], parent=e.get('remote_parent_action_id'),
                remote=None, linked='header')


def _spans(events):
    """(action nodes by id, http_server spans) of the trace."""
    nodes, open_actions, requests = {}, {}, []
    for e in events:
        kind = e['kind']
        if kind == 'action_start':
            open_actions[e['action_id']] = e
        elif kind in ('action_end', 'action_error') and e.get('action_id') in open_actions:
            start = open_actions.pop(e['action_id'])
            nodes[start['action_id']] = _action_node(start, e)
        elif kind == 'http_request':
            requests.append(_http_server_node(e, len(requests)))
    return nodes, requests


def _link_by_header(nodes, requests):
    """A server's root action hangs under the request span that carried the client's action id
    (same pid, same remote parent, inside it in time); else directly under the client action."""
    requests_by_pid = defaultdict(list)
    for r in requests:
        requests_by_pid[r['pid']].append(r)
    for n in nodes.values():
        if n['kind'] != 'action' or n['parent'] is not None or not n['remote']:
            continue
        request = next((r for r in requests_by_pid[n['pid']] if r['parent'] == n['remote']
                        and r['t0'] <= n['t0'] and n['t1'] <= r['t1']), None)
        n['parent'] = request['id'] if request else n['remote']
        n['linked'] = 'header'


def _tightest_container(n, spans_by_start):
    """The latest-starting, then earliest-ending span that contains n in time and is not on
    n's own thread."""
    best = None
    for c in spans_by_start:
        if c['t0'] > n['t0']:
            break
        if c is n or c['t1'] < n['t1'] or (c['pid'] == n['pid'] and c.get('thread') == n.get('thread')):
            continue
        if best is None or (c['t0'], -c['t1']) > (best['t0'], -best['t1']):
            best = c
    return best


def _link_by_containment(nodes, roles):
    """Fallback for roots still unlinked (older traces; work a server hands to a thread pool,
    where the action context does not follow): the tightest action that contains it in time,
    in another process or on another thread of the same one."""
    spans_by_start = sorted((n for n in nodes.values() if n['kind'] in ('action', 'http_server')),
                            key=lambda n: n['t0'])
    runner_pids = {pid for pid, role in roles.items() if role == 'runner'}
    for n in nodes.values():
        if n['parent'] is not None or n['pid'] in runner_pids or n['kind'] != 'action':
            continue
        best = _tightest_container(n, spans_by_start)
        if best:
            n['parent'] = best['id']
            n['linked'] = 'containment' + ('' if best['pid'] != n['pid'] else '.thread')


def _add_llm_phases(nodes):
    """Synthetic queue / prefill / decode children of each LLM call that has its own vLLM
    counter deltas (no other request in flight, exactly one request finished). The phases end
    when the call returns; they are scaled down if they add up to more than the call."""
    for n in list(nodes.values()):
        counters = n.get('vllm')
        if not n['op'].startswith('LLM.') or not counters or counters.get('in_flight_at_start'):
            continue
        durations = [counters.get(f'request_{p}_time_seconds_sum', 0) * NS_PER_S for p in LLM_PHASES]
        if counters.get('request_success_total', 1) != 1 or not sum(durations):
            continue
        scale = min(1.0, (n['t1'] - n['t0']) / sum(durations))
        n['split'] = True
        end = n['t1']
        for phase, dur in reversed(list(zip(LLM_PHASES, durations))):
            dur *= scale
            nodes[f"{n['id']}.{phase}"] = dict(id=f"{n['id']}.{phase}", kind='llm_phase', op=phase, pid=n['pid'],
                                               t0=end - dur, t1=end, parent=n['id'], remote=None)
            end -= dur


def build_span_tree(events):
    """(nodes, kids, roles): spans by id (actions, server requests, synthetic LLM phases) with
    parent links, children per parent id, and the role of each pid."""
    roles = roles_of(events)
    nodes, requests = _spans(events)
    for r in requests:
        nodes[r['id']] = r
    _link_by_header(nodes, requests)
    _link_by_containment(nodes, roles)
    _add_llm_phases(nodes)
    kids = defaultdict(list)
    for n in nodes.values():
        if n['parent'] in nodes:
            kids[n['parent']].append(n)
    return nodes, kids, roles


# ---------------------------------------------------------------- leaves and time attribution

def llm_owner(role, mctx):
    """Who an LLM call works for: 'agent', or 'memory.<update|retrieval|summarize|other>'."""
    return f"memory.{mctx or 'other'}" if role == 'memory' else 'agent'


def leaf_label(n, role, mctx=None):
    """The leaf category of span n when no child covers it."""
    op = n['op']
    if n['kind'] == 'http_server':
        return f'{role}.server_untraced'
    if op.startswith('LLM.'):
        return f'llm.{llm_owner(role, mctx)}' + ('.client' if n.get('split') else '.unsplit')
    if op in ('memory.http', 'environment.http'):
        return 'ipc.' + op.split('.')[0] + '.transport'
    if op.startswith('webshop.') and not op.startswith('webshop.runtime.') and role == 'env':
        return 'ipc.webshop.transport+env'
    return op


def label_role(n, roles, mctx=None):
    """(leaf label, resource group) of span n."""
    role = role_of(n['pid'], roles)
    if n['kind'] == 'llm_phase':
        return f"llm.{llm_owner(role, mctx)}.{n['op']}", 'llm'
    label = leaf_label(n, role, mctx)
    if label.startswith('embedding.'):
        return 'memory.embedding', 'embed'
    if label.startswith('ipc.'):
        return label, 'net'
    return label, role


def _merge_adjacent(parts):
    """Join consecutive (s0, s1, weight) parts that touch and have equal weight."""
    merged = []
    for s0, s1, weight in parts:
        if merged and merged[-1][1] == s0 and merged[-1][2] == weight:
            merged[-1][1] = s1
        else:
            merged.append([s0, s1, weight])
    return merged


def attribute_time(node, a, b, w, kids, roles, out, via, mctx=None):
    """Append (t0, t1, weight, leaf, role, via) segments to `out` that cover node within [a, b].

    Time no child covers goes to the node's own leaf label; where children overlap (threads
    inside mem0.add) each concurrent child gets an equal share of the overlap, so the weighted
    segments always add up to b - a. `via` is what the runner waits on (wait.llm / wait.memory
    / wait.env, set by the outermost client action), 'compute' when nothing; `mctx` the memory
    operation an LLM call runs inside."""
    children = [c for c in kids.get(node['id'], ()) if c['t1'] > a and c['t0'] < b]
    if node['kind'] == 'root':
        label, role = 'runner.untraced', 'runner'
    else:
        if node['kind'] == 'action' and roles.get(node['pid']) == 'memory':
            mctx = memory_context(node['op']) or mctx
        label, role = label_role(node, roles, mctx)
        if via is None and node['kind'] == 'action':
            via = 'wait.llm' if node['op'].startswith('LLM.') else WAIT_KIND.get(node['op'])
    if not children:
        out.append((a, b, w, label, role, via or 'compute'))
        return
    cuts = sorted({a, b, *(max(a, c['t0']) for c in children), *(min(b, c['t1']) for c in children)})
    shares = defaultdict(list)          # child id -> [(s0, s1, weight)]
    for s0, s1 in zip(cuts, cuts[1:]):
        if s1 <= s0:
            continue
        active = [c for c in children if c['t0'] <= s0 and c['t1'] >= s1]
        if not active:
            out.append((s0, s1, w, label, role, via or 'compute'))
            continue
        for c in active:
            shares[c['id']].append((s0, s1, w / len(active)))
    by_id = {c['id']: c for c in children}
    for child_id, parts in shares.items():
        # merged parts keep the recursion small
        for s0, s1, weight in _merge_adjacent(parts):
            attribute_time(by_id[child_id], s0, s1, weight, kids, roles, out, via, mctx)
