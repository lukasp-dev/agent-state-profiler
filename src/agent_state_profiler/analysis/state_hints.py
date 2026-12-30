"""Hint fields of the Action-State graph, as OBSERVED in the trace (used by state_graph.py).

The graph carries the fields the adapter hands to the OS (docs: adapter design, 2026-12-01).
Offline, each one is the value the trace shows: an oracle for the hint, to see what a hint
would have said and how well cheap signals predict it. "unknown" where the trace cannot tell.

    hint_fields(events, nodes, edges, states, deriv, creator, roles)   fills, in place,
      action  agent_id, task_id, selectivity (search actions)
      edge    _scope, _pattern (access_pattern)
      state   state_handle, kind, reuse, sharing, discardable (+ basis), reconstructability
              (+ deterministic, basis), write_cost, reconstruction_cost, criticality
"""
import bisect
from collections import Counter, defaultdict

from agent_state_profiler.analysis.span_tree import NS_PER_S, event_time

LLM_DERIVED = ('EXTRACTED_FROM', 'SUMMARY_OF')     # an LLM wrote it: re-running gives other text
EXACT_DERIVED = ('COPY_OF', 'SPLIT_OF')            # deterministic from the source
FULLY_COMPOSED = {'runner.memory_context'}         # a composite made only of the states it CONTAINS
SEARCH_OPS = ('mem0.search', 'memory.retrieval')   # read k records out of a store
INCLUDED_BY = ('CONTAINS', 'COPY_OF')              # relations that put a source's content into a state
# 'session' is trace.SESSION's default in processes without ASP_SESSION_ID (the memory / env
# servers): not a session of their own, so the agent is the caller's
NO_SESSION = ('', 'session')


def access_pattern(op, access, obj):
    """access_pattern of one edge, by rule. The traced unit is always moved whole (scope
    'whole'); a record read by a search is picked from its store by similarity, so it is a
    non-sequential access to the store (the action's selectivity gives k of N)."""
    if access == 'READ' and op.startswith(SEARCH_OPS):
        return 'non-sequential'
    if access in ('CREATE', 'UPDATE', 'READ'):
        return 'sequential'
    return 'unknown'


# ---------------------------------------------------------------- actions: agent and task

def _inherited(nodes, n, key):
    """n[key], else the nearest ancestor's (a session named like NO_SESSION does not count)."""
    seen = set()
    while n is not None and n['id'] not in seen:
        seen.add(n['id'])
        if n.get(key) is not None and not (key == 'session' and n[key] in NO_SESSION):
            return n[key]
        n = nodes.get(n.get('parent'))
    return None


def _assign_agents_and_tasks(events, nodes):
    """agent_id and task_id of every action; returns {task: time the task ended}."""
    # runners that only mark task ends (physics: one episode_end per subtask): an action
    # without a step belongs to the task after the last end before it
    ends = sorted(event_time(e) for e in events if e['kind'] in ('episode_end', 'episode_error'))
    marks_only = not any(e['kind'] == 'episode_start' for e in events)
    for n in nodes.values():
        if n.get('kind') == 'action':
            n['task_id'] = _inherited(nodes, n, 'step')
            if n['task_id'] is None and marks_only and ends:
                n['task_id'] = bisect.bisect_left(ends, n['t0']) + 1
            n['agent_id'] = _inherited(nodes, n, 'session')
    # task windows: episode_start .. next episode_start / last event of the run
    starts = sorted((event_time(e), e.get('step')) for e in events if e['kind'] == 'episode_start')
    t_end = max(event_time(e) for e in events)
    task_end = {step: (starts[i + 1][0] if i + 1 < len(starts) else t_end) for i, (_, step) in enumerate(starts)}
    if marks_only:
        task_end = {i + 1: t for i, t in enumerate(ends)}
    return task_end, t_end


def _edge_patterns(edges, nodes):
    for e in edges:
        n = nodes.get(e['action_id'], {})
        e['_scope'] = 'whole'
        # a hook that knows the access (a catalog search) says so; otherwise the rule by op
        e['_pattern'] = e.get('pattern') or access_pattern(n.get('op') or '', e['access'], e['object'])


def _search_selectivity(edges, nodes):
    """Per search action: Mem0 records it read / records of the store alive when it began."""
    live = 0
    reads_by_action = defaultdict(int)
    live_at_search = {}
    for e in sorted(edges, key=event_time):
        if e['object'] != 'mem0.memory':
            continue
        if e['access'] == 'CREATE':
            live += 1
        elif e['access'] == 'DELETE':
            live -= 1
        elif e['access'] == 'READ' and (nodes.get(e['action_id'], {}).get('op') or '').startswith(SEARCH_OPS):
            reads_by_action[e['action_id']] += 1
            live_at_search.setdefault(e['action_id'], live)
    for aid, k in reads_by_action.items():
        n_live = live_at_search[aid]
        nodes[aid]['selectivity'] = dict(store='mem0.memory', read=k, live=n_live,
                                         fraction=round(k / n_live, 3) if n_live else None)


# ---------------------------------------------------------------- states

def _llm_tokens_under(nodes, kids, aid):
    """Total tokens of the LLM calls in action aid's subtree, its own included."""
    total, stack = 0, [aid]
    while stack:
        for c in kids.get(stack.pop(), ()):
            total += ((c.get('usage') or {}).get('total_tokens') or 0)
            stack.append(c['id'])
    return total + (((nodes.get(aid) or {}).get('usage') or {}).get('total_tokens') or 0)


def _task(nodes, e):
    return nodes.get(e['action_id'], {}).get('task_id')


def _reuse(s, sid, es, tasks, includers, per_state, nodes, t_end):
    """Uses after the first access: later READs, and inclusion into a state made later (a prompt
    or memory context that CONTAINS it, a copy); split by the task that made the state."""
    born = tasks[0] if tasks else None
    reads = [(e, t) for e, t in list(zip(es, tasks))[1:] if e['access'] == 'READ']
    for tgt in includers.get(sid, ()):
        target_edges = per_state.get(tgt)
        if target_edges and event_time(target_edges[0]) > event_time(es[0]):
            reads.append((target_edges[0], _task(nodes, target_edges[0])))
    return dict(
        next_access_gaps_s=s['reuse_s'],
        reads_same_task=sum(1 for _, t in reads if t == born),
        reads_later_tasks=sum(1 for _, t in reads if t is not None and born is not None and t != born),
        last_use_ns=s['last_ns'],
        idle_after_last_use_s=round((t_end - s['last_ns']) / NS_PER_S, 3))


def _sharing(es, tasks, nodes):
    return dict(
        actions=len({e['action_id'] for e in es}),
        agents=len({nodes.get(e['action_id'], {}).get('agent_id') for e in es} - {None}),
        tasks=len(set(tasks) - {None}),
        processes=len({nodes.get(e['action_id'], {}).get('pid') for e in es} - {None}),
        scope='observed uses only (planned uses need the runtime adapter)')


def _discardable(s, rels, sources_alive, born, task_end):
    """(discardable, basis): only when the trace shows by rule that the content is no longer needed."""
    if s['deleted_ns']:
        return True, 'deleted by its backend'
    if rels and all(r == 'COPY_OF' for r in rels.values()) and sources_alive:
        return True, 'copy of a live source'
    # states with one taxonomy state only: a mix holds other content too
    if s.get('taxonomy_state') == 'Execution' and born is not None and born in task_end \
            and s['last_ns'] <= task_end[born] and not s['reuse']['reads_later_tasks']:
        return True, 'task-scoped (Execution) and its task ended'
    return False, 'no rule allows discarding (not used later is not enough)'


def _reconstructability(s, rels, sources_alive):
    """(reconstructability, deterministic, basis) of the state's current content."""
    kinds = set(rels.values())
    if kinds and kinds <= set(EXACT_DERIVED) and sources_alive:
        return 'possible', True, 'deterministic copy/split of a live source'
    if s['object'] in FULLY_COMPOSED and sources_alive:
        return 'possible', True, 'reassembled from the states it contains'
    if s['object'] == 'runner.llm_completion':
        return 'impossible', False, 'LLM output of an earlier call; its exact text cannot be regenerated'
    if s['object'] == 'env.observation':
        return 'impossible', False, 'page text of an environment that has moved on'
    if kinds & set(LLM_DERIVED) and sources_alive:
        return 'possible', False, 'LLM re-extraction from live sources; same text not guaranteed'
    if kinds:
        return 'unknown', None, 'sources not all traced or not alive'
    if s.get('volatile_frac'):
        return 'impossible', None, 'original record holding observed external values'
    return 'unknown', None, 'original record; no traced source'


def _write_cost(writer, nodes, kids, written):
    """Seconds and LLM tokens of the action that wrote the current content. One write action
    (e.g. a Mem0 add) can write many states: its time and the tokens of the LLM calls under it
    are shared equally among them."""
    wn = nodes.get(writer) or {}
    n_out = max(1, len(written.get(writer, ())))
    tokens = _llm_tokens_under(nodes, kids, writer)
    return dict(seconds=round((wn['t1'] - wn['t0']) / NS_PER_S / n_out, 3) if wn else None,
                tokens=round(tokens / n_out) if tokens else None, action=writer, shared_by=n_out)


def _state_hints(states, edges, deriv, creator, nodes, task_end, t_end):
    kids = defaultdict(list)
    for n in nodes.values():
        if n.get('parent') in nodes:
            kids[n['parent']].append(n)
    written = defaultdict(set)
    for e in edges:
        if e['access'] in ('CREATE', 'UPDATE'):
            written[e['action_id']].add(e['state_id'])
    per_state = defaultdict(list)
    for e in edges:
        per_state[e['state_id']].append(e)
    includers = defaultdict(set)            # source -> states that CONTAIN / copy it
    for tgt, d in deriv.items():
        for src, rel in d.items():
            if rel in INCLUDED_BY:
                includers[src].add(tgt)
    for sid, s in states.items():
        es = per_state[sid]
        tasks = [_task(nodes, e) for e in es]
        born = tasks[0] if tasks else None
        s['state_handle'] = sid
        s['kind'] = s['object']
        s['reuse'] = _reuse(s, sid, es, tasks, includers, per_state, nodes, t_end)
        s['sharing'] = _sharing(es, tasks, nodes)
        rels = deriv.get(sid) or {}
        sources_alive = all(states.get(x, {}).get('deleted_ns') is None for x in rels)
        s['discardable'], s['discardable_basis'] = _discardable(s, rels, sources_alive, born, task_end)
        reconstruct = _reconstructability(s, rels, sources_alive)
        s['reconstructability'], s['reconstruction_deterministic'], s['reconstruction_basis'] = reconstruct
        # write_cost: what the action that wrote the content took (always). reconstruction_cost:
        # the same, only where rebuilding is possible (for an original it is not a rebuild cost:
        # e.g. a chunk's write action is the memory.http call that also ran the backend)
        writer = next((e['action_id'] for e in reversed(es) if e['access'] in ('CREATE', 'UPDATE')), creator.get(sid))
        cost = _write_cost(writer, nodes, kids, written)
        s['write_cost'] = cost
        s['reconstruction_cost'] = cost if reconstruct[0] == 'possible' else None


def hint_fields(events, nodes, edges, states, deriv, creator, roles=None):
    """Fill the observed hint fields of actions, edges and states in place (module doc)."""
    task_end, t_end = _assign_agents_and_tasks(events, nodes)
    _edge_patterns(edges, nodes)
    _search_selectivity(edges, nodes)
    _state_hints(states, edges, deriv, creator, nodes, task_end, t_end)
    criticality(nodes, edges, states, deriv, roles or {})


# ---------------------------------------------------------------- criticality

def _on_agent_path(nodes, roles, aid):
    """True when the action's parent chain reaches the runner (the agent loop waits for it)."""
    n, seen = nodes.get(aid), set()
    while n is not None and n['id'] not in seen:
        seen.add(n['id'])
        if roles.get(n.get('pid')) == 'runner':
            return True
        n = nodes.get(n.get('parent'))
    return False


def _feeding_agent(states, deriv):
    """(direct, derived): states in an agent prompt (prompts and what they CONTAIN or copy,
    transitively), and the other states those were derived from."""
    direct = {sid for sid, s in states.items() if s['object'] == 'runner.llm_prompt'}
    stack = list(direct)
    while stack:
        for src, rel in (deriv.get(stack.pop()) or {}).items():
            if rel in INCLUDED_BY and src not in direct:
                direct.add(src)
                stack.append(src)
    derived, stack = set(), list(direct)
    while stack:
        for src in (deriv.get(stack.pop()) or {}):
            if src not in direct and src not in derived:
                derived.add(src)
                stack.append(src)
    return direct, derived


def criticality(nodes, edges, states, deriv, roles):
    """priority/criticality, observed. An action is on the agent's critical path when its
    parent chain reaches the runner (the agent loop waits for it; MemoryArena's loop is
    synchronous); a server action with no such link ran in the background.
      blocking_s      on-path wall time of the actions that touched the state, shared among
                      the states each action touched (cost_s restricted to the path)
      on_path_reads   READs by on-path actions
      feeds_agent     direct: the state is in an agent prompt (it is one, or a prompt CONTAINS
                      it, also through a memory context); derived: a state derived from it does;
                      none
      level           high = feeds the agent directly (every agent prompt is read on the path);
                      medium = feeds it only through derived states, or is read on the path;
                      low = neither
    A completion feeds the next prompt as an assistant message; that link is recorded live
    (state_access: prompt CONTAINS completion) and missing in runs made before it.
    """
    on_path = {e['action_id']: _on_agent_path(nodes, roles, e['action_id']) for e in edges}
    touched = defaultdict(set)
    for e in edges:
        touched[e['action_id']].add(e['state_id'])
    blocking, reads = defaultdict(float), Counter()
    for aid, sids in touched.items():
        n = nodes.get(aid)
        if n and on_path.get(aid):
            for sid in sids:
                blocking[sid] += (n['t1'] - n['t0']) / NS_PER_S / len(sids)
    for e in edges:
        if e['access'] == 'READ' and on_path.get(e['action_id']):
            reads[e['state_id']] += 1
    direct, derived = _feeding_agent(states, deriv)
    for sid, s in states.items():
        feeds = 'direct' if sid in direct else 'derived' if sid in derived else 'none'
        r = reads.get(sid, 0)
        level = 'high' if feeds == 'direct' else 'medium' if (r or feeds == 'derived') else 'low'
        s['criticality'] = dict(level=level, blocking_s=round(blocking.get(sid, 0.0), 3),
                                on_path_reads=r, feeds_agent=feeds)
