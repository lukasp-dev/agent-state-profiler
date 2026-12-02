"""Action–State graph from state_access events, for every backend, with state taxonomy states.

    python -m agent_state_profiler.analysis.state_graph <run dir> [--taxonomy configs/taxonomy/kind_taxonomy_states.json]

Writes <run dir>/state_graph.json and prints per-object (and per taxonomy state) statistics.

Nodes
  action  every traced action that touched a state (operation, process, start, duration)
  state   every state_id: object kind, backend, location, taxonomy state, first / last access,
          deletion time, sizes over time, access counts
Edges
  action -> state with access (CREATE / READ / UPDATE / DELETE), time, size.
  When an action and one of its descendants record the same (state, access), only the
  descendant's edge is kept (the innermost action that did it).

Derivations (state -> states it was made from): state_derive events from the hooks
(COPY_OF, EXTRACTED_FROM, SUMMARY_OF, CONTAINS), plus two rules applied here:
  SPLIT_OF   a server-side input piece with no CREATE is a piece of the chunk that the
             runner's enclosing memory.http call created.
  CONTAINS   a memory context the runner received contains the states that memory-server
             actions READ while serving that request.

Taxonomy states are per state, by content (labels in taxonomy_by_state, from the labeling step), never by
backend. A COPY_OF state shares its source's label (same content). Composite states (prompts,
memory contexts) get a taxonomy state mix: the taxonomy states of what they CONTAIN, weighted by bytes.
The objects map is only for kinds whose taxonomy state is fixed by definition. Taxonomy states come from a mapping file: {"object kind": "Taxonomy state"}, the user's taxonomy
(Semantic / Episodic / Procedural / Execution / Persona / Environment). Unmapped objects
get taxonomy state null and are listed, so the table can be completed. A value "by_content" marks
objects whose kind is mixed (e.g. mem0.memory); they stay unlabeled here (null) until
a taxonomy labeler fills `taxonomy_by_state` in the mapping file.

Hint fields (docs: adapter design, 2026-12-01). The graph carries the fields the adapter
will hand to the OS. Offline, each one is the value OBSERVED in the trace (an oracle for the
hint, to see what a hint would have said and how well cheap signals predict it):
  action  agent_id (session of the root action; memory/env server actions act for it),
          task_id (episode step, inherited from the parent chain), status (ok / error)
  state   state_handle, kind, reuse (oracle for expected_reuse_timing: next-access gaps,
          uses after the first access - later READs and inclusion into a later prompt or
          memory context - in the creating task vs later tasks, idle time after the last use),
          discardable (+ basis), reconstructability (possible / impossible / unknown, + basis,
          deterministic), reconstruction_cost (seconds / tokens of the action that wrote the
          current content, shared among the states it wrote; null unless possible), write_cost, sharing (distinct actions, agents, tasks, processes)
  edge    relation_id, action_id, state_handle, access, scope (whole: every traced access
          moves the whole unit), phase (completed: an offline trace has no planned or
          in-progress uses), access_pattern
          criticality (priority: level high / medium / low from on-path reads and whether the
          state reaches an agent prompt; blocking_s; see criticality())
  relation  relation_id, source_state, target_state, relation_type (from derived_from)
Rules are in hint_fields(); "unknown" where the trace cannot tell.

Statistics per object kind and per taxonomy state
  states, accesses by type, lifetime (first CREATE or first access -> DELETE or last
  access), reads per state, reuse interval (time between consecutive accesses of one
  state), size (bytes / tokens), and cost: wall time of the actions that touched the
  states, split equally among the states an action touched (so totals add up per action).
"""
import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from agent_state_profiler.analysis.critical_path import _t, build, load, roles_of
from agent_state_profiler.paths import REPO_ROOT

ACCESSES = ('CREATE', 'READ', 'UPDATE', 'DELETE')


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * q))] if xs else None


EXTERNAL = set()


def load_taxonomy_config(path):
    if not path or not Path(path).exists():
        return {}, {}
    d = json.loads(Path(path).read_text())
    EXTERNAL.clear()
    EXTERNAL.update(d.get('external_objects', []))
    return {k: v for k, v in d.get('objects', {}).items()}, d.get('taxonomy_by_state', {})


def segment_view(run, sha=None):
    """Logical segments (offline_labeler.py): per-state taxonomy state mix by bytes, duplication per taxonomy state."""
    up, lp = run / 'state_units.json', run / 'state_labels.jsonl'
    if not up.exists() or not lp.exists():
        return None, None
    units = json.loads(up.read_text())
    from agent_state_profiler.taxonomy.offline_labeler import label_of, load_prompt
    sha = sha or load_prompt()[2]
    labels, volatile = {}, set()
    for line in lp.open():
        r = json.loads(line)
        if r.get('prompt_sha') == sha:
            labels[r['seg_id']] = label_of(r)
            if r.get('volatile'):
                volatile.add(r['seg_id'])
    mixes, copies, uniq_bytes, copy_bytes, vol_bytes = {}, Counter(), {}, Counter(), {}
    for sid, parts in units.items():
        tot = defaultdict(float)
        for seg, b in parts:
            c = labels.get(seg, 'unlabeled')
            tot[c] += b
            copies[c] += 1
            copy_bytes[c] += b
            uniq_bytes.setdefault(seg, (c, b))
            if seg in volatile:
                vol_bytes[sid] = vol_bytes.get(sid, 0) + b
        t = sum(tot.values())
        if t:
            mixes[sid] = {k: round(v / t, 3) for k, v in tot.items()}
            if vol_bytes.get(sid):
                mixes[sid]['volatile_frac'] = round(vol_bytes[sid] / t, 3)
    uniq = Counter(c for c, _ in uniq_bytes.values())
    uniq_vol = Counter(c for seg, (c, _) in uniq_bytes.items() if seg in volatile)
    ub = Counter()
    for c, b in uniq_bytes.values():
        ub[c] += b
    dup = {c: dict(unique_segments=uniq[c], volatile_segments=uniq_vol[c], copies=copies[c],
                   dup_factor=round(copies[c] / uniq[c], 2),
                   unique_bytes=ub[c], copy_bytes=copy_bytes[c]) for c in uniq}
    return mixes, dup


LLM_DERIVED = ('EXTRACTED_FROM', 'SUMMARY_OF')     # an LLM wrote it: re-running gives other text
EXACT_DERIVED = ('COPY_OF', 'SPLIT_OF')            # deterministic from the source
FULLY_COMPOSED = {'runner.memory_context'}         # a composite made only of the states it CONTAINS
SEARCH_OPS = ('mem0.search', 'memory.retrieval')   # read k records out of a store


def _pattern(op, access, obj):
    """access_pattern of one edge, by rule. The traced unit is always moved whole (scope
    'whole'); a record read by a search is picked from its store by similarity, so it is a
    non-sequential access to the store (the action's selectivity gives k of N)."""
    if access == 'READ' and op.startswith(SEARCH_OPS):
        return 'non-sequential'
    if access in ('CREATE', 'UPDATE', 'READ'):
        return 'sequential'
    return 'unknown'


def hint_fields(events, nodes, edges, states, deriv, creator, roles=None):
    # ---- action: agent_id, task_id (inherited along the parent chain)
    def up(n, key):
        seen = set()
        while n is not None and n['id'] not in seen:
            seen.add(n['id'])
            # 'session' is trace.SESSION's default in processes without ASP_SESSION_ID (the
            # memory / env servers): not a session, keep going up to the caller's
            if n.get(key) is not None and not (key == 'session' and n[key] in ('', 'session')):
                return n[key]
            n = nodes.get(n.get('parent'))
        return None
    # runners that only mark task ends (physics: one episode_end per subtask): an action
    # without a step belongs to the task after the last end before it
    import bisect
    ends = sorted(_t(e) for e in events if e['kind'] in ('episode_end', 'episode_error'))
    marks_only = not any(e['kind'] == 'episode_start' for e in events)
    for n in nodes.values():
        if n.get('kind') == 'action':
            n['task_id'] = up(n, 'step')
            if n['task_id'] is None and marks_only and ends:
                n['task_id'] = bisect.bisect_left(ends, n['t0']) + 1
            n['agent_id'] = up(n, 'session')
    # task windows: episode_start .. next episode_start / session end
    eps = sorted((_t(e), e.get('step')) for e in events if e['kind'] == 'episode_start')
    t_end = max(_t(e) for e in events)
    task_end = {step: (eps[i + 1][0] if i + 1 < len(eps) else t_end) for i, (_, step) in enumerate(eps)}
    if marks_only:
        task_end = {i + 1: t for i, t in enumerate(ends)}
    # ---- edges
    live = 0
    for e in edges:
        n = nodes.get(e['action_id'], {})
        e['_scope'] = 'whole'
        # a hook that knows the access (a catalog search) says so; otherwise the rule by op
        e['_pattern'] = e.get('pattern') or _pattern(n.get('op') or '', e['access'], e['object'])
    # search selectivity: records read / records of that store alive at the time
    store_live = defaultdict(int)
    by_action_reads = defaultdict(int)
    ordered = sorted(edges, key=_t)
    snapshot = {}
    for e in ordered:
        if e['object'] == 'mem0.memory':
            if e['access'] == 'CREATE':
                store_live['mem0'] += 1
            elif e['access'] == 'DELETE':
                store_live['mem0'] -= 1
            elif e['access'] == 'READ' and (nodes.get(e['action_id'], {}).get('op') or '').startswith(SEARCH_OPS):
                by_action_reads[e['action_id']] += 1
                snapshot.setdefault(e['action_id'], store_live['mem0'])
    for aid, k in by_action_reads.items():
        nodes[aid]['selectivity'] = dict(store='mem0.memory', read=k, live=snapshot[aid],
                                         fraction=round(k / snapshot[aid], 3) if snapshot[aid] else None)
    # ---- states
    kids = defaultdict(list)
    for n in nodes.values():
        if n.get('parent') in nodes:
            kids[n['parent']].append(n)

    def llm_tokens(aid):
        tot, stack = 0, [aid]
        while stack:
            for c in kids.get(stack.pop(), ()):
                tot += ((c.get('usage') or {}).get('total_tokens') or 0)
                stack.append(c['id'])
        return tot + (((nodes.get(aid) or {}).get('usage') or {}).get('total_tokens') or 0)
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
            if rel in ('CONTAINS', 'COPY_OF'):
                includers[src].add(tgt)
    for sid, s in states.items():
        es = per_state[sid]
        tasks = [nodes.get(e['action_id'], {}).get('task_id') for e in es]
        born = tasks[0] if tasks else None
        # reuse = uses after the first access: later READs, and inclusion into a state made
        # later (a prompt or memory context that CONTAINS it, a copy)
        reads = [(e, t) for e, t in list(zip(es, tasks))[1:] if e['access'] == 'READ']
        for tgt in includers.get(sid, ()):
            te = per_state.get(tgt)
            if te and _t(te[0]) > _t(es[0]):
                reads.append((te[0], nodes.get(te[0]['action_id'], {}).get('task_id')))
        s['state_handle'] = sid
        s['kind'] = s['object']
        s['reuse'] = dict(
            next_access_gaps_s=s['reuse_s'],
            reads_same_task=sum(1 for _, t in reads if t == born),
            reads_later_tasks=sum(1 for _, t in reads if t is not None and born is not None and t != born),
            last_use_ns=s['last_ns'],
            idle_after_last_use_s=round((t_end - s['last_ns']) / 1e9, 3))
        s['sharing'] = dict(
            actions=len({e['action_id'] for e in es}),
            agents=len({nodes.get(e['action_id'], {}).get('agent_id') for e in es} - {None}),
            tasks=len(set(tasks) - {None}),
            processes=len({nodes.get(e['action_id'], {}).get('pid') for e in es} - {None}),
            scope='observed uses only (planned uses need the runtime adapter)')
        # discardable: only when the trace shows the content is no longer needed by rule
        rels = deriv.get(sid) or {}
        src_alive = all(states.get(x, {}).get('deleted_ns') is None for x in rels)
        taxonomy_state = s.get('taxonomy_state')   # states with one taxonomy state only: a mix holds other content too
        if s['deleted_ns']:
            disc = (True, 'deleted by its backend')
        elif rels and all(r == 'COPY_OF' for r in rels.values()) and src_alive:
            disc = (True, 'copy of a live source')
        elif taxonomy_state == 'Execution' and born is not None and born in task_end and s['last_ns'] <= task_end[born] \
                and not s['reuse']['reads_later_tasks']:
            disc = (True, 'task-scoped (Execution) and its task ended')
        else:
            disc = (False, 'no rule allows discarding (not used later is not enough)')
        s['discardable'], s['discardable_basis'] = disc
        # reconstructability / cost: the action that wrote the current content
        writer = next((e['action_id'] for e in reversed(es) if e['access'] in ('CREATE', 'UPDATE')), creator.get(sid))
        wn = nodes.get(writer) or {}
        # one write action (e.g. a Mem0 add) can write many states: its time and the tokens
        # of the LLM calls under it are shared equally among them
        n_out = max(1, len(written.get(writer, ())))
        tok = llm_tokens(writer)
        cost = dict(seconds=round((wn['t1'] - wn['t0']) / 1e9 / n_out, 3) if wn else None,
                    tokens=round(tok / n_out) if tok else None, action=writer, shared_by=n_out)
        kinds = set(rels.values())
        if kinds and kinds <= set(EXACT_DERIVED) and src_alive:
            rc = ('possible', True, 'deterministic copy/split of a live source')
        elif s['object'] in FULLY_COMPOSED and src_alive:
            rc = ('possible', True, 'reassembled from the states it contains')
        elif s['object'] == 'runner.llm_completion':
            rc = ('impossible', False, 'LLM output of an earlier call; its exact text cannot be regenerated')
        elif s['object'] == 'env.observation':
            rc = ('impossible', False, 'page text of an environment that has moved on')
        elif kinds & set(LLM_DERIVED) and src_alive:
            rc = ('possible', False, 'LLM re-extraction from live sources; same text not guaranteed')
        elif kinds:
            rc = ('unknown', None, 'sources not all traced or not alive')
        elif s.get('volatile_frac'):
            rc = ('impossible', None, 'original record holding observed external values')
        else:
            rc = ('unknown', None, 'original record; no traced source')
        s['reconstructability'], s['reconstruction_deterministic'], s['reconstruction_basis'] = rc
        # write_cost: what the action that wrote the content took (always). reconstruction_cost:
        # the same, only where rebuilding is possible (for an original it is not a rebuild cost:
        # e.g. a chunk's write action is the memory.http call that also ran the backend)
        s['write_cost'] = cost
        s['reconstruction_cost'] = cost if rc[0] == 'possible' else None
    criticality(nodes, edges, states, deriv, roles or {})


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
    def on_path(aid):
        n, seen = nodes.get(aid), set()
        while n is not None and n['id'] not in seen:
            seen.add(n['id'])
            if roles.get(n.get('pid')) == 'runner':
                return True
            n = nodes.get(n.get('parent'))
        return False
    path = {e['action_id']: on_path(e['action_id']) for e in edges}
    touched = defaultdict(set)
    for e in edges:
        touched[e['action_id']].add(e['state_id'])
    block, reads = defaultdict(float), Counter()
    for aid, sids in touched.items():
        n = nodes.get(aid)
        if n and path.get(aid):
            for sid in sids:
                block[sid] += (n['t1'] - n['t0']) / 1e9 / len(sids)
    for e in edges:
        if e['access'] == 'READ' and path.get(e['action_id']):
            reads[e['state_id']] += 1
    # direct: prompts and everything they CONTAIN (transitively); derived: sources of those
    direct = {sid for sid, s in states.items() if s['object'] == 'runner.llm_prompt'}
    stack = list(direct)
    while stack:
        for src, rel in (deriv.get(stack.pop()) or {}).items():
            if rel in ('CONTAINS', 'COPY_OF') and src not in direct:
                direct.add(src)
                stack.append(src)
    derived, stack = set(), list(direct)
    while stack:
        for src in (deriv.get(stack.pop()) or {}):
            if src not in direct and src not in derived:
                derived.add(src)
                stack.append(src)
    for sid, s in states.items():
        feeds = 'direct' if sid in direct else 'derived' if sid in derived else 'none'
        r = reads.get(sid, 0)
        level = 'high' if feeds == 'direct' else 'medium' if (r or feeds == 'derived') else 'low'
        s['criticality'] = dict(level=level, blocking_s=round(block.get(sid, 0.0), 3),
                                on_path_reads=r, feeds_agent=feeds)


def analyse(run, taxonomy_path, label_sha=None):
    events = load(run)
    nodes, kids, roles = build(events)
    kind_taxonomy, state_taxonomy = load_taxonomy_config(taxonomy_path)
    acc = [e for e in events if e['kind'] == 'state_access']
    derives = [e for e in events if e['kind'] == 'state_derive']
    if not acc:
        raise SystemExit('no state_access events in trace-*.jsonl (run with the state hooks)')

    def ancestors(aid):
        out, cur = set(), nodes.get(aid)
        while cur is not None and cur.get('parent') in nodes:
            out.add(cur['parent'])
            cur = nodes[cur['parent']]
        return out

    # innermost action per (state, access): drop an edge whose action is an ancestor of another's
    by_key = defaultdict(list)
    for e in acc:
        by_key[(e['state_id'], e['access'])].append(e)
    edges = []
    for key, es in by_key.items():
        anc = defaultdict(set)
        for e in es:
            anc[e['action_id']] = ancestors(e['action_id'])
        covered = set().union(*anc.values()) if anc else set()
        edges += [e for e in es if e['action_id'] not in covered]
    edges.sort(key=_t)

    states = {}
    for e in edges:
        s = states.setdefault(e['state_id'], dict(
            id=e['state_id'], object=e['object'], backend=e['backend'], location=e['location'],
            native_type=e.get('native_type'),
            first_ns=_t(e), last_ns=_t(e), deleted_ns=None, created_ns=None, accesses=Counter(),
            times=[], sizes=[], preview=e.get('preview')))
        s['last_ns'] = _t(e)
        s['accesses'][e['access']] += 1
        s['times'].append(_t(e))
        if e.get('size'):
            s['sizes'].append(e['size'])
        if e['access'] == 'CREATE' and s['created_ns'] is None:
            s['created_ns'] = _t(e)
            s['object'], s['backend'], s['location'] = e['object'], e['backend'], e['location']  # creator's view
        if e['access'] == 'DELETE':
            s['deleted_ns'] = _t(e)
        if not s['preview'] and e.get('preview'):
            s['preview'] = e['preview']
    # ---- derivations
    deriv = defaultdict(dict)       # state -> {source: relation}
    for e in derives:
        for src in e['sources']:
            deriv[e['state_id']][src] = e['relation']
    creator = {}                    # state -> action that created it
    for e in edges:
        if e['access'] == 'CREATE':
            creator.setdefault(e['state_id'], e['action_id'])

    def descendants(aid):
        out, stack = set(), [aid]
        while stack:
            for c in kids.get(stack.pop(), ()):
                out.add(c['id'])
                stack.append(c['id'])
        return out
    created_by_action = defaultdict(list)
    for sid, aid in creator.items():
        created_by_action[aid].append(sid)
    reads_by_action = defaultdict(set)
    for e in edges:
        if e['access'] == 'READ':
            reads_by_action[e['action_id']].add(e['state_id'])
    for sid, s in states.items():
        if s['object'] == 'memory.input_piece' and sid not in creator:
            # find the runner chunk created by an ancestor memory.http of the reading action
            for e in edges:
                if e['state_id'] == sid and e['access'] == 'READ':
                    for anc in ancestors(e['action_id']):
                        for c in created_by_action.get(anc, ()):
                            if states.get(c, {}).get('object') == 'runner.memory_chunk':
                                deriv[sid][c] = 'SPLIT_OF'
                    break
        if s['object'] == 'runner.memory_context' and sid in creator:
            for d in descendants(creator[sid]):
                for r in reads_by_action.get(d, ()):
                    if states.get(r, {}).get('object') != 'memory.input_piece':
                        deriv[sid].setdefault(r, 'CONTAINS')
    # ---- taxonomy states: per-state labels, shared over COPY_OF, fixed-by-definition kinds, mixes
    def own_taxonomy_state(sid, seen=()):
        c = state_taxonomy.get(sid)
        if c is None:
            c = kind_taxonomy.get(states[sid]['object']) if sid in states else None
            c = None if c in ('by_content', 'composite') else c
        if c is None:
            for src, rel in deriv.get(sid, {}).items():
                if rel == 'COPY_OF' and src not in seen:
                    c = own_taxonomy_state(src, seen + (sid,))
                    if c:
                        break
        return c

    def mix(sid, seen=()):
        out = defaultdict(float)
        for src, rel in deriv.get(sid, {}).items():
            if rel != 'CONTAINS' or src in seen or src not in states:
                continue
            w = states[src].get('bytes') or 1
            c = own_taxonomy_state(src)
            if c:
                out[c] += w
            else:
                sub = mix(src, seen + (sid,))
                for k, v in (sub or {'unlabeled': 1}).items():
                    out[k] += v * w
        tot = sum(out.values())
        return {k: round(v / tot, 3) for k, v in out.items()} if tot else None

    seg_mix, seg_dup = segment_view(run, label_sha)
    # a state labeled through its segments: one taxonomy state if they agree, else a mix
    for sid, m in (seg_mix or {}).items():
        if sid in states:
            if 'volatile_frac' in m:
                states[sid]['volatile_frac'] = m['volatile_frac']
            m = {k: v for k, v in m.items() if k != 'volatile_frac'}
            if sid in state_taxonomy:
                continue
            if len(m) == 1 and 'unlabeled' not in m:
                state_taxonomy[sid] = next(iter(m))
            else:
                states[sid]['segment_mix'] = m
    for s in states.values():
        s['bytes'] = max((z.get('bytes') or 0 for z in s['sizes']), default=None)
    for sid, s in states.items():
        s['location'] = 'external' if s['object'] in EXTERNAL else 'internal'
        s['taxonomy_state'] = own_taxonomy_state(sid)
        s['derived_from'] = deriv.get(sid) or None
        if s['taxonomy_state'] is None and s.get('segment_mix'):
            s['taxonomy_mix'] = s['segment_mix']
        elif s['taxonomy_state'] is None and any(r == 'CONTAINS' for r in (deriv.get(sid) or {}).values()):
            s['taxonomy_mix'] = mix(sid)
    for s in states.values():
        start = s['created_ns'] or s['first_ns']
        end = s['deleted_ns'] or s['last_ns']
        s['lifetime_s'] = (end - start) / 1e9
        s['reuse_s'] = [(b - a) / 1e9 for a, b in zip(s['times'], s['times'][1:])]
        s['tokens'] = max((z.get('tokens') or 0 for z in s['sizes']), default=None) or None

    # cost: action duration split equally over the states it touched
    touched = defaultdict(set)
    for e in edges:
        touched[e['action_id']].add(e['state_id'])
    cost = defaultdict(float)
    for aid, sids in touched.items():
        n = nodes.get(aid)
        if n:
            for sid in sids:
                cost[sid] += (n['t1'] - n['t0']) / 1e9 / len(sids)
    for sid, s in states.items():
        s['cost_s'] = cost.get(sid, 0.0)

    hint_fields(events, nodes, edges, states, deriv, creator, roles)

    def stats(group):
        ss = list(group)
        lt = [s['lifetime_s'] for s in ss]
        reuse = [r for s in ss for r in s['reuse_s']]
        reads = [s['accesses'].get('READ', 0) for s in ss]
        b = [s['bytes'] for s in ss if s['bytes']]
        tok = [s['tokens'] for s in ss if s['tokens']]
        tot = Counter()
        for s in ss:
            tot.update(s['accesses'])
        return dict(states=len(ss), accesses={k: tot[k] for k in ACCESSES if tot[k]},
                    deleted=sum(1 for s in ss if s['deleted_ns']),
                    never_read=sum(1 for s in ss if not s['accesses'].get('READ')),
                    lifetime_s=dict(p50=pct(lt, .5), p90=pct(lt, .9), max=max(lt)),
                    reads_per_state=dict(mean=round(statistics.mean(reads), 2), max=max(reads)),
                    reuse_interval_s=dict(p50=pct(reuse, .5), p90=pct(reuse, .9)) if reuse else None,
                    bytes=dict(total=sum(b), p50=pct(b, .5), max=max(b)) if b else None,
                    tokens=dict(total=sum(tok), p50=pct(tok, .5)) if tok else None,
                    cost_s=round(sum(s['cost_s'] for s in ss), 3))

    by_obj, by_cls, by_loc = defaultdict(list), defaultdict(list), defaultdict(list)
    for s in states.values():
        by_obj[s['object']].append(s)
        c = s['taxonomy_state'] or ('composite' if s.get('taxonomy_mix') else 'unlabeled')
        by_cls[c].append(s)
        by_loc[f"{c}/{s['location']}"].append(s)
    unmapped = sorted({s['object'] for s in states.values() if s['object'] not in kind_taxonomy})
    by_content = sorted({o for o, c in kind_taxonomy.items() if c == 'by_content'} & set(by_obj))
    action_nodes = {}
    for aid in touched:
        n = nodes.get(aid)
        if n:
            action_nodes[aid] = dict(id=aid, action_id=aid, agent_id=n.get('agent_id'), task_id=n.get('task_id'),
                                     status='error' if n.get('error') else 'ok',
                                     op=n['op'], role=roles.get(n['pid']), pid=n['pid'],
                                     start_ns=n['t0'], dur_s=(n['t1'] - n['t0']) / 1e9,
                                     **({'selectivity': n['selectivity']} if n.get('selectivity') else {}))
    for s in states.values():
        s['accesses'] = dict(s['accesses'])
        s.pop('times')
    return dict(
        run=str(run), taxonomy_file=str(taxonomy_path) if taxonomy_path else None,
        objects={o: dict(taxonomy_state=kind_taxonomy.get(o), backend=ss[0]['backend'], **stats(ss)) for o, ss in by_obj.items()},
        taxonomy_states={c: stats(ss) for c, ss in by_cls.items()},
        taxonomy_states_by_location={k: stats(ss) for k, ss in by_loc.items()},
        unmapped_objects=unmapped, by_content_objects=by_content,
        segments_by_taxonomy_state=seg_dup,
        unlabeled_states=sum(1 for s in states.values() if s['taxonomy_state'] is None and not s.get('taxonomy_mix')),
        derivations=Counter(r for d in deriv.values() for r in d.values()),
        graph=dict(actions=list(action_nodes.values()), states=list(states.values()),
                   edges=[dict(relation_id=f'E{i}', action_id=e['action_id'], state_handle=e['state_id'],
                               access=e['access'], t_ns=_t(e), size=e.get('size'),
                               scope=e['_scope'], phase='completed', access_pattern=e['_pattern'])
                          for i, e in enumerate(edges)],
                   relations=[dict(relation_id=f'R{i}', source_state=src, target_state=tgt, relation_type=rel)
                              for i, (tgt, src, rel) in enumerate((t, s_, r) for t, d in sorted(deriv.items())
                                                                  for s_, r in d.items())]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('--taxonomy', type=Path,
                    default=REPO_ROOT / 'configs' / 'taxonomy' / 'kind_taxonomy_states.json')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--label-sha', help='use labels of this prompt version (default: the current prompt)')
    a = ap.parse_args()
    out = analyse(a.run, a.taxonomy, a.label_sha)
    dest = a.out or a.run / 'state_graph.json'
    dest.write_text(json.dumps(out, indent=2, default=str))
    g = out['graph']
    print(f"{len(g['actions'])} actions, {len(g['states'])} states, {len(g['edges'])} edges; "
          f"derivations {dict(out['derivations'])}; unlabeled states {out['unlabeled_states']}")
    hdr = f"{'object':<30}{'taxonomy state':<16}{'states':>7}{'C/R/U/D':>16}{'life p50 s':>11}{'reads':>7}{'reuse p50':>10}{'bytes':>11}{'cost s':>8}"
    print(hdr)
    for o, d in sorted(out['objects'].items(), key=lambda kv: -kv[1]['cost_s']):
        a_ = d['accesses']
        crud = '/'.join(str(a_.get(k, 0)) for k in ACCESSES)
        print(f"{o:<30}{str(d['taxonomy_state'] or '-'):<16}{d['states']:>7}{crud:>16}{d['lifetime_s']['p50']:>11.1f}"
              f"{d['reads_per_state']['mean']:>7}{(d['reuse_interval_s'] or {}).get('p50') or 0:>10.1f}"
              f"{(d['bytes'] or {}).get('total', 0):>11}{d['cost_s']:>8.1f}")
    print('\nper taxonomy state:')
    for c, d in sorted(out['taxonomy_states'].items()):
        print(f"  {c:<14} states {d['states']:>6}  lifetime p50 {d['lifetime_s']['p50']:.1f}s  "
              f"reads/state {d['reads_per_state']['mean']}  bytes {(d['bytes'] or {}).get('total', 0)}  cost {d['cost_s']:.1f}s")
    if out.get('segments_by_taxonomy_state'):
        print('\nlogical segments per taxonomy state (offline_labeler.py): unique (volatile) / physical copies / duplication / unique KB / copy KB')
        for c, d in sorted(out['segments_by_taxonomy_state'].items(), key=lambda kv: -kv[1]['copy_bytes']):
            print(f"  {c:<12}{d['unique_segments']:>6} ({d['volatile_segments']:>4}){d['copies']:>8}{d['dup_factor']:>8}"
                  f"{d['unique_bytes'] / 1e3:>10.1f}{d['copy_bytes'] / 1e3:>10.1f}")
    if out['unmapped_objects']:
        print('\nobjects with no taxonomy state in the mapping file:', ', '.join(out['unmapped_objects']))
    if out['by_content_objects']:
        print('objects marked by_content (need per-state taxonomy labeling):', ', '.join(out['by_content_objects']))
    print('->', dest)


if __name__ == '__main__':
    main()
