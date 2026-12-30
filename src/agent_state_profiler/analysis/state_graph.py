"""Action–State graph from state_access events, for every backend, with the taxonomy state of each state.

    python -m agent_state_profiler.analysis.state_graph <run dir> [--taxonomy configs/taxonomy/kind_taxonomy_states.json]
                                                        [--out FILE] [--label-sha SHA]

Writes <run dir>/state_graph.json and prints per-object (and per taxonomy state) statistics.
views/site.py --build runs it for every run with a trace; views/graph_view.py draws the result
and adapter/replay.py scores the adapter's hints against it.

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

Taxonomy states (state_taxonomy.py) are per state, by content (labels in taxonomy_by_state,
from the labeling step), never by backend. A COPY_OF state shares its source's label (same
content). Composite states (prompts, memory contexts) get a taxonomy state mix: the taxonomy
states of what they CONTAIN, weighted by bytes. The mapping file's 'objects' map is only for
kinds whose taxonomy state is fixed by definition ({"object kind": "Taxonomy state"}, the
user's taxonomy: Semantic / Episodic / Procedural / Execution / Persona / Environment).
Unmapped objects get taxonomy state null and are listed, so the table can be completed. A value
"by_content" marks objects whose kind is mixed (e.g. mem0.memory); they stay unlabeled here
(null) until a taxonomy labeler fills `taxonomy_by_state` in the mapping file.

Hint fields (state_hints.py; docs: adapter design, 2026-12-01). The graph carries the fields
the adapter will hand to the OS. Offline, each one is the value OBSERVED in the trace (an
oracle for the hint, to see what a hint would have said and how well cheap signals predict it):
  action  agent_id (session of the root action; memory/env server actions act for it),
          task_id (episode step, inherited from the parent chain), status (ok / error)
  state   state_handle, kind, reuse (oracle for expected_reuse_timing: next-access gaps,
          uses after the first access - later READs and inclusion into a later prompt or
          memory context - in the creating task vs later tasks, idle time after the last use),
          discardable (+ basis), reconstructability (possible / impossible / unknown, + basis,
          deterministic), reconstruction_cost (seconds / tokens of the action that wrote the
          current content, shared among the states it wrote; null unless possible), write_cost,
          sharing (distinct actions, agents, tasks, processes)
  edge    relation_id, action_id, state_handle, access, scope (whole: every traced access
          moves the whole unit), phase (completed: an offline trace has no planned or
          in-progress uses), access_pattern
          criticality (priority: level high / medium / low from on-path reads and whether the
          state reaches an agent prompt; blocking_s; see state_hints.criticality())
  relation  relation_id, source_state, target_state, relation_type (from derived_from)
"unknown" where the trace cannot tell.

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

from agent_state_profiler.analysis.run_files import load_trace_events
from agent_state_profiler.analysis.span_tree import NS_PER_S, build_span_tree, event_time
from agent_state_profiler.analysis.state_hints import hint_fields
from agent_state_profiler.analysis.state_taxonomy import (
    load_taxonomy_config, own_taxonomy_state, segment_view, taxonomy_mix)
from agent_state_profiler.paths import REPO_ROOT

ACCESSES = ('CREATE', 'READ', 'UPDATE', 'DELETE')
DEFAULT_TAXONOMY = REPO_ROOT / 'configs' / 'taxonomy' / 'kind_taxonomy_states.json'


def pct(xs, q):
    """The q-quantile of xs (nearest rank below), None for an empty list."""
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * q))] if xs else None


# ---------------------------------------------------------------- edges and states

def _ancestors(nodes, aid):
    out, cur = set(), nodes.get(aid)
    while cur is not None and cur.get('parent') in nodes:
        out.add(cur['parent'])
        cur = nodes[cur['parent']]
    return out


def _descendants(kids, aid):
    out, stack = set(), [aid]
    while stack:
        for c in kids.get(stack.pop(), ()):
            out.add(c['id'])
            stack.append(c['id'])
    return out


def _innermost_edges(accesses, nodes):
    """state_access events, without those whose action is an ancestor of another action that
    recorded the same (state, access); in time order."""
    by_key = defaultdict(list)
    for e in accesses:
        by_key[(e['state_id'], e['access'])].append(e)
    edges = []
    for es in by_key.values():
        ancestors = defaultdict(set)
        for e in es:
            ancestors[e['action_id']] = _ancestors(nodes, e['action_id'])
        covered = set().union(*ancestors.values()) if ancestors else set()
        edges += [e for e in es if e['action_id'] not in covered]
    edges.sort(key=event_time)
    return edges


def _states(edges):
    """One record per state id from its edges: kind, backend, times, access counts, sizes."""
    states = {}
    for e in edges:
        t = event_time(e)
        s = states.setdefault(e['state_id'], dict(
            id=e['state_id'], object=e['object'], backend=e['backend'], location=e['location'],
            native_type=e.get('native_type'),
            first_ns=t, last_ns=t, deleted_ns=None, created_ns=None, accesses=Counter(),
            times=[], sizes=[], preview=e.get('preview')))
        s['last_ns'] = t
        s['accesses'][e['access']] += 1
        s['times'].append(t)
        if e.get('size'):
            s['sizes'].append(e['size'])
        if e['access'] == 'CREATE' and s['created_ns'] is None:
            s['created_ns'] = t
            s['object'], s['backend'], s['location'] = e['object'], e['backend'], e['location']  # creator's view
        if e['access'] == 'DELETE':
            s['deleted_ns'] = t
        if not s['preview'] and e.get('preview'):
            s['preview'] = e['preview']
    return states


# ---------------------------------------------------------------- derivations

def _derivations(derive_events, edges, states, nodes, kids):
    """({state: {source: relation}}, {state: action that created it}): the hooks' state_derive
    events plus the SPLIT_OF and CONTAINS rules of the module doc."""
    deriv = defaultdict(dict)
    for e in derive_events:
        for src in e['sources']:
            deriv[e['state_id']][src] = e['relation']
    creator = {}
    for e in edges:
        if e['access'] == 'CREATE':
            creator.setdefault(e['state_id'], e['action_id'])
    created_by_action = defaultdict(list)
    for sid, aid in creator.items():
        created_by_action[aid].append(sid)
    reads_by_action = defaultdict(set)
    for e in edges:
        if e['access'] == 'READ':
            reads_by_action[e['action_id']].add(e['state_id'])
    for sid, s in states.items():
        if s['object'] == 'memory.input_piece' and sid not in creator:
            _add_split_of(sid, edges, states, nodes, created_by_action, deriv)
        if s['object'] == 'runner.memory_context' and sid in creator:
            # sorted: set order changes between processes, and the output order follows it
            for d in sorted(_descendants(kids, creator[sid]), key=str):
                for r in sorted(reads_by_action.get(d, ()), key=str):
                    if states.get(r, {}).get('object') != 'memory.input_piece':
                        deriv[sid].setdefault(r, 'CONTAINS')
    return deriv, creator


def _add_split_of(sid, edges, states, nodes, created_by_action, deriv):
    """An input piece is a SPLIT_OF the runner chunk created by an ancestor (memory.http) of the
    first action that read it."""
    for e in edges:
        if e['state_id'] == sid and e['access'] == 'READ':
            for ancestor in sorted(_ancestors(nodes, e['action_id']), key=str):
                for c in created_by_action.get(ancestor, ()):
                    if states.get(c, {}).get('object') == 'runner.memory_chunk':
                        deriv[sid][c] = 'SPLIT_OF'
            break


# ---------------------------------------------------------------- labels, sizes, cost

def _apply_segment_labels(states, state_taxonomy, seg_mix):
    """A state labeled through its segments: one taxonomy state if they agree, else a mix."""
    for sid, m in (seg_mix or {}).items():
        if sid not in states:
            continue
        if 'volatile_frac' in m:
            states[sid]['volatile_frac'] = m['volatile_frac']
        m = {k: v for k, v in m.items() if k != 'volatile_frac'}
        if sid in state_taxonomy:
            continue
        if len(m) == 1 and 'unlabeled' not in m:
            state_taxonomy[sid] = next(iter(m))
        else:
            states[sid]['segment_mix'] = m


def _label_states(states, deriv, kind_taxonomy, state_taxonomy, external):
    for sid, s in states.items():
        s['location'] = 'external' if s['object'] in external else 'internal'
        s['taxonomy_state'] = own_taxonomy_state(sid, states, deriv, kind_taxonomy, state_taxonomy)
        s['derived_from'] = deriv.get(sid) or None
        if s['taxonomy_state'] is None and s.get('segment_mix'):
            s['taxonomy_mix'] = s['segment_mix']
        elif s['taxonomy_state'] is None and any(r == 'CONTAINS' for r in (deriv.get(sid) or {}).values()):
            s['taxonomy_mix'] = taxonomy_mix(sid, states, deriv, kind_taxonomy, state_taxonomy)


def _add_lifetimes(states):
    for s in states.values():
        start = s['created_ns'] or s['first_ns']
        end = s['deleted_ns'] or s['last_ns']
        s['lifetime_s'] = (end - start) / NS_PER_S
        s['reuse_s'] = [(b - a) / NS_PER_S for a, b in zip(s['times'], s['times'][1:])]
        s['tokens'] = max((z.get('tokens') or 0 for z in s['sizes']), default=None) or None


def _states_touched(edges):
    touched = defaultdict(set)
    for e in edges:
        touched[e['action_id']].add(e['state_id'])
    return touched


def _add_costs(states, touched, nodes):
    """cost_s: each action's duration split equally over the states it touched."""
    cost = defaultdict(float)
    for aid, sids in touched.items():
        n = nodes.get(aid)
        if n:
            for sid in sids:
                cost[sid] += (n['t1'] - n['t0']) / NS_PER_S / len(sids)
    for sid, s in states.items():
        s['cost_s'] = cost.get(sid, 0.0)


# ---------------------------------------------------------------- statistics and output

def stats(group):
    """Statistics of a group of states (see the module doc)."""
    ss = list(group)
    lifetimes = [s['lifetime_s'] for s in ss]
    reuse = [r for s in ss for r in s['reuse_s']]
    reads = [s['accesses'].get('READ', 0) for s in ss]
    nbytes = [s['bytes'] for s in ss if s['bytes']]
    tokens = [s['tokens'] for s in ss if s['tokens']]
    accesses = Counter()
    for s in ss:
        accesses.update(s['accesses'])
    return dict(states=len(ss), accesses={k: accesses[k] for k in ACCESSES if accesses[k]},
                deleted=sum(1 for s in ss if s['deleted_ns']),
                never_read=sum(1 for s in ss if not s['accesses'].get('READ')),
                lifetime_s=dict(p50=pct(lifetimes, .5), p90=pct(lifetimes, .9), max=max(lifetimes)),
                reads_per_state=dict(mean=round(statistics.mean(reads), 2), max=max(reads)),
                reuse_interval_s=dict(p50=pct(reuse, .5), p90=pct(reuse, .9)) if reuse else None,
                bytes=dict(total=sum(nbytes), p50=pct(nbytes, .5), max=max(nbytes)) if nbytes else None,
                tokens=dict(total=sum(tokens), p50=pct(tokens, .5)) if tokens else None,
                cost_s=round(sum(s['cost_s'] for s in ss), 3))


def _action_nodes(touched, nodes, roles):
    out = {}
    for aid in touched:
        n = nodes.get(aid)
        if n:
            out[aid] = dict(id=aid, action_id=aid, agent_id=n.get('agent_id'), task_id=n.get('task_id'),
                            status='error' if n.get('error') else 'ok',
                            op=n['op'], role=roles.get(n['pid']), pid=n['pid'],
                            start_ns=n['t0'], dur_s=(n['t1'] - n['t0']) / NS_PER_S,
                            **({'selectivity': n['selectivity']} if n.get('selectivity') else {}))
    return out


def _graph(action_nodes, states, edges, deriv):
    relations = [(tgt, src, rel) for tgt, d in sorted(deriv.items()) for src, rel in d.items()]
    return dict(actions=list(action_nodes.values()), states=list(states.values()),
                edges=[dict(relation_id=f'E{i}', action_id=e['action_id'], state_handle=e['state_id'],
                            access=e['access'], t_ns=event_time(e), size=e.get('size'),
                            scope=e['_scope'], phase='completed', access_pattern=e['_pattern'])
                       for i, e in enumerate(edges)],
                relations=[dict(relation_id=f'R{i}', source_state=src, target_state=tgt, relation_type=rel)
                           for i, (tgt, src, rel) in enumerate(relations)])


def analyse(run, taxonomy_path, label_sha=None):
    events = load_trace_events(run)
    nodes, kids, roles = build_span_tree(events)
    kind_taxonomy, state_taxonomy, external = load_taxonomy_config(taxonomy_path)
    accesses = [e for e in events if e['kind'] == 'state_access']
    derive_events = [e for e in events if e['kind'] == 'state_derive']
    if not accesses:
        raise SystemExit('no state_access events in trace-*.jsonl (run with the state hooks)')
    edges = _innermost_edges(accesses, nodes)
    states = _states(edges)
    deriv, creator = _derivations(derive_events, edges, states, nodes, kids)
    seg_mix, seg_dup = segment_view(run, label_sha)
    _apply_segment_labels(states, state_taxonomy, seg_mix)
    for s in states.values():
        s['bytes'] = max((z.get('bytes') or 0 for z in s['sizes']), default=None)
    _label_states(states, deriv, kind_taxonomy, state_taxonomy, external)
    _add_lifetimes(states)
    touched = _states_touched(edges)
    _add_costs(states, touched, nodes)
    hint_fields(events, nodes, edges, states, deriv, creator, roles)

    by_object, by_taxonomy_state, by_location = defaultdict(list), defaultdict(list), defaultdict(list)
    for s in states.values():
        by_object[s['object']].append(s)
        label = s['taxonomy_state'] or ('composite' if s.get('taxonomy_mix') else 'unlabeled')
        by_taxonomy_state[label].append(s)
        by_location[f"{label}/{s['location']}"].append(s)
    unmapped = sorted({s['object'] for s in states.values() if s['object'] not in kind_taxonomy})
    by_content = sorted({o for o, c in kind_taxonomy.items() if c == 'by_content'} & set(by_object))
    action_nodes = _action_nodes(touched, nodes, roles)
    for s in states.values():
        s['accesses'] = dict(s['accesses'])
        s.pop('times')
    return dict(
        run=str(run), taxonomy_file=str(taxonomy_path) if taxonomy_path else None,
        objects={o: dict(taxonomy_state=kind_taxonomy.get(o), backend=ss[0]['backend'], **stats(ss))
                 for o, ss in by_object.items()},
        taxonomy_states={c: stats(ss) for c, ss in by_taxonomy_state.items()},
        taxonomy_states_by_location={k: stats(ss) for k, ss in by_location.items()},
        unmapped_objects=unmapped, by_content_objects=by_content,
        segments_by_taxonomy_state=seg_dup,
        unlabeled_states=sum(1 for s in states.values() if s['taxonomy_state'] is None and not s.get('taxonomy_mix')),
        derivations=Counter(r for d in deriv.values() for r in d.values()),
        graph=_graph(action_nodes, states, edges, deriv))


def print_report(out, dest):
    g = out['graph']
    print(f"{len(g['actions'])} actions, {len(g['states'])} states, {len(g['edges'])} edges; "
          f"derivations {dict(out['derivations'])}; unlabeled states {out['unlabeled_states']}")
    print(f"{'object':<30}{'taxonomy state':<16}{'states':>7}{'C/R/U/D':>16}{'life p50 s':>11}{'reads':>7}"
          f"{'reuse p50':>10}{'bytes':>11}{'cost s':>8}")
    for o, d in sorted(out['objects'].items(), key=lambda kv: -kv[1]['cost_s']):
        crud = '/'.join(str(d['accesses'].get(k, 0)) for k in ACCESSES)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('--taxonomy', type=Path, default=DEFAULT_TAXONOMY)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--label-sha', help='use labels of this prompt version (default: the current prompt)')
    a = ap.parse_args()
    out = analyse(a.run, a.taxonomy, a.label_sha)
    dest = a.out or a.run / 'state_graph.json'
    dest.write_text(json.dumps(out, indent=2, default=str))
    print_report(out, dest)


if __name__ == '__main__':
    main()
