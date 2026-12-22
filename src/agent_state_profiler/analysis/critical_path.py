"""Where the agent's wall time goes, across processes: critical path, waits, queueing, idle.

    python -m agent_state_profiler.analysis.critical_path <run dir> [out.json]   # default <run dir>/critical_path.json

The agent loop (the runner process) is the critical path: a shopping/QA session ends
when the runner does. Every nanosecond of the runner's session is attributed to exactly
one *leaf*, by walking down the call tree, also across processes:

    runner session
      agent.generate_action > LLM call > [client | vLLM queue | prefill | decode]
      memory.http > [transport] > server request > mem0.search > embedding / qdrant
      environment.http > [transport] > webshop.step > webshop.runtime.step
      (time in no traced action: runner.untraced = prompt assembly, Python glue)

Cross-process links: the X-ASP-Action header (trace.py) when present; otherwise, for
older traces, a server's root action is attached to the tightest action of another
process that contains it in time (exact for the sequential agent loop).

Where children overlap (threads inside mem0.add), each concurrent child gets an equal
share of the overlap, so the leaves always add up to the session time.

LLM calls of the memory server are labeled by the memory operation they ran inside
(llm.memory.update / .retrieval / .summarize; innermost wins), the runner's as llm.agent.

LLM calls are split with vLLM's own per-request counters from trace.py: queue, prefill
and decode are placed back to back at the end of the call, the rest is client side
(HTTP, tokenization, response parsing). Calls that overlapped another request are left
unsplit (their counter deltas mix requests).

Output
  leaves     seconds per leaf category, session and per episode.
  runner     the runner's state over time: compute (own Python), wait.llm, wait.memory,
             wait.env: what it is blocked on.
  idle       per server process (memory, env, webshop, LLM): fraction of the session in
             which it had no request in flight, longest idle stretch.
  queueing   vLLM queue time; HTTP transport + server-side time outside handlers;
             maximum concurrent requests per server; thread overlap inside actions.
  resources  (with resources.jsonl) page faults, context switches and I/O of each
             process group, split pro rata over the leaves that group was running in
             each 1 s sample, plus '<group>.idle' when it ran none. Coarse by design:
             counters are sampled, not traced.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from agent_state_profiler.opnames import canon

LLM_PHASES = ('queue', 'prefill', 'decode')
# Memory-server work an LLM call can be part of (innermost enclosing operation wins).
MEMORY_CONTEXT = (
    ('summarize', ('letta.summarize',)),
    ('retrieval', ('memory.retrieval', 'mem0.search', 'hipporag.retrieve', 'letta.passage.list')),
    ('update', ('memory.update', 'mem0.add', 'hipporag.index', 'letta.passage.insert')),
)


def memory_context(op):
    for name, prefixes in MEMORY_CONTEXT:
        if op.startswith(prefixes):
            return name
    return None


def _t(e):
    return e.get('mono_ns', e['time_ns'])


def load(run):
    events = []
    for f in sorted(run.glob('trace-*.jsonl')):
        for line in f.open():
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
    return events


def roles_of(events):
    roles = {}
    for e in events:
        op = canon(e.get('operation')) or ''
        if e['kind'] == 'session_start':
            roles[e['pid']] = 'runner'
        elif op.startswith(('mem0.', 'qdrant.', 'embedding.', 'memory.init.', 'memory.update.', 'memory.retrieval.',
                            'memory.footprint.', 'letta.', 'hipporag.')):
            roles.setdefault(e['pid'], 'memory')
        elif op.startswith('webshop.runtime.'):
            roles.setdefault(e['pid'], 'webshop')
        elif op.startswith('webshop.'):
            roles.setdefault(e['pid'], 'env')
    return roles


def llm_owner(role, mctx):
    return f"memory.{mctx or 'other'}" if role == 'memory' else 'agent'


def leaf_label(n, role, mctx=None):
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


def build(events):
    """Spans (actions, server requests, synthetic LLM phases) with parent links."""
    roles = roles_of(events)
    nodes, starts = {}, {}
    https = []
    for e in events:
        k = e['kind']
        if k == 'action_start':
            starts[e['action_id']] = e
        elif k in ('action_end', 'action_error') and e.get('action_id') in starts:
            s = starts.pop(e['action_id'])
            nodes[s['action_id']] = dict(id=s['action_id'], kind='action', op=canon(s['operation']), pid=s['pid'],
                                         session=s.get('session_id'),
                                         thread=s.get('thread_id'), t0=_t(s), t1=_t(e),
                                         parent=s.get('parent_action_id'), remote=s.get('remote_parent_action_id'),
                                         vllm=e.get('vllm'), error=k == 'action_error',
                                         step=(s.get('context') or {}).get('episode_step'),
                                         turn=(s.get('context') or {}).get('turn_idx'),
                                         state=e.get('state'), args=s.get('args'),
                                         usage=(e.get('result') or {}).get('usage') if isinstance(e.get('result'), dict) else None)
        elif k == 'http_request':
            t0 = e['start_mono_ns']
            https.append(dict(id=f"H{e['pid']}_{len(https)}", kind='http_server', op='http ' + str(e.get('path')),
                              pid=e['pid'], t0=t0, t1=t0 + e['duration_ns'], parent=e.get('remote_parent_action_id'),
                              remote=None, linked='header'))
    for h in https:
        nodes[h['id']] = h
    # attach server root actions to their request span (same pid, same remote parent, inside it)
    by_pid_http = defaultdict(list)
    for h in https:
        by_pid_http[h['pid']].append(h)
    for n in nodes.values():
        if n['kind'] == 'action' and n['parent'] is None and n['remote']:
            h = next((h for h in by_pid_http[n['pid']] if h['parent'] == n['remote']
                      and h['t0'] <= n['t0'] and n['t1'] <= h['t1']), None)
            n['parent'] = h['id'] if h else n['remote']
            n['linked'] = 'header'
    # Fallback for roots still unlinked (older traces; work a server hands to a thread
    # pool, where the action context does not follow): the tightest action that contains
    # it in time, in another process or on another thread of the same one.
    acts = sorted((n for n in nodes.values() if n['kind'] in ('action', 'http_server')), key=lambda n: n['t0'])
    runner_pids = {p for p, r in roles.items() if r == 'runner'}
    for n in nodes.values():
        if n['parent'] is not None or n['pid'] in runner_pids or n['kind'] != 'action':
            continue
        best = None
        for c in acts:
            if c['t0'] > n['t0']:
                break
            if c is n or c['t1'] < n['t1'] or (c['pid'] == n['pid'] and c.get('thread') == n.get('thread')):
                continue
            if best is None or (c['t0'], -c['t1']) > (best['t0'], -best['t1']):
                best = c
        if best:
            n['parent'] = best['id']
            n['linked'] = 'containment' + ('' if best['pid'] != n['pid'] else '.thread')
    # synthetic LLM phases
    for n in list(nodes.values()):
        v = n.get('vllm')
        if not n['op'].startswith('LLM.') or not v or v.get('in_flight_at_start'):
            continue
        d = [v.get(f'request_{p}_time_seconds_sum', 0) * 1e9 for p in LLM_PHASES]
        if v.get('request_success_total', 1) != 1 or not sum(d):
            continue
        scale = min(1.0, (n['t1'] - n['t0']) / sum(d))
        n['split'] = True
        end = n['t1']
        for p, dur in reversed(list(zip(LLM_PHASES, d))):
            dur *= scale
            nodes[f"{n['id']}.{p}"] = dict(id=f"{n['id']}.{p}", kind='llm_phase', op=p, pid=n['pid'],
                                           t0=end - dur, t1=end, parent=n['id'], remote=None)
            end -= dur
    kids = defaultdict(list)
    for n in nodes.values():
        if n['parent'] in nodes:
            kids[n['parent']].append(n)
    return nodes, kids, roles


def label_role(n, roles, mctx=None):
    role = roles.get(n['pid'], f"pid{n['pid']}")
    if n['kind'] == 'llm_phase':
        return f"llm.{llm_owner(role, mctx)}.{n['op']}", 'llm'
    lab = leaf_label(n, role, mctx)
    if lab.startswith('embedding.'):
        return 'memory.embedding', 'embed'
    if lab.startswith('ipc.'):
        return lab, 'net'
    return lab, role


def attribute(node, a, b, w, kids, roles, out, via, mctx=None):
    """Emit (t0, t1, weight, leaf, role, via) segments covering node within [a, b]."""
    ch = [c for c in kids.get(node['id'], ()) if c['t1'] > a and c['t0'] < b]
    if node['kind'] == 'root':
        lab, role = 'runner.untraced', 'runner'
    else:
        if node['kind'] == 'action' and roles.get(node['pid']) == 'memory':
            mctx = memory_context(node['op']) or mctx
        lab, role = label_role(node, roles, mctx)
        if via is None and node['kind'] == 'action':
            if node['op'].startswith('LLM.'):
                via = 'wait.llm'
            elif node['op'] == 'memory.http':
                via = 'wait.memory'
            elif node['op'] == 'environment.http':
                via = 'wait.env'
    if not ch:
        out.append((a, b, w, lab, role, via or 'compute'))
        return
    cuts = sorted({a, b, *(max(a, c['t0']) for c in ch), *(min(b, c['t1']) for c in ch)})
    share = defaultdict(list)          # child id -> [(s0, s1, weight)]
    for s0, s1 in zip(cuts, cuts[1:]):
        if s1 <= s0:
            continue
        act = [c for c in ch if c['t0'] <= s0 and c['t1'] >= s1]
        if not act:
            out.append((s0, s1, w, lab, role, via or 'compute'))
            continue
        for c in act:
            share[c['id']].append((s0, s1, w / len(act)))
    byid = {c['id']: c for c in ch}
    for cid, parts in share.items():
        # merge consecutive parts with equal weight to keep recursion small
        merged = []
        for s0, s1, ww in parts:
            if merged and merged[-1][1] == s0 and merged[-1][2] == ww:
                merged[-1][1] = s1
            else:
                merged.append([s0, s1, ww])
        for s0, s1, ww in merged:
            attribute(byid[cid], s0, s1, ww, kids, roles, out, via, mctx)


def union(intervals):
    total, end, longest_gap, cur = 0, None, 0, []
    for t0, t1 in sorted(intervals):
        if end is None or t0 > end:
            cur.append([t0, t1])
            end = t1
        else:
            end = max(end, t1)
            cur[-1][1] = end
    return cur


def idle_stats(busy, s0, s1):
    busy = union([(max(s0, a), min(s1, b)) for a, b in busy if b > s0 and a < s1])
    covered = sum(b - a for a, b in busy)
    gaps, prev = [], s0
    for a, b in busy:
        gaps.append(a - prev)
        prev = b
    gaps.append(s1 - prev)
    return dict(busy_s=covered / 1e9, idle_s=(s1 - s0 - covered) / 1e9,
                idle_frac=round(1 - covered / (s1 - s0), 4), longest_idle_s=max(gaps) / 1e9)


def max_concurrency(intervals):
    ev = sorted([(a, 1) for a, b in intervals] + [(b, -1) for a, b in intervals])
    cur = best = 0
    for _, d in ev:
        cur += d
        best = max(best, cur)
    return best


def resources_split(run, segs):
    """Pro-rata split of per-group counter deltas over the leaves of each sample interval."""
    p = run / 'resources.jsonl'
    if not p.exists():
        return None
    samples = [r for r in map(json.loads, p.open()) if r.get('kind') == 'res_sample']
    if len(samples) < 2:
        return None
    fields = ('minflt', 'majflt', 'vcsw', 'nvcsw', 'utime', 'stime')
    iofields = ('read_bytes', 'write_bytes', 'rchar', 'wchar')
    segs = sorted(segs)
    out = defaultdict(lambda: defaultdict(float))
    j = 0
    for r0, r1 in zip(samples, samples[1:]):
        a, b = r0['mono_ns'], r1['mono_ns']
        # group deltas, per pid (same pid & start time in both samples)
        deltas = defaultdict(lambda: defaultdict(float))
        for pid, p1 in r1['procs'].items():
            p0 = r0['procs'].get(pid)
            if not p0 or p0.get('start_ticks') != p1.get('start_ticks'):
                continue
            g = deltas[p1['group']]
            for f in fields:
                g[f] += (p1.get(f) or 0) - (p0.get(f) or 0)
            for f in iofields:
                g['io_' + f] += (p1.get('io') or {}).get(f, 0) - (p0.get('io') or {}).get(f, 0)
        # time per (role, leaf) inside [a, b]
        while j < len(segs) and segs[j][1] <= a:
            j += 1
        tim = defaultdict(lambda: defaultdict(float))
        k = j
        while k < len(segs) and segs[k][0] < b:
            s0, s1, w, lab, role, _ = segs[k]
            ov = min(b, s1) - max(a, s0)
            if ov > 0:
                tim[role][lab] += ov * w
            k += 1
        for group, d in deltas.items():
            leaves = tim.get(group)
            tot = sum(leaves.values()) if leaves else 0
            for f, v in d.items():
                if not tot:
                    out[f'{group}.idle'][f] += v
                else:
                    for lab, t in leaves.items():
                        out[lab][f] += v * t / tot
    return {k: {f: round(v, 1) for f, v in d.items()} for k, d in sorted(out.items())}


def analyse(run):
    """One report per runner session (a physics run has one runner per backend)."""
    events = load(run)
    nodes, kids, roles = build(events)
    starts = [e for e in events if e['kind'] == 'session_start']
    if not starts:
        raise SystemExit('no session_start in trace-*.jsonl')
    out = []
    for st in sorted(starts, key=_t):
        rpid = st['pid']
        ends = [_t(e) for e in events if e['pid'] == rpid and e['kind'] == 'session_end']
        last = max((_t(e) for e in events if e['pid'] == rpid), default=_t(st))
        s1 = max(ends) if ends else last
        rep = analyse_session(run, events, nodes, kids, roles, rpid, _t(st), s1)
        rep['session_id'] = st.get('session_id')
        rep['session_complete'] = bool(ends)
        out.append(rep)
    return out


def analyse_session(run, events, nodes, kids, roles, rpid, s0, s1):
    root = dict(id='ROOT', kind='root', op='runner', pid=rpid, t0=s0, t1=s1)
    kids = dict(kids)
    kids['ROOT'] = [n for n in nodes.values() if n['pid'] == rpid and n['parent'] is None]
    segs = []
    attribute(root, s0, s1, 1.0, kids, roles, segs, None)

    def totals(a, b):
        leaves, via = defaultdict(float), defaultdict(float)
        for t0, t1, w, lab, role, v in segs:
            ov = min(b, t1) - max(a, t0)
            if ov > 0:
                leaves[lab] += ov * w / 1e9
                via[v] += ov * w / 1e9
        return dict(sorted(leaves.items(), key=lambda kv: -kv[1])), dict(via)

    leaves, via = totals(s0, s1)
    episodes = []
    ep_start = {}
    for e in events:
        if e['pid'] != rpid:
            continue
        if e['kind'] == 'episode_start':
            ep_start = dict(step=e.get('step'), t0=_t(e))
        elif e['kind'] in ('episode_end', 'episode_error') and ep_start:
            lv, vv = totals(ep_start['t0'], _t(e))
            episodes.append(dict(step=ep_start['step'], wall_s=(_t(e) - ep_start['t0']) / 1e9, runner=vv, leaves=lv))
            ep_start = {}
    # idle per server process
    by_role = defaultdict(list)
    for n in nodes.values():
        if n['kind'] in ('action', 'http_server'):
            by_role[roles.get(n['pid'], f"pid{n['pid']}")].append((n['t0'], n['t1']))
    llm_calls = [(n['t0'], n['t1']) for n in nodes.values() if n['kind'] == 'action' and n['op'].startswith('LLM.')]
    emb_calls = [(n['t0'], n['t1']) for n in nodes.values() if n['kind'] == 'action' and n['op'].startswith('embedding.')]
    roots_by_role = defaultdict(list)     # requests a process serves: no parent in the same process
    for n in nodes.values():
        if n['kind'] in ('action', 'http_server'):
            par = nodes.get(n['parent'])
            if par is None or par['pid'] != n['pid']:
                roots_by_role[roles.get(n['pid'], f"pid{n['pid']}")].append((n['t0'], n['t1']))
    idle = {r: idle_stats(iv, s0, s1) for r, iv in by_role.items() if r != 'runner'}
    idle['llm_server'] = idle_stats(llm_calls, s0, s1)
    idle['embed_server'] = idle_stats(emb_calls, s0, s1)
    # queueing / synchronisation
    vq = defaultdict(float)
    contended = unsplit = 0
    for n in nodes.values():
        if n['kind'] == 'action' and n['op'].startswith('LLM.'):
            v = n.get('vllm')
            if not v:
                unsplit += 1
                continue
            if v.get('in_flight_at_start'):
                contended += 1
            vq['vllm_queue_s'] += v.get('request_queue_time_seconds_sum', 0)
            vq['vllm_preemptions'] += v.get('num_preemptions_total', 0)
    overlap = defaultdict(float)
    for pid_, ch in kids.items():
        same = [c for c in ch if c['kind'] == 'action']
        if len(same) < 2:
            continue
        ev = sorted([(c['t0'], 1) for c in same] + [(c['t1'], -1) for c in same])
        cur, last = 0, None
        for t, d in ev:
            if cur > 1 and last is not None:
                overlap[nodes[pid_]['op'] if pid_ in nodes else 'runner'] += (t - last) / 1e9
            cur += d
            last = t
    queueing = dict(**vq, llm_calls=len(llm_calls), llm_calls_overlapping_other_requests=contended,
                    llm_calls_without_vllm_counters=unsplit,
                    ipc_transport_s={k: v for k, v in leaves.items() if k.startswith('ipc.')},
                    server_untraced_s={k: v for k, v in leaves.items() if k.endswith('.server_untraced')},
                    max_concurrent_requests={r: max_concurrency(iv) for r, iv in roots_by_role.items()},
                    max_concurrent_llm_calls=max_concurrency(llm_calls),
                    child_overlap_s=dict(overlap))
    links = defaultdict(int)
    for n in nodes.values():
        if n['pid'] != rpid and n['kind'] == 'action' and n.get('linked') and n['t1'] > s0 and n['t0'] < s1:
            links[n['linked']] += 1
    background = sorted(({'op': n['op'], 'role': roles.get(n['pid']), 'start_s': (n['t0'] - s0) / 1e9,
                          'dur_s': (n['t1'] - n['t0']) / 1e9}
                         for n in nodes.values() if n['pid'] != rpid and n['kind'] == 'action' and n['parent'] is None
                         and n['t1'] > s0 and n['t0'] < s1),
                        key=lambda b: -b['dur_s'])
    unlinked = len(background)
    in_ep = sum(e['wall_s'] for e in episodes)
    total = sum(leaves.values())
    return dict(run=str(run), clock='mono_ns' if all('mono_ns' in e for e in events) else 'time_ns (old trace)',
                session_s=(s1 - s0) / 1e9, attributed_s=total,
                links=dict(links, unlinked_background=unlinked),
                outside_episodes_s=(s1 - s0) / 1e9 - in_ep, background=background[:20],
                runner=via, leaves=leaves, idle=idle, queueing=queueing, episodes=episodes,
                resources=resources_split(run, segs))


def report(out):
    S = out['session_s']
    print(f"=== session {out.get('session_id')}{'' if out.get('session_complete') else ' (no session_end: crashed or still running)'}")
    print(f"session {S:.0f}s (attributed {out['attributed_s']:.0f}s), clock {out['clock']}, links {out['links']}")
    print(f"outside episodes {out['outside_episodes_s']:.0f}s; background (not under the runner): "
          + ', '.join(f"{b['op']} {b['dur_s']:.0f}s@{b['start_s']:.0f}s" for b in out['background'][:5]))
    print('runner state:  ' + '  '.join(f"{k} {v:.0f}s ({v / S:.0%})" for k, v in sorted(out['runner'].items(), key=lambda kv: -kv[1])))
    print(f"\n{'leaf (critical path)':<40}{'s':>9}{'%':>7}")
    for k, v in out['leaves'].items():
        if v / S >= 0.001:
            print(f"{k:<40}{v:>9.1f}{v / S:>7.1%}")
    print(f"\n{'idle':<16}{'busy s':>9}{'idle %':>8}{'longest idle s':>16}")
    for k, v in out['idle'].items():
        print(f"{k:<16}{v['busy_s']:>9.0f}{v['idle_frac']:>8.0%}{v['longest_idle_s']:>16.1f}")
    q = out['queueing']
    print('\nqueueing', {k: (round(v, 2) if isinstance(v, float) else v) for k, v in q.items()
                         if not isinstance(v, dict)})
    print('  max concurrent requests', q['max_concurrent_requests'], ' child overlap s',
          {k: round(v, 2) for k, v in q['child_overlap_s'].items()})
    if out['episodes']:
        print(f"\n{'episode':<8}{'wall s':>8}  runner state")
        for e in out['episodes']:
            print(f"{str(e['step']):<8}{e['wall_s']:>8.0f}  " + '  '.join(f"{k} {v:.0f}" for k, v in sorted(e['runner'].items())))
    if out['resources']:
        print('\nresources by leaf (majflt / minflt / disk read MiB):')
        for k, d in sorted(out['resources'].items(), key=lambda kv: -kv[1].get('minflt', 0))[:12]:
            print(f"  {k:<38} {d.get('majflt', 0):>8.0f} {d.get('minflt', 0):>10.0f} {d.get('io_read_bytes', 0) / 2**20:>8.1f}")
    print()


def main():
    run = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
    dest = Path(sys.argv[2]) if len(sys.argv) > 2 else run / 'critical_path.json'
    outs = analyse(run)
    dest.write_text(json.dumps(outs if len(outs) > 1 else outs[0], indent=2))
    for out in outs:
        report(out)
    print('->', dest)


if __name__ == '__main__':
    main()
