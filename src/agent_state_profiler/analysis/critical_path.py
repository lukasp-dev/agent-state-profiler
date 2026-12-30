"""Where the agent's wall time goes, across processes: critical path, waits, queueing, idle.

    python -m agent_state_profiler.analysis.critical_path <run dir> [out.json]   # default <run dir>/critical_path.json

Run by hand after a run (README's analysis table); prints a report and writes the JSON.

The agent loop (the runner process) is the critical path: a shopping/QA session ends
when the runner does. Every nanosecond of the runner's session is attributed to exactly
one *leaf*, by walking down the call tree (span_tree.py), also across processes:

    runner session
      agent.generate_action > LLM call > [client | vLLM queue | prefill | decode]
      memory.http > [transport] > server request > mem0.search > embedding / qdrant
      environment.http > [transport] > webshop.step > webshop.runtime.step
      (time in no traced action: runner.untraced = prompt assembly, Python glue)

Where children overlap (threads inside mem0.add), each concurrent child gets an equal
share of the overlap, so the leaves always add up to the session time.

LLM calls of the memory server are labeled by the memory operation they ran inside
(llm.memory.update / .retrieval / .summarize; innermost wins), the runner's as llm.agent.

LLM calls are split with vLLM's own per-request counters from trace.py: queue, prefill
and decode are placed back to back at the end of the call, the rest is client side
(HTTP, tokenization, response parsing). Calls that overlapped another request are left
unsplit (their counter deltas mix requests).

Output (one report per runner session; a physics run has one runner per backend)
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

from agent_state_profiler.analysis.run_files import load_trace_events
from agent_state_profiler.analysis.span_tree import (
    NS_PER_S, attribute_time, build_span_tree, event_time, role_of)

# per-process counters of a resource sample, and the I/O ones under its 'io' key
PROCESS_COUNTERS = ('minflt', 'majflt', 'vcsw', 'nvcsw', 'utime', 'stime')
IO_COUNTERS = ('read_bytes', 'write_bytes', 'rchar', 'wchar')
BACKGROUND_SHOWN = 20          # longest background actions kept in the JSON
MIN_LEAF_SHARE = 0.001         # leaves below this share of the session are not printed
RESOURCE_LEAVES_SHOWN = 12
MIB = 2 ** 20


# ---------------------------------------------------------------- interval helpers

def union(intervals):
    """Merged, sorted [start, end] intervals covering the same points."""
    merged, end = [], None
    for t0, t1 in sorted(intervals):
        if end is None or t0 > end:
            merged.append([t0, t1])
            end = t1
        else:
            end = max(end, t1)
            merged[-1][1] = end
    return merged


def idle_stats(busy, s0, s1):
    """Busy / idle seconds of a process over [s0, s1], given the intervals it was busy."""
    busy = union([(max(s0, a), min(s1, b)) for a, b in busy if b > s0 and a < s1])
    covered = sum(b - a for a, b in busy)
    gaps, prev = [], s0
    for a, b in busy:
        gaps.append(a - prev)
        prev = b
    gaps.append(s1 - prev)
    return dict(busy_s=covered / NS_PER_S, idle_s=(s1 - s0 - covered) / NS_PER_S,
                idle_frac=round(1 - covered / (s1 - s0), 4), longest_idle_s=max(gaps) / NS_PER_S)


def max_concurrency(intervals):
    """Largest number of the intervals open at one time."""
    edges = sorted([(a, 1) for a, b in intervals] + [(b, -1) for a, b in intervals])
    current = best = 0
    for _, delta in edges:
        current += delta
        best = max(best, current)
    return best


# ---------------------------------------------------------------- resources per leaf

def _read_samples_strict(path):
    # NB: unlike the other readers this one does not skip a line that fails to parse
    return [r for r in map(json.loads, path.open()) if r.get('kind') == 'res_sample']


def _group_deltas(r0, r1):
    """Counter changes per process group between two samples (same pid and start time)."""
    deltas = defaultdict(lambda: defaultdict(float))
    for pid, p1 in r1['procs'].items():
        p0 = r0['procs'].get(pid)
        if not p0 or p0.get('start_ticks') != p1.get('start_ticks'):
            continue
        group = deltas[p1['group']]
        for f in PROCESS_COUNTERS:
            group[f] += (p1.get(f) or 0) - (p0.get(f) or 0)
        for f in IO_COUNTERS:
            group['io_' + f] += (p1.get('io') or {}).get(f, 0) - (p0.get('io') or {}).get(f, 0)
    return deltas


def resources_split(run, segs):
    """Pro-rata split of per-group counter deltas over the leaves of each sample interval."""
    path = run / 'resources.jsonl'
    if not path.exists():
        return None
    samples = _read_samples_strict(path)
    if len(samples) < 2:
        return None
    segs = sorted(segs)
    out = defaultdict(lambda: defaultdict(float))
    first_seg = 0
    for r0, r1 in zip(samples, samples[1:]):
        a, b = r0['mono_ns'], r1['mono_ns']
        deltas = _group_deltas(r0, r1)
        # time per (role, leaf) inside [a, b]
        while first_seg < len(segs) and segs[first_seg][1] <= a:
            first_seg += 1
        time_in = defaultdict(lambda: defaultdict(float))
        k = first_seg
        while k < len(segs) and segs[k][0] < b:
            s0, s1, w, label, role, _ = segs[k]
            overlap = min(b, s1) - max(a, s0)
            if overlap > 0:
                time_in[role][label] += overlap * w
            k += 1
        for group, d in deltas.items():
            leaves = time_in.get(group)
            total = sum(leaves.values()) if leaves else 0
            for f, v in d.items():
                if not total:
                    out[f'{group}.idle'][f] += v
                else:
                    for label, t in leaves.items():
                        out[label][f] += v * t / total
    return {k: {f: round(v, 1) for f, v in d.items()} for k, d in sorted(out.items())}


# ---------------------------------------------------------------- one session

def _totals(segs, a, b):
    """(seconds per leaf, largest first; seconds per runner state) of the segments within [a, b]."""
    leaves, via = defaultdict(float), defaultdict(float)
    for t0, t1, w, label, role, state in segs:
        overlap = min(b, t1) - max(a, t0)
        if overlap > 0:
            leaves[label] += overlap * w / NS_PER_S
            via[state] += overlap * w / NS_PER_S
    return dict(sorted(leaves.items(), key=lambda kv: -kv[1])), dict(via)


def _episodes(events, rpid, segs):
    """Wall time, runner states and leaves of each episode of the runner process."""
    episodes, current = [], {}
    for e in events:
        if e['pid'] != rpid:
            continue
        if e['kind'] == 'episode_start':
            current = dict(step=e.get('step'), t0=event_time(e))
        elif e['kind'] in ('episode_end', 'episode_error') and current:
            leaves, via = _totals(segs, current['t0'], event_time(e))
            episodes.append(dict(step=current['step'], wall_s=(event_time(e) - current['t0']) / NS_PER_S,
                                 runner=via, leaves=leaves))
            current = {}
    return episodes


def _is_action(n):
    return n['kind'] == 'action'


def _idle(nodes, roles, s0, s1):
    """Idle statistics of every non-runner process, the LLM server and the embedding server."""
    busy_by_role = defaultdict(list)
    for n in nodes.values():
        if n['kind'] in ('action', 'http_server'):
            busy_by_role[role_of(n['pid'], roles)].append((n['t0'], n['t1']))
    llm_calls = [(n['t0'], n['t1']) for n in nodes.values() if _is_action(n) and n['op'].startswith('LLM.')]
    embedding_calls = [(n['t0'], n['t1']) for n in nodes.values() if _is_action(n) and n['op'].startswith('embedding.')]
    idle = {role: idle_stats(busy, s0, s1) for role, busy in busy_by_role.items() if role != 'runner'}
    idle['llm_server'] = idle_stats(llm_calls, s0, s1)
    idle['embed_server'] = idle_stats(embedding_calls, s0, s1)
    return idle, llm_calls


def _requests_served(nodes, roles):
    """Per role, the intervals of requests its processes served (spans whose parent is in
    another process, or that have none)."""
    served = defaultdict(list)
    for n in nodes.values():
        if n['kind'] in ('action', 'http_server'):
            parent = nodes.get(n['parent'])
            if parent is None or parent['pid'] != n['pid']:
                served[role_of(n['pid'], roles)].append((n['t0'], n['t1']))
    return served


def _child_overlap(nodes, kids):
    """Per parent operation, seconds in which two or more of its child actions ran at once."""
    overlap = defaultdict(float)
    for parent_id, children in kids.items():
        actions = [c for c in children if _is_action(c)]
        if len(actions) < 2:
            continue
        edges = sorted([(c['t0'], 1) for c in actions] + [(c['t1'], -1) for c in actions])
        running, last = 0, None
        for t, delta in edges:
            if running > 1 and last is not None:
                overlap[nodes[parent_id]['op'] if parent_id in nodes else 'runner'] += (t - last) / NS_PER_S
            running += delta
            last = t
    return overlap


def _queueing(nodes, kids, roles, leaves, llm_calls):
    vllm = defaultdict(float)
    contended = without_counters = 0
    for n in nodes.values():
        if _is_action(n) and n['op'].startswith('LLM.'):
            counters = n.get('vllm')
            if not counters:
                without_counters += 1
                continue
            if counters.get('in_flight_at_start'):
                contended += 1
            vllm['vllm_queue_s'] += counters.get('request_queue_time_seconds_sum', 0)
            vllm['vllm_preemptions'] += counters.get('num_preemptions_total', 0)
    return dict(**vllm, llm_calls=len(llm_calls), llm_calls_overlapping_other_requests=contended,
                llm_calls_without_vllm_counters=without_counters,
                ipc_transport_s={k: v for k, v in leaves.items() if k.startswith('ipc.')},
                server_untraced_s={k: v for k, v in leaves.items() if k.endswith('.server_untraced')},
                max_concurrent_requests={r: max_concurrency(iv) for r, iv in _requests_served(nodes, roles).items()},
                max_concurrent_llm_calls=max_concurrency(llm_calls),
                child_overlap_s=dict(_child_overlap(nodes, kids)))


def _in_session_elsewhere(n, rpid, s0, s1):
    """An action of another process than the runner that overlaps the session."""
    return n['pid'] != rpid and _is_action(n) and n['t1'] > s0 and n['t0'] < s1


def _links(nodes, rpid, s0, s1):
    """How the other processes' actions of the session were linked to their callers."""
    links = defaultdict(int)
    for n in nodes.values():
        if _in_session_elsewhere(n, rpid, s0, s1) and n.get('linked'):
            links[n['linked']] += 1
    return links


def _background(nodes, roles, rpid, s0, s1):
    """Root actions of other processes in the session that no runner action is waiting on."""
    return sorted(({'op': n['op'], 'role': roles.get(n['pid']), 'start_s': (n['t0'] - s0) / NS_PER_S,
                    'dur_s': (n['t1'] - n['t0']) / NS_PER_S}
                   for n in nodes.values() if _in_session_elsewhere(n, rpid, s0, s1) and n['parent'] is None),
                  key=lambda b: -b['dur_s'])


def analyse_session(run, events, nodes, kids, roles, rpid, s0, s1):
    """The report of one runner session [s0, s1] of process rpid."""
    root = dict(id='ROOT', kind='root', op='runner', pid=rpid, t0=s0, t1=s1)
    kids = dict(kids)
    kids['ROOT'] = [n for n in nodes.values() if n['pid'] == rpid and n['parent'] is None]
    segs = []
    attribute_time(root, s0, s1, 1.0, kids, roles, segs, None)
    leaves, via = _totals(segs, s0, s1)
    episodes = _episodes(events, rpid, segs)
    idle, llm_calls = _idle(nodes, roles, s0, s1)
    queueing = _queueing(nodes, kids, roles, leaves, llm_calls)
    links = _links(nodes, rpid, s0, s1)
    background = _background(nodes, roles, rpid, s0, s1)
    in_episodes = sum(e['wall_s'] for e in episodes)
    session_s = (s1 - s0) / NS_PER_S
    return dict(run=str(run), clock='mono_ns' if all('mono_ns' in e for e in events) else 'time_ns (old trace)',
                session_s=session_s, attributed_s=sum(leaves.values()),
                links=dict(links, unlinked_background=len(background)),
                outside_episodes_s=session_s - in_episodes, background=background[:BACKGROUND_SHOWN],
                runner=via, leaves=leaves, idle=idle, queueing=queueing, episodes=episodes,
                resources=resources_split(run, segs))


def analyse(run):
    """One report per runner session (a physics run has one runner per backend)."""
    events = load_trace_events(run)
    nodes, kids, roles = build_span_tree(events)
    starts = [e for e in events if e['kind'] == 'session_start']
    if not starts:
        raise SystemExit('no session_start in trace-*.jsonl')
    reports = []
    for start in sorted(starts, key=event_time):
        rpid = start['pid']
        ends = [event_time(e) for e in events if e['pid'] == rpid and e['kind'] == 'session_end']
        last_event = max((event_time(e) for e in events if e['pid'] == rpid), default=event_time(start))
        session_end = max(ends) if ends else last_event
        report = analyse_session(run, events, nodes, kids, roles, rpid, event_time(start), session_end)
        report['session_id'] = start.get('session_id')
        report['session_complete'] = bool(ends)
        reports.append(report)
    return reports


# ---------------------------------------------------------------- printing

def report(out):
    S = out['session_s']
    print(f"=== session {out.get('session_id')}{'' if out.get('session_complete') else ' (no session_end: crashed or still running)'}")
    print(f"session {S:.0f}s (attributed {out['attributed_s']:.0f}s), clock {out['clock']}, links {out['links']}")
    print(f"outside episodes {out['outside_episodes_s']:.0f}s; background (not under the runner): "
          + ', '.join(f"{b['op']} {b['dur_s']:.0f}s@{b['start_s']:.0f}s" for b in out['background'][:5]))
    runner_states = sorted(out['runner'].items(), key=lambda kv: -kv[1])
    print('runner state:  ' + '  '.join(f"{k} {v:.0f}s ({v / S:.0%})" for k, v in runner_states))
    print(f"\n{'leaf (critical path)':<40}{'s':>9}{'%':>7}")
    for k, v in out['leaves'].items():
        if v / S >= MIN_LEAF_SHARE:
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
            states = '  '.join(f"{k} {v:.0f}" for k, v in sorted(e['runner'].items()))
            print(f"{str(e['step']):<8}{e['wall_s']:>8.0f}  " + states)
    if out['resources']:
        print('\nresources by leaf (majflt / minflt / disk read MiB):')
        by_minflt = sorted(out['resources'].items(), key=lambda kv: -kv[1].get('minflt', 0))
        for k, d in by_minflt[:RESOURCE_LEAVES_SHOWN]:
            print(f"  {k:<38} {d.get('majflt', 0):>8.0f} {d.get('minflt', 0):>10.0f} {d.get('io_read_bytes', 0) / MIB:>8.1f}")
    print()


def main():
    run = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
    dest = Path(sys.argv[2]) if len(sys.argv) > 2 else run / 'critical_path.json'
    reports = analyse(run)
    dest.write_text(json.dumps(reports if len(reports) > 1 else reports[0], indent=2))
    for out in reports:
        report(out)
    print('->', dest)


if __name__ == '__main__':
    main()
