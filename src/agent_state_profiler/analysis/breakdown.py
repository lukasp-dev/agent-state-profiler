"""First-pass time and resource breakdown of a run directory, offline (no GPU).

    python -m agent_state_profiler.analysis.breakdown <run dir>     # prints, writes breakdown.json

Reads trace-*.jsonl and resources.jsonl. Everything is on mono_ns (CLOCK_MONOTONIC).

  checks     instrumentation sanity: events without mono_ns, writes of trace events / log
             records that blocked the process (trace_write_slow, log_write_slow: count and
             seconds, ASP_SLOW_WRITE_MS), server actions whose
             remote parent is missing, LLM calls without vLLM deltas or with other
             requests in flight (their deltas are then not this call's alone).
  time       per category: count, inclusive seconds, and *exclusive* seconds (minus
             child actions in the same process, and for an HTTP client span minus the
             server's handling of it). The exclusive part of an HTTP span is transport:
             connection, loopback, (de)serialization outside the handler, server queueing.
  llm        vLLM's own split of LLM time, summed over calls: queue / prefill / decode.
  runner     the runner's wall time not inside any traced action ("untraced": prompt
             assembly, Python glue, sleeps).
  resources  per process group, change over the session: page faults, CPU, context
             switches, storage and syscall bytes, peak RSS/PSS; node and cgroup reclaim.

Category of an operation (first prefix match; LLM calls split by who made them):
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from agent_state_profiler.opnames import canon

CATEGORIES = [
    ('memory.retrieval', 'memory.retrieval'), ('memory.update', 'memory.update'),
    ('memory.init', 'memory.init'), ('memory.footprint', 'memory.footprint'),
    ('letta.summarize', 'memory.summarize'), ('letta.passage.list', 'memory.retrieval.store'),
    ('letta.passage.insert', 'memory.update.store'), ('letta.', 'memory.letta'),
    ('hipporag.retrieve', 'memory.retrieval.hipporag'), ('hipporag.', 'memory.update.hipporag'),
    ('mem0.search', 'memory.retrieval'), ('mem0.add', 'memory.update'),
    ('mem0._add_to_vector_store', 'memory.update.vector'),
    ('qdrant.', 'memory.storage'), ('mem0.sqlite.', 'memory.storage'), ('embedding.', 'memory.embedding'),
    ('memory.http', 'ipc.memory'), ('environment.http', 'ipc.env'),
    ('webshop.', 'env'), ('agent.generate_action', 'agent'), ('agent.retain_turn', 'agent.retain'),
    ('ama.', 'ama'),
]
__doc__ += '\n'.join(f'  {p:<28} {c}' for p, c in CATEGORIES) + \
    '\n  LLM.* in memory server       llm.memory (critical_path.py splits it by update/retrieval/summarize)\n  LLM.* elsewhere              llm.agent\n'


def category(op, role):
    if op.startswith('LLM.'):
        return 'llm.memory' if role == 'memory' else 'llm.agent'
    for prefix, cat in CATEGORIES:
        if op.startswith(prefix):
            return cat
    return 'other:' + op


def load(run):
    events = []
    for f in sorted(run.glob('trace-*.jsonl')):
        for line in f.open():
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
    res = []
    p = run / 'resources.jsonl'
    if p.exists():
        for line in p.open():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get('kind') == 'res_sample':
                res.append(r)
    return events, res


def analyse(run):
    events, res = load(run)
    checks = defaultdict(int)
    acts, http_by_parent = {}, defaultdict(list)
    roles = {}
    for e in events:
        if 'mono_ns' not in e:
            checks['events_without_mono_ns'] += 1
            continue
        k = e['kind']
        if k in ('trace_write_slow', 'log_write_slow'):      # the process blocked on a write
            checks[k] += 1
            checks[k + '_s'] = round(checks.get(k + '_s', 0) + e.get('duration_ns', 0) / 1e9, 3)
            continue
        if k == 'action_start':
            acts[e['action_id']] = dict(id=e['action_id'], op=canon(e['operation']), pid=e['pid'], t0=e['mono_ns'],
                                        parent=e.get('parent_action_id'), remote=e.get('remote_parent_action_id'))
        elif k in ('action_end', 'action_error') and e.get('action_id') in acts:
            a = acts[e['action_id']]
            a['t1'] = e['mono_ns']
            a['error'] = k == 'action_error'
            if e.get('vllm'):
                a['vllm'] = e['vllm']
        elif k == 'http_request' and e.get('remote_parent_action_id'):
            http_by_parent[e['remote_parent_action_id']].append(e)
    for a in acts.values():         # role of each pid from its LLM-free operations
        if a['op'].startswith(('mem0.', 'qdrant.', 'embedding.', 'memory.init.', 'memory.update.', 'memory.retrieval.', 'memory.footprint.', 'letta.', 'hipporag.')):
            roles[a['pid']] = 'memory'
        elif a['op'].startswith('webshop.') and a['pid'] not in roles:
            roles[a['pid']] = 'env'
    done = {i: a for i, a in acts.items() if 't1' in a}
    checks['actions_unfinished'] = len(acts) - len(done)
    children = defaultdict(list)
    for a in done.values():
        if a['parent'] in done:
            children[a['parent']].append(a)
        elif a['remote']:
            if a['remote'] not in done:
                checks['remote_parent_missing'] += 1
    # --- time per category
    cat = defaultdict(lambda: dict(n=0, inclusive_s=0.0, exclusive_s=0.0))
    llm = defaultdict(float)
    llm_n = llm_contended = llm_no_metrics = 0
    for a in done.values():
        dur = (a['t1'] - a['t0']) / 1e9
        sub = sum((c['t1'] - c['t0']) for c in children[a['id']]) / 1e9
        if a['id'] in http_by_parent:   # server-side handling of this client call
            sub += sum(h['duration_ns'] for h in http_by_parent[a['id']]) / 1e9
        c = cat[category(a['op'], roles.get(a['pid']))]
        c['n'] += 1
        c['inclusive_s'] += dur
        c['exclusive_s'] += max(0.0, dur - sub)
        if a['op'].startswith('LLM.'):
            llm_n += 1
            v = a.get('vllm')
            if not v:
                llm_no_metrics += 1
                continue
            if v.get('in_flight_at_start'):
                llm_contended += 1
            role = 'memory' if roles.get(a['pid']) == 'memory' else 'agent'
            for key in ('request_queue_time_seconds_sum', 'request_prefill_time_seconds_sum',
                        'request_decode_time_seconds_sum', 'e2e_request_latency_seconds_sum',
                        'prompt_tokens_total', 'generation_tokens_total', 'prefix_cache_hits_total',
                        'prefix_cache_queries_total', 'num_preemptions_total'):
                if key in v:
                    llm[f'{role}.{key.removesuffix("_sum").removesuffix("_total")}'] += v[key]
            llm[f'{role}.client_s'] += dur
    checks['llm_calls'] = llm_n
    checks['llm_calls_without_vllm_metrics'] = llm_no_metrics
    checks['llm_calls_with_other_requests_in_flight'] = llm_contended
    # --- runner: wall time outside any top-level action
    runner = {}
    pid_roots = defaultdict(list)
    for a in done.values():
        if a['parent'] is None and not a['remote']:
            pid_roots[a['pid']].append((a['t0'], a['t1']))
    sess = [e for e in events if e.get('kind') in ('session_start', 'session_end') and 'mono_ns' in e]
    if sess:
        pid = sess[0]['pid']
        s0 = min(e['mono_ns'] for e in sess if e['pid'] == pid)
        s1 = max(e['mono_ns'] for e in sess if e['pid'] == pid)
        covered, end = 0, s0
        for t0, t1 in sorted(pid_roots[pid]):
            t0, t1 = max(t0, end), min(t1, s1)
            if t1 > t0:
                covered += t1 - t0
                end = t1
        runner = dict(pid=pid, session_s=(s1 - s0) / 1e9, traced_s=covered / 1e9,
                      untraced_s=(s1 - s0 - covered) / 1e9)
    # --- resources
    resources = {}
    if res:
        first, last = res[0], res[-1]
        resources['samples'] = len(res)
        resources['span_s'] = (last['mono_ns'] - first['mono_ns']) / 1e9
        gaps = [(b['mono_ns'] - a['mono_ns']) / 1e9 for a, b in zip(res, res[1:])]
        resources['max_sample_gap_s'] = max(gaps) if gaps else None
        costs = sorted(r.get('sample_cost_ns', 0) for r in res)
        resources['sampler_cost_ms_p50'] = costs[len(costs) // 2] / 1e6
        # per pid first/last seen -> per-group deltas (counters die with the process)
        seen_first, seen_last, peak = {}, {}, defaultdict(lambda: defaultdict(int))
        for r in res:
            for pid, p in r['procs'].items():
                key = (pid, p.get('start_ticks'))
                seen_first.setdefault(key, p)
                seen_last[key] = p
                g = peak[p['group']]
                g['rss_peak_bytes'] = max(g['rss_peak_bytes'], p.get('rss', 0))
                g['pss_peak_bytes'] = max(g['pss_peak_bytes'], p.get('pss', 0))
        groups = defaultdict(lambda: defaultdict(int))
        for key, p1 in seen_last.items():
            p0 = seen_first[key]
            g = groups[p1['group']]
            g['procs'] += 1
            for f in ('minflt', 'majflt', 'utime', 'stime', 'vcsw', 'nvcsw'):
                g[f] += (p1.get(f) or 0) - (p0.get(f) or 0)
            for f in ('rchar', 'wchar', 'read_bytes', 'write_bytes', 'syscr', 'syscw'):
                g['io_' + f] += ((p1.get('io') or {}).get(f, 0)) - ((p0.get('io') or {}).get(f, 0))
        for name, g in groups.items():
            g.update(peak[name])
        resources['groups'] = {k: dict(v) for k, v in groups.items()}
        resources['vmstat_delta'] = {k: last['vmstat'][k] - first['vmstat'].get(k, 0)
                                     for k in last['vmstat'] if not k.startswith('nr_')}
        if first.get('cgroup') and last.get('cgroup'):
            s0, s1 = first['cgroup']['stat'], last['cgroup']['stat']
            resources['cgroup'] = {
                'path': last['cgroup']['path'],
                'peak_bytes': max((r['cgroup'] or {}).get('current', 0) for r in res),
                'max_bytes': last['cgroup'].get('max'),
                'stat_delta': {k: s1[k] - s0.get(k, 0) for k in s1 if k.startswith(('pg', 'workingset', 'thp'))},
                'events': last['cgroup'].get('events'),
                **{k: {kk: last['cgroup'][k][kk] - first['cgroup'].get(k, {}).get(kk, 0) for kk in last['cgroup'][k]}
                   for k in last['cgroup'] if k.startswith('psi_')}}
        lo0, lo1 = first['net'].get('lo', {}), last['net'].get('lo', {})
        resources['loopback_bytes'] = lo1.get('rx_bytes', 0) - lo0.get('rx_bytes', 0)
    return dict(run=str(run), checks=dict(checks), time=dict(sorted(cat.items())),
                llm=dict(llm), runner=runner, resources=resources)


def main():
    run = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
    out = analyse(run)
    (run / 'breakdown.json').write_text(json.dumps(out, indent=2))
    print('checks   ', out['checks'])
    r = out['runner']
    if r:
        print(f"runner    session {r['session_s']:.0f}s  traced {r['traced_s']:.0f}s  untraced {r['untraced_s']:.0f}s")
    print(f"{'category':<24}{'n':>7}{'incl s':>10}{'excl s':>10}")
    for k, v in sorted(out['time'].items(), key=lambda kv: -kv[1]['exclusive_s']):
        print(f"{k:<24}{v['n']:>7}{v['inclusive_s']:>10.1f}{v['exclusive_s']:>10.1f}")
    if out['llm']:
        print('llm      ', {k: round(v, 1) for k, v in sorted(out['llm'].items())})
    res = out['resources']
    if res:
        print(f"resources {res['samples']} samples over {res['span_s']:.0f}s, max gap {res['max_sample_gap_s']:.1f}s, "
              f"sampler p50 {res['sampler_cost_ms_p50']:.0f} ms")
        for g, v in sorted(res['groups'].items()):
            print(f"  {g:<8} minflt {v['minflt']:>10} majflt {v['majflt']:>7} cpu {(v['utime'] + v['stime']) / 100:>8.0f}s "
                  f"csw {v['vcsw']:>8}/{v['nvcsw']:<6} disk r/w {v['io_read_bytes'] / 2**20:.0f}/{v['io_write_bytes'] / 2**20:.0f} MiB "
                  f"rss peak {v['rss_peak_bytes'] / 2**30:.1f} GiB")
        if 'cgroup' in res:
            print('  cgroup  ', res['cgroup']['stat_delta'], res['cgroup'].get('events'))
    print('->', run / 'breakdown.json')


if __name__ == '__main__':
    main()
