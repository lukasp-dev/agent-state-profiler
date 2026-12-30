"""Per-event cost report: why an event happened, how long it took, what it used, what it changed.

    python -m agent_state_profiler.analysis.event_cost <run dir> [--op PREFIX ...] [--top N] [--out FILE]

Run by hand after a run (README's analysis table); prints a table and the longest events,
writes <run dir>/event_cost.json (or --out).

Default events (any that occur in the run): context summarization (letta.summarize),
memory updates and retrievals of every backend (memory.update.*, memory.retrieval.*),
Mem0 extraction (mem0.add), HippoRAG indexing / graph work (hipporag.index,
hipporag.graph.*). --op selects others by operation-name prefix.

For every occurrence:
  why       the call chain from the agent down to the event, across processes (e.g. runner
            memory.http > memory.retrieval.letta > letta.agent.step > letta.agent.llm >
            letta.summarize), the episode/turn it belongs to, and the trigger where the
            hooks know it (Letta: reply tokens over the context window vs. context overflow
            error, with token counts).
  time      wall time; whether the agent was blocked on it; the event's own time split into
            leaves exactly as critical_path.py does (LLM queue / prefill / decode / client,
            embedding, vector store, server Python, ...).
  llm       LLM calls inside it: count, prompt / completion tokens, vLLM queue/prefill/decode.
  resources over the event's interval, from resources.jsonl (1 s samples, pro rata, so
            short events get approximate values): CPU seconds, minor/major page faults,
            storage and syscall bytes, context switches per process group; RSS of the
            memory server before -> after; GPU utilisation mean; vLLM KV-cache use before ->
            after; node/cgroup reclaim (pgscan/pgsteal) in the interval.
  gpu       with nsys reports (ASP_NSYS=1): GPU busy time and H2D / D2H bytes in the interval.
  effect    what the hooks recorded as changed (summarization: messages / tokens before ->
            after; HippoRAG: graph nodes / edges / embeddings before -> after; Mem0:
            ADD / UPDATE / DELETE / NONE counts).

Then an aggregate per operation: count, total and share of session time, mean / p50 / p90,
and summed tokens and resources.
"""
import argparse
import bisect
import json
import statistics
from collections import defaultdict
from pathlib import Path

from agent_state_profiler.analysis.gpu_transfers import export, overlap, read_gpu
from agent_state_profiler.analysis.run_files import load_resource_samples, load_trace_events
from agent_state_profiler.analysis.span_tree import NS_PER_S, attribute_time, build_span_tree, event_time

DEFAULT_OPS = ('letta.summarize', 'memory.update.', 'memory.retrieval.', 'mem0.add', 'hipporag.index',
               'hipporag.graph.')
COUNTERS = ('utime', 'stime', 'minflt', 'majflt', 'vcsw', 'nvcsw')
IO = ('read_bytes', 'write_bytes', 'rchar', 'wchar')
NODE_RECLAIM = ('pgscan_kswapd', 'pgscan_direct', 'pgsteal_kswapd', 'pgsteal_direct', 'pgmajfault',
                'workingset_refault_file', 'workingset_refault_anon')
CGROUP_RECLAIM = ('pgscan', 'pgsteal', 'pgmajfault', 'workingset_refault_file')
# the run-time labeler's GPU is not the workload's ('classifier': its name in runs before 2026-12-02)
LABELER_GROUPS = ('labeler', 'classifier')
CLOCK_TICKS_PER_S = 100        # USER_HZ of the utime / stime counters
APPROX_BELOW_NS = 2 * 1e9      # events shorter than two samples get approximate resource values
COPY_KEYS = {'Host to Device': 'h2d_bytes', 'Device to Host': 'd2h_bytes'}
MIB = 2 ** 20


class Resources:
    """resources.jsonl samples, read once; window() gives an event's share of them."""

    def __init__(self, run):
        self.samples = load_resource_samples(run)
        self.times = [r['mono_ns'] for r in self.samples]
        self.clk = CLOCK_TICKS_PER_S

    def _idx(self, t):
        return bisect.bisect_right(self.times, t) - 1

    def nearest(self, t):
        """The last sample at or before t (the first one for an earlier t)."""
        i = max(0, min(len(self.samples) - 1, self._idx(t)))
        return self.samples[i] if self.samples else None

    @staticmethod
    def _add_process_deltas(groups, r0, r1, frac):
        for pid, p1 in r1['procs'].items():
            p0 = r0['procs'].get(pid)
            if not p0 or p0.get('start_ticks') != p1.get('start_ticks'):
                continue
            g = groups[p1['group']]
            for f in COUNTERS:
                g[f] += ((p1.get(f) or 0) - (p0.get(f) or 0)) * frac
            for f in IO:
                g['io_' + f] += ((p1.get('io') or {}).get(f, 0) - (p0.get('io') or {}).get(f, 0)) * frac

    @staticmethod
    def _add_reclaim_deltas(node, r0, r1, frac):
        for k in NODE_RECLAIM:
            if k in r1['vmstat']:
                node[k] += (r1['vmstat'][k] - r0['vmstat'].get(k, 0)) * frac
        c0, c1 = (r0.get('cgroup') or {}).get('stat', {}), (r1.get('cgroup') or {}).get('stat', {})
        for k in CGROUP_RECLAIM:
            if k in c1:
                node['cgroup_' + k] += (c1[k] - c0.get(k, 0)) * frac

    @staticmethod
    def _workload_gpus(sample):
        """The sample's GPUs, without the one the run-time labeler runs on."""
        procs = sample['procs']
        for gpu in sample.get('gpu') or []:
            if any((procs.get(str(p)) or procs.get(p) or {}).get('group') in LABELER_GROUPS
                   for p in (gpu.get('procs') or {})):
                continue
            yield gpu

    def window(self, a, b):
        """Pro-rata counter deltas per group over [a, b], plus point values at a and b."""
        if len(self.samples) < 2 or b <= self.times[0] or a >= self.times[-1]:
            return None
        groups = defaultdict(lambda: defaultdict(float))
        node = defaultdict(float)
        gpu_util, n_gpu = 0.0, 0
        i = max(0, self._idx(a))
        while i + 1 < len(self.samples) and self.times[i] < b:
            r0, r1 = self.samples[i], self.samples[i + 1]
            span = r1['mono_ns'] - r0['mono_ns']
            frac = max(0, min(b, r1['mono_ns']) - max(a, r0['mono_ns'])) / span if span else 0
            if frac > 0:
                self._add_process_deltas(groups, r0, r1, frac)
                self._add_reclaim_deltas(node, r0, r1, frac)
                for gpu in self._workload_gpus(r1):
                    if 'util' in gpu:
                        gpu_util += gpu['util'] * frac
                        n_gpu += frac
            i += 1
        out = {g: {k: round(v, 1) for k, v in d.items() if v} for g, d in groups.items()}
        for d in out.values():
            if 'utime' in d or 'stime' in d:
                d['cpu_s'] = round((d.pop('utime', 0) + d.pop('stime', 0)) / self.clk, 2)
        s0, s1 = self.nearest(a), self.nearest(b)
        return dict(groups=out, node={k: round(v, 1) for k, v in node.items() if v},
                    gpu_util_mean=round(gpu_util / n_gpu, 1) if n_gpu else None,
                    memory_rss_mib=[round(_group_rss(s0, 'memory') / MIB, 1), round(_group_rss(s1, 'memory') / MIB, 1)],
                    kv_cache_usage=[_llm_kv_usage(s0), _llm_kv_usage(s1)],
                    approx=(b - a) < APPROX_BELOW_NS)


def _group_rss(sample, group):
    return sum(p.get('rss', 0) for p in sample['procs'].values() if p['group'] == group)


def _llm_kv_usage(sample):
    return ((sample.get('vllm') or {}).get('llm') or {}).get('kv_cache_usage_perc')


class GPU:
    """GPU busy time and copies of the LLM server's nsys report (wall-clock ns), when there is one."""

    def __init__(self, run):
        self.busy, self.copies, self.starts = [], [], []
        for rep in sorted(run.glob('nsys-llm*.nsys-rep')):
            try:
                g = read_gpu(export(rep))
            except Exception:
                continue
            self.busy = g['busy']
            self.copies = sorted(g['copies'])
            self.starts = [c[0] for c in self.copies]

    def window(self, a_wall, b_wall):
        if not self.busy:
            return None
        out = {'gpu_busy_s': overlap(self.busy, a_wall, b_wall) / NS_PER_S}
        i = bisect.bisect_left(self.starts, a_wall)
        while i < len(self.copies) and self.copies[i][0] < b_wall:
            key = COPY_KEYS.get(self.copies[i][3], 'other_copy_bytes')
            out[key] = out.get(key, 0) + self.copies[i][2]
            i += 1
        return out


def ancestry(n, nodes):
    """The chain of spans from the outermost caller down to n."""
    chain = []
    cur = n
    while cur is not None:
        chain.append(cur)
        cur = nodes.get(cur.get('parent'))
    return list(reversed(chain))


def _summarize_trigger(parent):
    if parent and parent['op'] == 'letta.agent.llm':
        state = parent.get('state') or {}
        return dict(reason='LLM reply tokens exceeded the context window (checked after the reply)',
                    reply_total_tokens=state.get('total_tokens'),
                    context_window=state.get('context_window'))
    if parent and parent['op'] == 'letta.agent.inner_step':
        return dict(reason='context-overflow error from the LLM; summarize, then retry the step')
    return dict(reason=f"called from {parent['op'] if parent else '?'}")


def trigger(n, chain, nodes):
    """Why the event happened, as far as the trace can tell."""
    op = n['op']
    parent = chain[-2] if len(chain) > 1 else None
    why = {}
    if op == 'letta.summarize':
        why.update(_summarize_trigger(parent))
    elif op.startswith(('memory.update.', 'mem0.add', 'hipporag.index')):
        why['reason'] = 'the agent wrote a chunk to memory'
    elif op.startswith('memory.retrieval.'):
        why['reason'] = 'the agent asked memory for context for its next prompt'
    runner = next((c for c in chain if c.get('step') is not None or c.get('turn') is not None), None)
    if runner:
        why['episode_step'], why['turn'] = runner.get('step'), runner.get('turn')
    return why


def subtree_llm(n, kids):
    """LLM calls in n's subtree: count, tokens and vLLM phase seconds."""
    out = defaultdict(float)
    stack = [n]
    while stack:
        c = stack.pop()
        stack.extend(kids.get(c['id'], ()))
        if c['kind'] == 'action' and c['op'].startswith('LLM.'):
            out['calls'] += 1
            usage = c.get('usage') or {}
            out['prompt_tokens'] += usage.get('prompt_tokens') or 0
            out['completion_tokens'] += usage.get('completion_tokens') or 0
            for phase in ('queue', 'prefill', 'decode'):
                v = (c.get('vllm') or {}).get(f'request_{phase}_time_seconds_sum')
                if v is not None:
                    out[f'vllm_{phase}_s'] += v
    return {k: round(v, 3) for k, v in out.items()}


def _leaf_seconds(n, kids, roles):
    segs = []
    attribute_time(n, n['t0'], n['t1'], 1.0, kids, roles, segs, None)
    leaves = defaultdict(float)
    for s0, s1, w, label, role, via in segs:
        leaves[label] += (s1 - s0) * w / NS_PER_S
    return dict(sorted(((k, round(v, 3)) for k, v in leaves.items()), key=lambda kv: -kv[1]))


def _aggregate(rows, session_s):
    """Per operation: count, total / mean / percentile seconds, share of the session, LLM sums."""
    agg = {}
    by_op = defaultdict(list)
    for r in rows:
        by_op[r['op']].append(r)
    for op, rs in by_op.items():
        d = sorted(r['dur_s'] for r in rs)
        tokens = defaultdict(float)
        for r in rs:
            for k, v in r['llm'].items():
                tokens[k] += v
        agg[op] = dict(n=len(rs), total_s=round(sum(d), 2),
                       share_of_session=round(sum(d) / session_s, 4) if session_s else None,
                       mean_s=round(statistics.mean(d), 3), p50_s=round(d[len(d) // 2], 3),
                       p90_s=round(d[min(len(d) - 1, int(len(d) * 0.9))], 3), max_s=round(d[-1], 3),
                       llm={k: round(v, 2) for k, v in tokens.items()})
    return agg


def analyse(run, ops, top):
    events = load_trace_events(run)
    nodes, kids, roles = build_span_tree(events)
    # mono <-> wall offset (same host), for nsys alignment
    mono_to_wall = next((e['time_ns'] - e['mono_ns'] for e in events if 'mono_ns' in e), 0)
    res, gpu = Resources(run), GPU(run)
    sess = [e for e in events if e['kind'] in ('session_start', 'session_end')]
    session_s = (max(map(event_time, sess)) - min(map(event_time, sess))) / NS_PER_S if sess else None
    picked = [n for n in nodes.values() if n['kind'] == 'action' and n['op'].startswith(tuple(ops))]
    # don't double count: flag events nested inside another picked event
    picked_ids = {n['id'] for n in picked}
    rows = []
    for n in sorted(picked, key=lambda n: n['t0']):
        chain = ancestry(n, nodes)
        a, b = n['t0'], n['t1']
        rows.append(dict(
            id=n['id'], op=n['op'], start_s=(a - min(map(event_time, sess))) / NS_PER_S if sess else None,
            dur_s=(b - a) / NS_PER_S, nested_in_other_event=any(c['id'] in picked_ids for c in chain[:-1]),
            agent_blocked=roles.get(chain[0]['pid']) == 'runner',   # reached from the agent's synchronous call
            why=dict(chain=[f"{roles.get(c['pid'], c['pid'])}:{c['op']}" for c in chain], **trigger(n, chain, nodes)),
            time=_leaf_seconds(n, kids, roles),
            llm=subtree_llm(n, kids),
            resources=res.window(a, b) if res.samples else None,
            gpu=gpu.window(a + mono_to_wall, b + mono_to_wall),
            effect=n.get('state')))
    return dict(run=str(run), session_s=session_s, ops=list(ops), aggregate=_aggregate(rows, session_s),
                events=rows, top=sorted(rows, key=lambda r: -r['dur_s'])[:top])


def _format_resources(rs):
    g = rs['groups'].get('memory', {})
    lines = [f"  res    memory-server cpu {g.get('cpu_s', 0)}s minflt {g.get('minflt', 0):.0f} majflt {g.get('majflt', 0):.0f}"
             f" disk r/w {g.get('io_read_bytes', 0) / MIB:.1f}/{g.get('io_write_bytes', 0) / MIB:.1f} MiB"
             f" rss {rs['memory_rss_mib'][0]}->{rs['memory_rss_mib'][1]} MiB | gpu util {rs['gpu_util_mean']}%"
             f" | kv {rs['kv_cache_usage'][0]}->{rs['kv_cache_usage'][1]}"
             + (' (approx: < 2 s)' if rs['approx'] else '')]
    if rs['node']:
        lines.append('         node/cgroup ' + ', '.join(f'{k} {v:.0f}' for k, v in rs['node'].items()))
    return lines


def fmt_event(r):
    lines = [f"--- {r['op']} {r['dur_s']:.2f}s at +{r['start_s']:.0f}s ({r['id']})"
             + ('  [agent blocked]' if r['agent_blocked'] else '')]
    why = dict(r['why'])
    lines.append('  why    ' + ' > '.join(why.pop('chain')))
    if why:
        lines.append('         ' + ', '.join(f'{k}={v}' for k, v in why.items()))
    lines.append('  time   ' + ', '.join(f'{k} {v:.2f}s' for k, v in list(r['time'].items())[:6]))
    if r['llm']:
        lines.append('  llm    ' + ', '.join(f'{k} {v:g}' for k, v in r['llm'].items()))
    if r['resources']:
        lines += _format_resources(r['resources'])
    if r['gpu']:
        lines.append('  gpu    ' + ', '.join(f'{k} {v:.3g}' for k, v in r['gpu'].items()))
    if r['effect']:
        lines.append('  effect ' + json.dumps(r['effect']))
    return '\n'.join(lines)


def print_report(out, dest):
    print(f"session {out['session_s']:.0f}s" if out['session_s'] else 'session ?')
    print(f"{'operation':<34}{'n':>5}{'total s':>9}{'share':>7}{'mean':>7}{'p90':>7}{'max':>7}  llm")
    for op, d in sorted(out['aggregate'].items(), key=lambda kv: -kv[1]['total_s']):
        share = f"{d['share_of_session']:.1%}" if d['share_of_session'] is not None else '-'
        print(f"{op:<34}{d['n']:>5}{d['total_s']:>9.1f}{share:>7}{d['mean_s']:>7.2f}{d['p90_s']:>7.2f}{d['max_s']:>7.2f}  "
              + ', '.join(f'{k} {v:g}' for k, v in d['llm'].items()))
    summarizations = [r for r in out['events'] if r['op'] == 'letta.summarize']
    shown = {r['id'] for r in out['top']}
    print(f"\nlongest {len(out['top'])} events"
          + (f" + all {len(summarizations)} summarizations" if summarizations else '') + ':')
    for r in out['top'] + [r for r in summarizations if r['id'] not in shown]:
        print(fmt_event(r))
    print('->', dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('--op', action='append', help='operation-name prefix (repeatable); default: see above')
    ap.add_argument('--top', type=int, default=5, help='longest events to print in full (all are in the JSON)')
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    out = analyse(a.run, tuple(a.op) if a.op else DEFAULT_OPS, a.top)
    dest = a.out or a.run / 'event_cost.json'
    dest.write_text(json.dumps(out, indent=2, default=str))
    print_report(out, dest)


if __name__ == '__main__':
    main()
