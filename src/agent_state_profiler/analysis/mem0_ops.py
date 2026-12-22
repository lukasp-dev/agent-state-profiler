"""What the machine was doing while each Mem0 operation ran: one record per mem0.add /
mem0.search, with its internal steps and the GPU / memory / CPU samples of the same interval.

    python -m agent_state_profiler.analysis.mem0_ops <run dir> [--out FILE] [--pad S]

Output (default <run dir>/mem0_ops.json): {"hardware": ..., "ops": [...]}. hardware is
analysis/hardware.py's record of the machine (GPU model and memory, cores, RAM, each vLLM
server's KV cache), so the series below can be read against the whole. ops is a list of
operations, each with
  op, step, t0 / t1 (start / end, s since the run's first traced action), wall (start, ns since
  the epoch), dur_s, facts (add / update / ...)
  actions   every traced action of any process that started during the operation, per
            operation and process: count, total time, own time (minus its children), p50 /
            p90 / max duration
  tree      every action inside the operation (any depth) with its depth, times and
            details; LLM calls also carry 'parts': vLLM queue / prefill / decode and the
            output's facts or memory items (estimated times, see llm_parts)
  mem0_own_s  time spent in Mem0's own code: the own time of mem0.add / _add_to_vector_store
            (and the server's memory.update wrapper), i.e. outside LLM, embedding, vector
            store and history calls
  spans     its sub-actions in time order: Mem0's LLM calls (role 'extract' for the first call
            of an add - fact extraction - and 'update' for the following ones - the decision
            to add / update / delete), embeddings, vector-store calls, history writes; each
            with start / end relative to the operation, tokens and vLLM prefill / decode time
  series    resources.jsonl samples from --pad (3) s before to --pad s after the operation,
            relative times, with
              gpu      util %, memory-bandwidth util %, memory used GB, power W, SM clock MHz,
                       PCIe rx / tx MB/s of the GPU that serves the LLM (the one running the
                       'llm' process group), plus memory used by each process group on it
              vllm     requests running / waiting, KV-cache use %, of the LLM server
              groups   per process group (memory = the Mem0 server, llm, embed, runner): CPU %
                       (one core = 100), RSS / PSS GB, minor / major page faults per s, IPC and
                       approximate DRAM traffic MB/s from LLC misses (user space only)
              node     MemAvailable / page cache GB; job cgroup memory GB
The sample period is the resource sampler's (ASP_RES_PERIOD_S, 1 s by default), so steps
shorter than that are seen only through their sums; set ASP_RES_PERIOD_S=0.2 for a run to
look closer.
"""
import argparse
import json
from pathlib import Path

from agent_state_profiler.analysis.hardware import hardware
from agent_state_profiler.analysis.turn_table import load

OPS = ('mem0.add', 'mem0.search')
SPAN_OPS = {'LLM.chat.completions.create': 'llm', 'mem0.embed': 'embed', 'qdrant.search': 'qdrant',
            'qdrant.insert': 'qdrant', 'qdrant.update': 'qdrant', 'qdrant.get': 'qdrant', 'qdrant.delete': 'qdrant',
            'mem0.sqlite.add_history': 'sqlite', 'mem0.sqlite.get_history': 'sqlite'}
GROUPS = ('memory', 'llm', 'embed', 'runner')
GB, MB = 2 ** 30, 1e6
CLIP = 600


def clip(x, n=CLIP):
    x = x if isinstance(x, str) else json.dumps(x, default=str, ensure_ascii=False)
    return x if len(x) <= n else x[:n] + f'... [{len(x)} chars]'


def detail(k):
    """What a Mem0 step was given and what it produced, from the traced arguments and result."""
    st, res = k.get('start_ev') or {}, k['end'].get('result')
    args, kw = st.get('args') or [], st.get('kwargs') or {}
    op = k['op']
    if op == 'LLM.chat.completions.create':
        msgs = kw.get('messages') or []
        sys_ = next((m.get('content') for m in msgs if m.get('role') == 'system'), '') or ''
        user = '\n\n'.join(str(m.get('content') or '') for m in msgs if m.get('role') != 'system')
        return dict(instruction=clip(sys_.split('\n\n')[0], 300), input=clip(user, 1500),
                    output=clip((res or {}).get('content') if isinstance(res, dict) else res, 3000))
    if op == 'mem0.embed':
        return dict(input=clip(args[0] if args else kw, 300))
    if op == 'qdrant.search':
        hits = [dict(id=h.get('id'), score=round(h.get('score') or 0, 3), text=clip((h.get('payload') or {}).get('data'), 300))
                for h in (res or []) if isinstance(h, dict)]
        return dict(input=clip(kw.get('query') or '', 300), hits=hits[:5])
    if op in ('qdrant.insert', 'qdrant.update'):
        pay = kw.get('payloads') or kw.get('payload') or (args[2] if len(args) > 2 else None)
        if isinstance(pay, list):
            pay = [p.get('data') if isinstance(p, dict) else p for p in pay]
        elif isinstance(pay, dict):
            pay = pay.get('data')
        return dict(ids=clip(kw.get('ids') or kw.get('vector_id') or (args[0] if args else None), 200), input=clip(pay, 600))
    if op in ('qdrant.get', 'qdrant.delete'):
        return dict(ids=clip(kw.get('vector_id') or (args[0] if args else None), 200))
    if op.startswith('mem0.sqlite.'):
        return dict(input=clip(args or kw, 600))
    return {}


MEM0_OWN = ('mem0.add', 'mem0._add_to_vector_store', 'memory.update.mem0', 'mem0.search', 'memory.retrieval.mem0')


def self_times(acts):
    """Each action's own time: its duration minus the union of its children's intervals."""
    kids = {}
    for a in acts.values():
        kids.setdefault(a['parent'], []).append(a)
    out = {}
    for aid, a in acts.items():
        iv = sorted((max(k['t0'], a['t0']), min(k['t1'], a['t1'])) for k in kids.get(aid, ()))
        covered, cur0, cur1 = 0, None, None
        for x0, x1 in iv:
            if x1 <= x0:
                continue
            if cur1 is None or x0 > cur1:
                if cur1 is not None:
                    covered += cur1 - cur0
                cur0, cur1 = x0, x1
            else:
                cur1 = max(cur1, x1)
        if cur1 is not None:
            covered += cur1 - cur0
        out[aid] = max(0.0, (a['t1'] - a['t0'] - covered) / 1e9)
    return out


def pid_groups(S):
    g = {}
    for r in S:
        for pid, pr in (r.get('procs') or {}).items():
            if pr.get('group'):
                g[str(pid)] = pr['group']
    return g


def action_table(acts, selft, groups, lo, hi):
    """Every traced action (any process) starting inside [lo, hi): per operation and process,
    count, total / own time and duration percentiles - the Resources tab's 'Actions in range'."""
    rows = {}
    for a in acts.values():
        if not (lo <= a['t0'] < hi):
            continue
        pid = str((a.get('start_ev') or {}).get('pid', ''))
        key = (a['op'], groups.get(pid, pid or '?'))
        rows.setdefault(key, []).append((a['dur'], selft.get(a['id'], 0.0)))
    out = []
    for (op, grp), v in rows.items():
        d = sorted(x for x, _ in v)

        def pct(q):
            return round(d[min(len(d) - 1, int(q * len(d)))], 4)
        out.append(dict(op=op, group=grp, n=len(d), total_s=round(sum(d), 4), self_s=round(sum(y for _, y in v), 4),
                        p50_s=pct(.5), p90_s=pct(.9), max_s=round(d[-1], 4)))
    return sorted(out, key=lambda r: -r['total_s'])


def llm_parts(k, base):
    """Bars inside one LLM call, relative to the operation start: vLLM queue / prefill / decode
    (from the server's own per-request timings, placed so decode ends when the call returns),
    and, inside decode, the parts of the output - each extracted fact, or each memory item of
    an update decision with its event - placed by their share of the output text. The part
    times are estimates (est=True): decode runs at a near-constant rate, but the exact time of
    each token is not recorded."""
    v = k['end'].get('vllm') or {}
    res = k['end'].get('result')
    out = (res.get('content') if isinstance(res, dict) else None) or ''
    end = (k['t1'] - base) / 1e9
    dec = v.get('request_decode_time_seconds_sum') or 0.0
    pre = v.get('request_prefill_time_seconds_sum') or 0.0
    q = v.get('request_queue_time_seconds_sum') or 0.0
    bars = []
    d0 = max((k['t0'] - base) / 1e9, end - dec)
    p0 = max((k['t0'] - base) / 1e9, d0 - pre)
    if q > 0.001:
        bars.append(dict(name='queue', kind='queue', start=round(max((k['t0'] - base) / 1e9, p0 - q), 4), end=round(p0, 4)))
    if pre:
        bars.append(dict(name='prefill', kind='prefill', start=round(p0, 4), end=round(d0, 4)))
    if dec:
        bars.append(dict(name='decode', kind='decode', start=round(d0, 4), end=round(end, 4)))
    items, key = [], None
    try:
        j = json.loads(out)
        if isinstance(j, dict) and isinstance(j.get('memory'), list):
            items, key = j['memory'], 'memory'
        elif isinstance(j, dict) and isinstance(j.get('facts'), list):
            items, key = j['facts'], 'facts'
    except ValueError:
        pass
    if items and dec and out:
        pos, n = 0, len(out)
        for it in items:
            text = it.get('text') if isinstance(it, dict) else str(it)
            if not text:
                continue
            frag = json.dumps(text, ensure_ascii=False)[1:-1][:40]
            i = out.find(frag, pos)
            if i < 0:
                continue
            j_end = out.find('}', i) if isinstance(it, dict) else i + len(json.dumps(text, ensure_ascii=False)) - 2
            j_end = (j_end + 1) if j_end >= 0 else i + len(text)
            ev = it.get('event') if isinstance(it, dict) else 'fact'
            bars.append(dict(name=f'{ev}: {clip(text, 120)}', kind=f'item_{str(ev).lower()}', est=True,
                             start=round(d0 + dec * i / n, 4), end=round(d0 + dec * min(n, j_end) / n, 4),
                             text=clip(text, 400), event=ev, old=clip(it.get('old_memory'), 400) if isinstance(it, dict) and it.get('old_memory') else None))
            pos = i + len(frag)
    return bars


def tree(acts, a, groups):
    """Every action inside operation a (its sub-actions, any depth), with depth and details."""
    kids = {}
    for x in acts.values():
        kids.setdefault(x['parent'], []).append(x)
    out, todo = [], [(a, 0)]
    while todo:
        x, depth = todo.pop()
        pid = str((x.get('start_ev') or {}).get('pid', ''))
        node = dict(id=x['id'], op=x['op'], group=groups.get(pid, pid), depth=depth,
                    start=round((x['t0'] - a['t0']) / 1e9, 4), end=round((x['t1'] - a['t0']) / 1e9, 4))
        try:
            node.update(detail(x))
        except Exception:
            pass
        if x['op'] == 'LLM.chat.completions.create':
            node['parts'] = llm_parts(x, a['t0'])
        out.append(node)
        for k in sorted(kids.get(x['id'], ()), key=lambda y: y['t0'], reverse=True):
            todo.append((k, depth + 1))
    return out


def descendants(acts, root):
    kids = {}
    for a in acts.values():
        kids.setdefault(a['parent'], []).append(a)
    out, todo = [], [root['id']]
    while todo:
        for k in kids.get(todo.pop(), []):
            out.append(k)
            todo.append(k['id'])
    return out


def samples(run):
    p = Path(run) / 'resources.jsonl'
    out, meta = [], {}
    if not p.exists():
        return out, meta
    for line in open(p):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get('kind') == 'res_sample':
            out.append(r)
        elif r.get('kind') == 'res_meta':
            meta = r
    return out, meta


def series(S, i0, i1, clk, gpu_idx, t_ref):
    """Rates from consecutive samples S[i0-1..i1]."""
    rows = []
    for i in range(max(1, i0), min(len(S), i1 + 1)):
        r, p = S[i], S[i - 1]
        dt = (r['mono_ns'] - p['mono_ns']) / 1e9 or 1.0
        row = dict(t=round((r['mono_ns'] - t_ref) / 1e9, 2))
        g = next((x for x in r.get('gpu') or [] if x.get('index') == gpu_idx), None)
        if g:
            pids_by_group = {}
            for pid, pr in (r.get('procs') or {}).items():
                pids_by_group.setdefault(pr.get('group'), set()).add(str(pid))
            gp = {str(k): v for k, v in (g.get('procs') or {}).items()}
            row['gpu'] = dict(util=g.get('util'), mem_util=g.get('mem_util'),
                              mem_gb=round((g.get('mem_used') or 0) / GB, 2),
                              power_w=round((g.get('power_mw') or 0) / 1e3), sm_mhz=g.get('sm_clock'),
                              pcie_rx_mbs=round((g.get('pcie_rx_kbps') or 0) * 1024 / MB, 1) if g.get('pcie_rx_kbps') is not None else None,
                              pcie_tx_mbs=round((g.get('pcie_tx_kbps') or 0) * 1024 / MB, 1) if g.get('pcie_tx_kbps') is not None else None,
                              by_group_gb={grp: round(sum(gp.get(pid, 0) for pid in pids) / GB, 2)
                                           for grp, pids in pids_by_group.items() if any(pid in gp for pid in pids)})
        v = (r.get('vllm') or {}).get('llm') or {}
        row['vllm'] = dict(running=v.get('num_requests_running'), waiting=v.get('num_requests_waiting'),
                           kv_pct=round(100 * (v.get('kv_cache_usage_perc') or 0), 2))
        grp = {}
        for name in GROUPS:
            cur = [pr for pr in (r.get('procs') or {}).values() if pr.get('group') == name]
            if not cur:
                continue
            prev = {pid: pr for pid, pr in (p.get('procs') or {}).items() if pr.get('group') == name}
            now = {pid: pr for pid, pr in (r.get('procs') or {}).items() if pr.get('group') == name}

            def rate(f):
                return sum(max(0, now[k].get(f, 0) - prev[k].get(f, 0)) for k in now if k in prev) / dt
            hw, hwp = (r.get('hw') or {}).get(name) or {}, (p.get('hw') or {}).get(name) or {}
            grp[name] = dict(cpu_pct=round(100 * (rate('utime') + rate('stime')) / clk, 1),
                             rss_gb=round(sum(x.get('rss', 0) for x in cur) / GB, 2),
                             pss_gb=round(sum(x.get('pss', 0) for x in cur) / GB, 2) if any('pss' in x for x in cur) else None,
                             minflt_s=round(rate('minflt')), majflt_s=round(rate('majflt')),
                             ipc=hw.get('ipc'),
                             dram_mbs=round(hw.get('approx_llc_miss_bytes', 0) / dt / MB, 1) if hw else None)
        row['groups'] = grp
        mi, cg = r.get('meminfo') or {}, r.get('cgroup') or {}
        row['node'] = dict(avail_gb=round(mi.get('MemAvailable', 0) / GB, 1), cached_gb=round(mi.get('Cached', 0) / GB, 1),
                           cgroup_gb=round((cg.get('current') or 0) / GB, 2))
        rows.append(row)
    return rows


def ops(run, pad=3.0):
    acts, _ = load(run)
    if not acts:
        return []
    t_first = min(a['t0'] for a in acts.values())
    S, meta = samples(run)
    clk = meta.get('clk_tck') or 100
    gpu_idx = None
    for r in S:                         # the GPU running the 'llm' group
        llm_pids = {str(pid) for pid, pr in (r.get('procs') or {}).items() if pr.get('group') == 'llm'}
        for g in r.get('gpu') or []:
            if llm_pids & {str(k) for k in (g.get('procs') or {})}:
                gpu_idx = g['index']
                break
        if gpu_idx is not None:
            break
    times = [r['mono_ns'] for r in S]
    selft, groups = self_times(acts), pid_groups(S)
    # Mem0 calls carry no episode step: take it from the agent turn running at that time
    turns = sorted((x['t0'], x['ctx'].get('episode_step')) for x in acts.values() if x['op'] == 'agent.generate_action')
    from bisect import bisect_left, bisect_right
    out = []
    for a in sorted((x for x in acts.values() if x['op'] in OPS), key=lambda x: x['t0']):
        spans, n_llm = [], 0
        for k in sorted(descendants(acts, a), key=lambda x: x['t0']):
            kind = SPAN_OPS.get(k['op'])
            if not kind:
                continue
            s = dict(kind=kind, op=k['op'], start=round((k['t0'] - a['t0']) / 1e9, 3), end=round((k['t1'] - a['t0']) / 1e9, 3))
            try:
                s.update(detail(k))
            except Exception as e:                  # never lose the step for a field it lacks
                s['detail_error'] = repr(e)
            if kind == 'llm':
                n_llm += 1
                s['role'] = 'extract' if (a['op'] == 'mem0.add' and n_llm == 1) else 'update'
                res = k['end'].get('result')
                u = (res.get('usage') or {}) if isinstance(res, dict) else {}
                v = k['end'].get('vllm') or {}
                s.update(ptok=u.get('prompt_tokens'), ctok=u.get('completion_tokens'),
                         prefill_s=v.get('request_prefill_time_seconds_sum'), decode_s=v.get('request_decode_time_seconds_sum'),
                         ttft_s=v.get('time_to_first_token_seconds_sum'), cached=v.get('prefix_cache_hits_total'))
            spans.append(s)
        facts = {}
        res = a['end'].get('result')
        for m in (res.get('results') if isinstance(res, dict) else None) or []:
            ev = str(m.get('event', '')).lower()
            facts[ev] = facts.get(ev, 0) + 1
        lo, hi = a['t0'] - int(pad * 1e9), a['t1'] + int(pad * 1e9)
        i0, i1 = bisect_left(times, lo), bisect_right(times, hi) - 1
        step = a['ctx'].get('episode_step')
        if step is None:
            prior = [st for t, st in turns if t <= a['t0']]
            step = prior[-1] if prior else None
        kw = (a.get('start_ev') or {}).get('kwargs') or {}
        given = kw.get('messages') or kw.get('query') or (a.get('start_ev') or {}).get('args')
        if isinstance(given, list):
            given = '\n\n'.join(str(m.get('content') if isinstance(m, dict) else m) for m in given)
        changes = [dict(event=m.get('event'), memory=clip(m.get('memory'), 400), previous=clip(m.get('previous_memory'), 400)
                        if m.get('previous_memory') else None)
                   for m in ((res.get('results') if isinstance(res, dict) else None) or [])]
        out.append(dict(op=a['op'], step=step, t0=round((a['t0'] - t_first) / 1e9, 2),
                        t1=round((a['t1'] - t_first) / 1e9, 2), wall=a.get('wall'),
                        dur_s=round(a['dur'], 2), facts=facts, input=clip(given or '', 4000), changes=changes,
                        actions=action_table(acts, selft, groups, a['t0'], a['t1']),
                        tree=tree(acts, a, groups),
                        mem0_own_s=round(sum(selft.get(x['id'], 0.0) for x in [a] + descendants(acts, a)
                                             if x['op'] in MEM0_OWN), 4),
                        spans=spans, gpu_index=gpu_idx,
                        series=series(S, i0, i1, clk, gpu_idx, a['t0']) if S else []))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--pad', type=float, default=3.0)
    a = ap.parse_args()
    res = ops(a.run, a.pad)
    if not res:
        raise SystemExit(f'{a.run}: no Mem0 operations in the trace')
    (a.out or a.run / 'mem0_ops.json').write_text(json.dumps(dict(hardware=hardware(a.run), ops=res), separators=(',', ':')))
    adds = [o for o in res if o['op'] == 'mem0.add']
    print(f'{len(res)} Mem0 operations ({len(adds)} add), {sum(len(o["series"]) for o in res)} samples '
          f'-> {a.out or a.run / "mem0_ops.json"}')
    for o in adds[:30]:
        llm = [s for s in o['spans'] if s['kind'] == 'llm']
        g = [x['gpu']['util'] for x in o['series'] if x.get('gpu') and 0 <= x['t'] <= o['dur_s']]
        m = [x['groups'].get('memory', {}).get('rss_gb') for x in o['series'] if 'memory' in x.get('groups', {})]
        print(f"  step {o['step']}  t0 {o['t0']:7.1f}s  {o['dur_s']:6.1f}s  llm {len(llm)} "
              f"({sum(s['ctok'] or 0 for s in llm)} out tok)  facts {o['facts']}  "
              f"gpu util mean {sum(g) / len(g) if g else 0:.0f}%  mem0 rss max {max(m) if m else 0:.2f} GB")


if __name__ == '__main__':
    main()
