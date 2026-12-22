"""GPU activity and host<->device transfers from the nsys reports of a run (ASP_NSYS=1),
matched to the traced LLM / embedding calls.

    python -m agent_state_profiler.analysis.gpu_transfers <run dir>     # prints, writes gpu_transfers.json

For each $OUT/nsys-<server>.nsys-rep (exported once to .sqlite with ASP_NSYS_BIN or nsys):

  totals     inside the capture window: GPU busy time (union of kernels, CUDA-graph
             launches, memcpy, memset), memcpy count / bytes / time per direction
             (HtoD, DtoH, DtoD, ...), memsets.
  per call   for every traced call served by that server (LLM.* for 'llm', embedding.*
             for 'embed'): GPU busy, idle-on-GPU (call time the GPU was not working:
             HTTP, scheduling, sampling sync, detokenization), H2D / D2H bytes and time.
             Summed per caller (agent vs memory server).
  outside    GPU work outside any traced call (other clients, warm-up); should be ~0.

Clock: nsys table timestamps are ns since the session start, whose wall-clock time is
TARGET_INFO_SESSION_START_TIME.utcEpochNs; trace events carry time_ns (wall clock) on
the same host. Checked to a few microseconds.
"""
import json
import os
import sqlite3
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from agent_state_profiler.analysis.critical_path import load, roles_of
from agent_state_profiler.opnames import canon


def export(rep):
    db = rep.with_suffix('.sqlite')
    if db.exists() and db.stat().st_mtime >= rep.stat().st_mtime:
        return db
    nsys = os.environ.get('ASP_NSYS_BIN', 'nsys')
    subprocess.run([nsys, 'export', '--type', 'sqlite', '--force-overwrite', 'true', '-o', str(db), str(rep)],
                   check=True, stdout=subprocess.DEVNULL)
    return db


def tables(c):
    return {r[0] for r in c.execute("select name from sqlite_master where type='table'")}


def union(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def overlap(merged, a, b):
    """Total length of merged (sorted, disjoint) intervals inside [a, b]."""
    import bisect
    i = bisect.bisect_left(merged, [a, a]) - 1
    tot = 0
    for s, e in merged[max(i, 0):]:
        if s >= b:
            break
        tot += max(0, min(b, e) - max(a, s))
    return tot


def read_gpu(db):
    c = sqlite3.connect(db)
    t = tables(c)
    utc0 = c.execute('select utcEpochNs from TARGET_INFO_SESSION_START_TIME').fetchone()[0]
    busy = []
    kern = []
    if 'CUPTI_ACTIVITY_KIND_KERNEL' in t:
        kern = c.execute('select start, end from CUPTI_ACTIVITY_KIND_KERNEL').fetchall()
    busy += kern
    graphs = []
    for name in t:
        if 'GRAPH_TRACE' in name:
            cols = [r[1] for r in c.execute(f'pragma table_info({name})')]
            if 'start' in cols and 'end' in cols:
                graphs += c.execute(f'select start, end from {name}').fetchall()
    busy += graphs
    kinds = {}
    if 'ENUM_CUDA_MEMCPY_OPER' in t:
        cols = [r[1] for r in c.execute('pragma table_info(ENUM_CUDA_MEMCPY_OPER)')]
        lab = 'label' if 'label' in cols else 'name'
        kinds = dict(c.execute(f'select id, {lab} from ENUM_CUDA_MEMCPY_OPER').fetchall())
    copies = []
    if 'CUPTI_ACTIVITY_KIND_MEMCPY' in t:
        copies = [(s, e, b, kinds.get(k, str(k))) for s, e, b, k in
                  c.execute('select start, end, bytes, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY')]
    busy += [(s, e) for s, e, _, _ in copies]
    sets = []
    if 'CUPTI_ACTIVITY_KIND_MEMSET' in t:
        sets = c.execute('select start, end, bytes from CUPTI_ACTIVITY_KIND_MEMSET').fetchall()
    busy += [(s, e) for s, e, _ in sets]
    shift = lambda iv: [(a + utc0, b + utc0) for a, b in iv]
    return dict(utc0=utc0, kernels=len(kern), graphs=len(graphs), busy=union(shift(busy)),
                copies=[(s + utc0, e + utc0, b, k) for s, e, b, k in copies],
                memsets=[(s + utc0, e + utc0, b) for s, e, b in sets])


def calls_for(server, events):
    roles = roles_of(events)
    starts, calls = {}, []
    want = 'LLM.' if server == 'llm' else 'embedding.'
    for e in events:
        if e['kind'] == 'action_start' and (canon(e.get('operation')) or '').startswith(want):
            starts[e['action_id']] = e
        elif e['kind'] in ('action_end', 'action_error') and e.get('action_id') in starts:
            s = starts.pop(e['action_id'])
            caller = 'memory' if roles.get(s['pid']) == 'memory' else 'agent'
            if server == 'embed':
                caller = roles.get(s['pid'], 'other')
            calls.append(dict(id=s['action_id'], caller=caller, t0=s['time_ns'], t1=e['time_ns']))
    return sorted(calls, key=lambda c: c['t0'])


def analyse(run):
    events = load(run)
    out = {}
    for rep in sorted(run.glob('nsys-*.nsys-rep')):
        server = rep.stem.removeprefix('nsys-')
        g = read_gpu(export(rep))
        busy = g['busy']
        if not busy:
            out[server] = {'note': 'no GPU activity captured (window not opened?)'}
            continue
        w0, w1 = busy[0][0], busy[-1][1]
        by_kind = defaultdict(lambda: dict(n=0, bytes=0, time_s=0.0))
        for s, e, b, k in g['copies']:
            d = by_kind[k]
            d['n'] += 1
            d['bytes'] += b
            d['time_s'] += (e - s) / 1e9
        calls = calls_for(server, events)
        copies = sorted(g['copies'])
        import bisect
        starts = [c[0] for c in copies]
        per_call, per_caller = [], defaultdict(lambda: defaultdict(float))
        in_calls = []
        for c in calls:
            a, b = c['t0'], c['t1']
            gb = overlap(busy, a, b)
            row = dict(id=c['id'], caller=c['caller'], dur_s=(b - a) / 1e9, gpu_busy_s=gb / 1e9,
                       gpu_idle_s=(b - a - gb) / 1e9)
            i = bisect.bisect_left(starts, a)
            while i < len(copies) and copies[i][0] < b:
                s, e, by, k = copies[i]
                key = {'Host to Device': 'h2d', 'Device to Host': 'd2h', 'Device to Device': 'd2d'}.get(k, k)
                row[f'{key}_bytes'] = row.get(f'{key}_bytes', 0) + by
                row[f'{key}_s'] = row.get(f'{key}_s', 0) + (e - s) / 1e9
                i += 1
            per_call.append(row)
            in_calls.append((a, b))
            for k, v in row.items():
                if isinstance(v, (int, float)):
                    per_caller[c['caller']][k] += v
            per_caller[c['caller']]['calls'] += 1
        call_union = union(in_calls)
        busy_total = sum(b - a for a, b in busy)
        busy_in_calls = sum(overlap(call_union, a, b) for a, b in busy)
        out[server] = dict(
            window_s=(w1 - w0) / 1e9, kernels=g['kernels'], graph_launches=g['graphs'],
            gpu_busy_s=busy_total / 1e9, gpu_busy_frac_of_window=round(busy_total / max(1, w1 - w0), 4),
            memcpy=dict(by_kind), memset=dict(n=len(g['memsets']), bytes=sum(m[2] for m in g['memsets'])),
            traced_calls=len(calls), gpu_busy_outside_calls_s=(busy_total - busy_in_calls) / 1e9,
            per_caller={k: dict(v) for k, v in per_caller.items()}, per_call=per_call)
    return out


def main():
    run = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
    out = analyse(run)
    if not out:
        raise SystemExit(f'no nsys-*.nsys-rep in {run} (run with ASP_NSYS=1)')
    (run / 'gpu_transfers.json').write_text(json.dumps(out, indent=2))
    for server, s in out.items():
        if 'note' in s:
            print(server, s['note'])
            continue
        print(f"[{server}] window {s['window_s']:.0f}s  GPU busy {s['gpu_busy_s']:.1f}s ({s['gpu_busy_frac_of_window']:.0%})"
              f"  kernels {s['kernels']}  graph launches {s['graph_launches']}"
              f"  busy outside traced calls {s['gpu_busy_outside_calls_s']:.2f}s")
        for k, d in sorted(s['memcpy'].items(), key=lambda kv: -kv[1]['bytes']):
            print(f"   memcpy {k:<18} n {d['n']:>9}  {d['bytes'] / 2**20:>10.1f} MiB  {d['time_s']:>8.3f}s")
        for caller, v in s['per_caller'].items():
            print(f"   {caller:<14} calls {v['calls']:.0f}  call {v['dur_s']:.1f}s  GPU busy {v['gpu_busy_s']:.1f}s"
                  f"  GPU idle in call {v['gpu_idle_s']:.1f}s  H2D {v.get('h2d_bytes', 0) / 2**20:.1f} MiB"
                  f"  D2H {v.get('d2h_bytes', 0) / 2**20:.1f} MiB")
    print('->', run / 'gpu_transfers.json')


if __name__ == '__main__':
    main()
