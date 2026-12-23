"""Monitoring-style view of a run's resource samples and trace: one self-contained HTML file
(no network; data embedded gzip-compressed), to open in any browser.

    python -m agent_state_profiler.analysis.resource_view <run dir> [--out FILE]

Reads, from the run directory:
  resources.jsonl          1 s cumulative counters (monitor/resources.py), turned into rates
  trace-*.jsonl            actions, LLM calls (with vLLM counters), episodes
                           (trace.jsonl when there are no per-process files)
Output: <run dir>/resource_view.html.

The page: a filter row (time range / episode, sections, process groups, GPUs, network
interfaces, vLLM servers, overlays), stat tiles for the selected range, an event timeline
(episodes, LLM calls, memory system ops and their internals, root actions per process group,
GPU throttling), then time-series
charts per section (CPU, memory, storage, network, GPU, vLLM, sampler) with a synced
crosshair, and a table of actions in the range. Drag on any chart or the timeline to zoom,
double-click to reset, click a legend entry to hide that series, click a timeline bar to
zoom to it.

Rates are differences of consecutive samples divided by their interval; per-process
counters are diffed per pid (a process seen for the first time contributes from its
second sample). Node-wide values (vmstat, /proc/net/dev, meminfo) include other jobs on
the node.
"""
import argparse
import base64
import glob
import gzip
import json
from collections import defaultdict
from pathlib import Path
from agent_state_profiler.analysis.hardware import gib, gpu_summary, hardware
from agent_state_profiler.analysis.memory_split import backend_of
from agent_state_profiler.opnames import canon

GROUP_ORDER = ['llm', 'embed', 'memory', 'runner', 'env', 'webshop', 'classifier', 'java']
BAD_THROTTLE = {'sw_thermal', 'hw_thermal', 'hw_slowdown', 'hw_power_brake'}

# id, section, title, unit, dimension, zero-based, fixed max, note
PANELS = [
    ('cpu', 'CPU', 'CPU usage', 'cores', 'group', True, None, 'utime + stime per process group'),
    ('ipc', 'CPU', 'IPC (user space)', '', 'group', True, None, 'instructions / cycles, perf_event_open'),
    ('gcyc', 'CPU', 'User-space cycles', '/s', 'group', True, None, ''),
    ('llcbw', 'CPU', 'Approx. DRAM traffic', 'B/s', 'group', True, None, 'cache_misses × 64 B: a proxy, not measured bandwidth'),
    ('llcrd', 'CPU', 'LLC read misses', '/s', 'group', True, None, ''),
    ('dtlb', 'CPU', 'dTLB read misses', '/s', 'group', True, None, ''),
    ('ctxsw', 'CPU', 'Context switches', '/s', 'group', True, None, 'voluntary + involuntary'),
    ('nvcsw', 'CPU', 'Involuntary context switches', '/s', 'group', True, None, 'preempted while runnable'),
    ('threads', 'CPU', 'Threads', '', 'group', True, None, ''),
    ('rss', 'Memory', 'RSS', 'B', 'group', True, None, ''),
    ('pss', 'Memory', 'PSS', 'B', 'group', True, None, 'smaps_rollup, read every 5 s'),
    ('minflt', 'Memory', 'Minor page faults', '/s', 'group', True, None, ''),
    ('majflt', 'Memory', 'Major page faults', '/s', 'group', True, None, ''),
    ('cgmem', 'Memory', 'Job cgroup memory', 'B', 'fixed', True, None, 'memory.current / max / peak; anon = process memory, file = page cache (reclaimable: staged models, written traces), kernel'),
    ('cgrec', 'Memory', 'Job cgroup reclaim & faults', '/s', 'fixed', True, None, 'memory.stat, pages or events per s'),
    ('psi', 'Memory', 'Pressure stall (PSI, job cgroup)', '%', 'fixed', True, None, 'share of time stalled'),
    ('nodemem', 'Memory', 'Node memory (node-wide)', 'B', 'fixed', True, None, '/proc/meminfo'),
    ('nodescan', 'Memory', 'Node reclaim (node-wide)', '/s', 'fixed', True, None, 'pages per s, /proc/vmstat'),
    ('nodestall', 'Memory', 'Node stalls, refaults, swap (node-wide)', '/s', 'fixed', True, None, '/proc/vmstat'),
    ('diskr', 'Storage', 'Storage reads', 'B/s', 'group', True, None, 'read_bytes: bytes fetched from storage'),
    ('diskw', 'Storage', 'Storage writes', 'B/s', 'group', True, None, 'write_bytes: bytes sent to storage'),
    ('sysr', 'Storage', 'read() syscall bytes', 'B/s', 'group', True, None, 'rchar: files, sockets and pipes'),
    ('sysw', 'Storage', 'write() syscall bytes', 'B/s', 'group', True, None, 'wchar: files, sockets and pipes'),
    ('netrx', 'Network', 'Received', 'B/s', 'iface', True, None, '/proc/net/dev'),
    ('nettx', 'Network', 'Sent', 'B/s', 'iface', True, None, '/proc/net/dev, node-wide'),
    ('netrxp', 'Network', 'Packets received', '/s', 'iface', True, None, ''),
    ('nettxp', 'Network', 'Packets sent', '/s', 'iface', True, None, ''),
    ('gutil', 'GPU', 'GPU utilization', '%', 'gpu', True, 100, 'NVML'),
    ('gmutil', 'GPU', 'GPU memory-controller utilization', '%', 'gpu', True, 100, ''),
    ('gmem', 'GPU', 'GPU memory used', 'B', 'gpu', True, None, ''),
    ('gprocmem', 'GPU', 'GPU memory per process group', 'B', 'group', True, None, 'all devices'),
    ('gpcierx', 'GPU', 'PCIe RX (host → GPU)', 'B/s', 'gpu', True, None, 'NVML ~20 ms sample: coarse'),
    ('gpcietx', 'GPU', 'PCIe TX (GPU → host)', 'B/s', 'gpu', True, None, 'NVML ~20 ms sample: coarse'),
    ('gpower', 'GPU', 'Power', 'W', 'gpu', True, None, ''),
    ('gsm', 'GPU', 'SM clock', 'MHz', 'gpu', True, None, ''),
    ('gmemclk', 'GPU', 'Memory clock', 'MHz', 'gpu', True, None, ''),
    ('gtemp', 'GPU', 'Temperature', '°C', 'gpu', False, None, ''),
    ('vrun', 'vLLM', 'Requests running', '', 'server', True, None, ''),
    ('vwait', 'vLLM', 'Requests waiting', '', 'server', True, None, ''),
    ('vkv', 'vLLM', 'KV-cache usage', '%', 'server', True, None, ''),
    ('vptok', 'vLLM', 'Prompt tokens', '/s', 'server', True, None, ''),
    ('vgtok', 'vLLM', 'Generated tokens', '/s', 'server', True, None, ''),
    ('vhit', 'vLLM', 'Prefix-cache hit rate', '%', 'server', True, 100, 'hits / queries in the interval'),
    ('vreq', 'vLLM', 'Requests finished', '/s', 'server', True, None, ''),
    ('vpre', 'vLLM', 'Preemptions', '/s', 'server', True, None, ''),
    ('scost', 'Sampler', 'Sampler cost per sample', 'ms', 'fixed', True, None, 'time to collect one sample, by part'),
]

NODE_SCAN = ('pgscan_kswapd', 'pgscan_direct', 'pgsteal_kswapd', 'pgsteal_direct')
CG_REC = ('pgscan', 'pgsteal', 'pgscan_direct', 'pgsteal_direct', 'pgmajfault', 'workingset_refault_file',
          'workingset_refault_anon')


def _r(x):
    if x is None:
        return None
    if isinstance(x, int) or float(x).is_integer() and abs(x) < 1e15:
        return int(x)
    return float(f'{x:.4g}')


def _load_samples(run):
    meta, samples = {}, []
    with open(run / 'resources.jsonl') as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get('kind') == 'res_meta' and not meta:
                meta = r
            elif r.get('kind') == 'res_sample':
                samples.append(r)
    samples.sort(key=lambda r: r['mono_ns'])
    return meta, samples


def _trace_files(run):
    files = sorted(glob.glob(str(run / 'trace-*.jsonl')))
    return files or ([str(run / 'trace.jsonl')] if (run / 'trace.jsonl').exists() else [])


def build(run):
    meta, samples = _load_samples(run)
    if not samples:
        raise SystemExit(f'no res_sample records in {run / "resources.jsonl"}')
    n = len(samples)
    t0 = samples[0]['mono_ns']
    clk = meta.get('clk_tck', 100)
    T = [round((s['mono_ns'] - t0) / 1e9, 3) for s in samples]
    S = defaultdict(lambda: [None] * n)
    pid_group = {}

    def put(panel, ent, i, v):
        S[f'{panel}|{ent}'][i] = v

    def add(panel, ent, i, v):
        a = S[f'{panel}|{ent}']
        a[i] = (a[i] or 0) + v

    prev = None
    for i, s in enumerate(samples):
        dt = (s['mono_ns'] - prev['mono_ns']) / 1e9 if prev else None
        procs = s.get('procs') or {}
        pprocs = (prev.get('procs') or {}) if prev else {}
        for pid, p in procs.items():
            g = p.get('group') or 'other'
            pid_group[int(pid)] = g
            add('rss', g, i, p.get('rss') or 0)
            add('threads', g, i, p.get('threads') or 0)
            if 'pss' in p:
                add('pss', g, i, p['pss'])
            q = pprocs.get(pid)
            if not dt or not q or q.get('start_ticks') != p.get('start_ticks'):
                if dt:          # new process: no previous counters, contributes from its next sample
                    for k in ('cpu', 'minflt', 'majflt', 'ctxsw', 'nvcsw', 'diskr', 'diskw', 'sysr', 'sysw'):
                        add(k, g, i, 0)
                continue
            d = lambda k: max(0, (p.get(k) or 0) - (q.get(k) or 0))
            add('cpu', g, i, (d('utime') + d('stime')) / clk / dt)
            add('minflt', g, i, d('minflt') / dt)
            add('majflt', g, i, d('majflt') / dt)
            add('ctxsw', g, i, (d('vcsw') + d('nvcsw')) / dt)
            add('nvcsw', g, i, d('nvcsw') / dt)
            io, qio = p.get('io') or {}, q.get('io') or {}
            for key, f in (('diskr', 'read_bytes'), ('diskw', 'write_bytes'), ('sysr', 'rchar'), ('sysw', 'wchar')):
                add(key, g, i, max(0, io.get(f, 0) - qio.get(f, 0)) / dt)
        if dt:
            for g, h in (s.get('hw') or {}).items():
                if h.get('ipc') is not None:
                    put('ipc', g, i, h['ipc'])
                put('gcyc', g, i, h.get('cycles', 0) / dt)
                put('llcbw', g, i, h.get('approx_llc_miss_bytes', 0) / dt)
                put('llcrd', g, i, h.get('llc_read_misses', 0) / dt)
                put('dtlb', g, i, h.get('dtlb_read_misses', 0) / dt)
        # node and cgroup
        vm, pvm = s.get('vmstat') or {}, (prev.get('vmstat') or {}) if prev else {}
        mi = s.get('meminfo') or {}
        for k in ('MemAvailable', 'Cached', 'Dirty'):
            if k in mi:
                put('nodemem', k, i, mi[k])
        cg = s.get('cgroup') or {}
        pcg = (prev.get('cgroup') or {}) if prev else {}
        for k in ('current', 'max', 'peak'):
            if cg.get(k) is not None:
                put('cgmem', k, i, cg[k])
        for k in ('anon', 'file', 'kernel'):
            if (cg.get('stat') or {}).get(k) is not None:
                put('cgmem', k, i, cg['stat'][k])
        if dt:
            dv = lambda k: max(0, vm.get(k, 0) - pvm.get(k, 0)) / dt
            for k in NODE_SCAN:
                put('nodescan', k, i, dv(k))
            put('nodestall', 'allocstall', i, dv('allocstall_normal') + dv('allocstall_movable'))
            put('nodestall', 'compact_stall', i, dv('compact_stall'))
            put('nodestall', 'pgmajfault', i, dv('pgmajfault'))
            put('nodestall', 'refault', i, dv('workingset_refault_anon') + dv('workingset_refault_file'))
            put('nodestall', 'swap in', i, dv('pswpin'))
            put('nodestall', 'swap out', i, dv('pswpout'))
            put('nodestall', 'oom_kill', i, dv('oom_kill'))
            st, pst = cg.get('stat') or {}, pcg.get('stat') or {}
            for k in CG_REC:
                if k in st:
                    put('cgrec', k, i, max(0, st[k] - pst.get(k, 0)) / dt)
            for res in ('memory', 'io', 'cpu'):
                a, b = cg.get(f'psi_{res}_us') or {}, pcg.get(f'psi_{res}_us') or {}
                for kind in ('some', 'full'):
                    if kind in a and kind in b:
                        put('psi', f'{res} {kind}', i, max(0, a[kind] - b[kind]) / dt / 1e4)
            net, pnet = s.get('net') or {}, prev.get('net') or {}
            for ifc, x in net.items():
                y = pnet.get(ifc)
                if not y:
                    continue
                for key, f in (('netrx', 'rx_bytes'), ('nettx', 'tx_bytes'), ('netrxp', 'rx_packets'),
                               ('nettxp', 'tx_packets')):
                    put(key, ifc, i, max(0, x[f] - y[f]) / dt)
            vl, pvl = s.get('vllm') or {}, prev.get('vllm') or {}
            for srv, x in vl.items():
                y = pvl.get(srv)
                if not y:
                    continue
                dd = lambda k: max(0, x.get(k, 0) - y.get(k, 0))
                put('vptok', srv, i, dd('prompt_tokens_total') / dt)
                put('vgtok', srv, i, dd('generation_tokens_total') / dt)
                put('vreq', srv, i, dd('request_success_total') / dt)
                put('vpre', srv, i, dd('num_preemptions_total') / dt)
                qn = dd('prefix_cache_queries_total')
                if qn:
                    put('vhit', srv, i, 100 * dd('prefix_cache_hits_total') / qn)
        for srv, x in (s.get('vllm') or {}).items():
            put('vrun', srv, i, x.get('num_requests_running'))
            put('vwait', srv, i, x.get('num_requests_waiting'))
            if x.get('kv_cache_usage_perc') is not None:
                put('vkv', srv, i, 100 * x['kv_cache_usage_perc'])
        # GPU
        for gd in s.get('gpu') or []:
            name = f'GPU {gd["index"]}'
            for key, f, mul in (('gutil', 'util', 1), ('gmutil', 'mem_util', 1), ('gmem', 'mem_used', 1),
                                ('gpcierx', 'pcie_rx_kbps', 1024), ('gpcietx', 'pcie_tx_kbps', 1024),
                                ('gpower', 'power_mw', 1e-3), ('gsm', 'sm_clock', 1), ('gmemclk', 'mem_clock', 1),
                                ('gtemp', 'temperature_c', 1)):
                if gd.get(f) is not None:
                    put(key, name, i, gd[f] * mul)
            reasons = gd.get('throttle') or []
            S[f'_thr|{name}'][i] = 1 if BAD_THROTTLE & set(reasons) else 0
            S[f'_pwr|{name}'][i] = 1 if 'sw_power' in reasons else 0
            for pid, mem in (gd.get('procs') or {}).items():
                if mem:
                    add('gprocmem', pid_group.get(int(pid), 'other'), i, mem)
        put('scost', 'total', i, s.get('sample_cost_ns', 0) / 1e6)
        for k, v in (s.get('sample_cost_parts_ms') or {}).items():
            put('scost', k, i, v)
        prev = s

    # drop all-zero network interfaces; order dimensions
    for ifc in {k.split('|', 1)[1] for k in S if k.startswith('netrx|')}:
        if not any(any(S[f'{p}|{ifc}']) for p in ('netrx', 'nettx')):
            for p in ('netrx', 'nettx', 'netrxp', 'nettxp'):
                S.pop(f'{p}|{ifc}', None)
    groups_seen = {k.split('|', 1)[1] for k in S if k.split('|', 1)[0] in ('cpu', 'rss', 'gprocmem')}
    dims = {
        'group': [g for g in GROUP_ORDER if g in groups_seen] + sorted(groups_seen - set(GROUP_ORDER)),
        'gpu': sorted({k.split('|', 1)[1] for k in S if k.startswith('gutil|')}, key=lambda x: int(x.split()[1])),
        'iface': sorted({k.split('|', 1)[1] for k in S if k.startswith('netrx|')}, key=lambda x: (x != 'lo', x)),
        'server': sorted({k.split('|', 1)[1] for k in S if k.startswith('vrun|')}, key=lambda x: (x != 'llm', x)),
    }
    panels = []
    for pid_, sec, title, unit, dim, zero, mx, note in PANELS:
        keys = [k.split('|', 1)[1] for k in S if k.split('|', 1)[0] == pid_]
        if not keys:
            continue
        if dim != 'fixed':
            order = dims[dim]
            keys.sort(key=lambda e: order.index(e) if e in order else len(order))
        elif pid_ == 'scost':
            keys.sort(key=lambda e: (e != 'total', e))
        panels.append(dict(id=pid_, sec=sec, title=title, unit=unit, dim=dim, zero=zero, max=mx, note=note,
                           keys=keys))
    hw = hardware(run)
    _annotate(panels, hw)
    series = {k: [_r(v) for v in a] for k, a in S.items()}

    actions, episodes, open_ep = _trace(run, t0, pid_group)
    host = (run / 'host.txt').read_text().split()[0] if (run / 'host.txt').exists() else ''
    gaps = [[T[i], s['gap_s']] for i, s in enumerate(samples) if s.get('gap_s')]
    return dict(run=run.name, host=host, wall0_ns=samples[0]['time_ns'], period=meta.get('period_s', 1.0),
                t=T, dims=dims, panels=panels, series=series, actions=actions, episodes=episodes,
                gaps=gaps, hw=meta.get('hw'), cgroup=meta.get('cgroup'), n_samples=n,
                memory_backend=backend_of(a[2] for a in actions if a[3] == 'memory'),
                hardware=hw, hardware_text=hw.get('text') or '', shared_node=shared_node(hw))


# On a shared node, other jobs reach into some of these numbers. Two ways:
#   mixed      the counter is node-wide, so other jobs' activity is added to ours
#   perturbed  the counter is ours, but the hardware behind it is shared (one chip's L3 and
#              memory controllers, the PCIe fabric, the chassis' power and cooling, the storage
#              paths), so neighbours can shift the value: our LLC misses rise when they thrash the
#              cache, our GPU clocks drop when they heat the chassis, our I/O waits on theirs
# Not listed: what the cpuset and the job's own objects decide (CPU time on our 16 cores,
# involuntary switches, RSS, GPU memory, KV cache, request counts). The view shows these marks
# only when the job did not have the node to itself (fewer allocated cores than the node has).
SHARED = {
    'netrx': 'mixed', 'nettx': 'mixed', 'netrxp': 'mixed', 'nettxp': 'mixed',
    'nodemem': 'mixed', 'nodescan': 'mixed', 'nodestall': 'mixed',
    'ipc': 'perturbed', 'llcbw': 'perturbed', 'llcrd': 'perturbed', 'dtlb': 'perturbed',
    'gutil': 'perturbed', 'gmutil': 'perturbed', 'gpcierx': 'perturbed', 'gpcietx': 'perturbed',
    'gpower': 'perturbed', 'gsm': 'perturbed', 'gmemclk': 'perturbed', 'gtemp': 'perturbed',
    'vptok': 'perturbed', 'vgtok': 'perturbed',
    'diskr': 'perturbed', 'diskw': 'perturbed', 'sysr': 'perturbed', 'sysw': 'perturbed',
    'majflt': 'perturbed', 'cgrec': 'perturbed', 'scost': 'perturbed',
}
SHARED_WHY = {
    'net': 'node-wide /proc/net/dev: other jobs\' traffic is added',
    'node': 'node-wide /proc/meminfo and /proc/vmstat: all jobs on the node',
    'cache': 'L3 and memory controllers are shared per chip: neighbours\' cache use changes our misses and IPC',
    'gpu': 'our GPU, but the chassis\' power and cooling are shared: neighbours\' heat lowers our clocks and throughput',
    'pcie': 'the PCIe fabric of the chip is shared',
    'io': 'our bytes, but the storage path (Lustre, local disk) is shared: neighbours\' I/O changes our timing',
    'mem': 'global reclaim: neighbours filling the node\'s RAM can evict our page cache',
    'sampler': 'CPU and filesystem contention show up as sampler cost',
}
SHARED_KIND = {'netrx': 'net', 'nettx': 'net', 'netrxp': 'net', 'nettxp': 'net', 'nodemem': 'node', 'nodescan': 'node',
               'nodestall': 'node', 'ipc': 'cache', 'llcbw': 'cache', 'llcrd': 'cache', 'dtlb': 'cache',
               'gutil': 'gpu', 'gmutil': 'gpu', 'gpower': 'gpu', 'gsm': 'gpu', 'gmemclk': 'gpu', 'gtemp': 'gpu',
               'vptok': 'gpu', 'vgtok': 'gpu', 'gpcierx': 'pcie', 'gpcietx': 'pcie', 'diskr': 'io', 'diskw': 'io',
               'sysr': 'io', 'sysw': 'io', 'majflt': 'mem', 'cgrec': 'mem', 'scost': 'sampler'}


def shared_node(hw):
    """True when other jobs could run on the node (the job had fewer cores than the node),
    False when it had the whole node, None when unknown."""
    cpu = hw.get('cpu') or {}
    if cpu.get('job_cores') and cpu.get('node_cores'):
        return cpu['job_cores'] < cpu['node_cores']
    return None


def _annotate(panels, hw):
    """Give each panel the capacity its values are a share of (analysis/hardware.py): `cap`
    is drawn as a dashed reference line and used in the hover readout; the note says what
    the whole is. Panels whose values are far below the whole (RSS vs. node RAM) get only the
    note, so the chart keeps its detail."""
    gpus, cpu, mem, srv = hw.get('gpus') or [], hw.get('cpu') or {}, hw.get('memory') or {}, hw.get('servers') or {}
    names = gpu_summary(hw)

    def gmax(f):
        return max((g.get(f) or 0) for g in gpus) or None if gpus else None
    for p in panels:
        cap = note = None
        if p['id'] == 'gmem' and gmax('mem_total'):
            cap, note = gmax('mem_total'), f'of {gib(gmax("mem_total"))} per GPU ({names})'
        elif p['id'] == 'gprocmem' and gmax('mem_total'):
            note = f'each GPU has {gib(gmax("mem_total"))} ({names})'
        elif p['id'] in ('gutil', 'gmutil', 'gtemp', 'gpcierx', 'gpcietx') and names:
            note = names
        elif p['id'] == 'gpower' and gmax('power_limit_w'):
            cap, note = gmax('power_limit_w'), f'power cap {gmax("power_limit_w"):.0f} W'
        elif p['id'] == 'gsm' and gmax('max_sm_mhz'):
            cap, note = gmax('max_sm_mhz'), f'max {gmax("max_sm_mhz")} MHz'
        elif p['id'] == 'gmemclk' and gmax('max_mem_mhz'):
            cap, note = gmax('max_mem_mhz'), f'max {gmax("max_mem_mhz")} MHz'
        elif p['id'] == 'cpu' and (cpu.get('job_cores') or cpu.get('node_cores')):
            cap = cpu.get('job_cores') or cpu.get('node_cores')
            note = (f"the job may use {cpu['job_cores']} of the node's {cpu['node_cores']} cores" if cpu.get('job_cores') and cpu.get('node_cores')
                    else f'{cap} cores') + (f" ({cpu['model']})" if cpu.get('model') else '')
        elif p['id'] in ('rss', 'pss') and (mem.get('cgroup_limit') or mem.get('node_total')):
            note = ' · '.join(x for x in [f"job limit {gib(mem['cgroup_limit'])}" if mem.get('cgroup_limit') else '',
                                          f"node RAM {gib(mem['node_total'])}" if mem.get('node_total') else ''] if x)
        elif p['id'] == 'cgmem' and mem.get('cgroup_limit'):
            cap, note = mem['cgroup_limit'], f"limit {gib(mem['cgroup_limit'])}"
        elif p['id'] == 'nodemem' and mem.get('node_total'):
            note = f"the node has {gib(mem['node_total'])}" + (f", swap {gib(mem['swap_total'])}" if mem.get('swap_total') else '')
        elif p['id'] == 'vkv' and any(x.get('kv_cache_tokens') for x in srv.values()):
            note = '100 % = ' + '; '.join(f"{n}: {x['kv_cache_tokens']:,} tokens" + (f" ({x['kv_cache_gib']:.3g} GiB)" if x.get('kv_cache_gib') else '')
                                          for n, x in srv.items() if x.get('kv_cache_tokens'))
        elif p['id'] in ('vrun', 'vwait') and any(x.get('max_concurrency') for x in srv.values()):
            note = 'full-length requests that fit the KV cache: ' + '; '.join(
                f"{n}: {x['max_concurrency']:.3g} of {x['max_model_len']:,} tokens" if x.get('max_model_len') else f"{n}: {x['max_concurrency']:.3g}"
                for n, x in srv.items() if x.get('max_concurrency'))
        elif p['id'] in ('netrx', 'nettx', 'netrxp', 'nettxp'):
            note = ('lo is this job alone (private network namespace)' if hw.get('netns') else
                    'node-wide: on a shared node lo also carries other jobs (1 MB/s before this job had a server up, 2026-12-21)'
                    if hw.get('netns') is False or hw.get('netns') is None else '')
        elif p['id'] in ('vptok', 'vgtok') and any(x.get('max_model_len') for x in srv.values()):
            note = 'context: ' + '; '.join(f"{n}: {x['max_model_len']:,} tokens" for n, x in srv.items() if x.get('max_model_len'))
        if cap is not None:
            p['cap'] = cap
        if note:
            p['note'] = f"{p['note']} · {note}" if p['note'] else note
        if p['id'] in SHARED:
            kind = SHARED_KIND[p['id']]
            if kind == 'net' and hw.get('netns'):
                p['shared'], p['shared_why'] = 'perturbed', 'lo is this job alone (private namespace); other interfaces are node-wide'
            else:
                p['shared'], p['shared_why'] = SHARED[p['id']], SHARED_WHY[kind]


def _trace(run, t0, pid_group):
    starts, actions, eps, ep_open, children = {}, [], [], {}, set()
    for path in _trace_files(run):
        with open(path) as f:
            for line in f:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                k, m = e.get('kind'), e.get('mono_ns')
                if m is None:
                    continue
                t = round((m - t0) / 1e9, 4)
                if k == 'action_start':
                    starts[e['action_id']] = (t, e)
                    if e.get('parent_action_id'):
                        children.add(e['parent_action_id'])
                elif k in ('action_end', 'action_error'):
                    st = starts.pop(e.get('action_id'), None)
                    if not st:
                        continue
                    ts, s = st
                    op = canon(s.get('operation')) or '?'
                    pid = s.get('pid')
                    info = {}
                    v = e.get('vllm')
                    if isinstance(v, dict):
                        for a, b in (('prompt_tokens_total', 'prompt_tok'), ('generation_tokens_total', 'gen_tok'),
                                     ('request_queue_time_seconds_sum', 'queue_s'),
                                     ('request_prefill_time_seconds_sum', 'prefill_s'),
                                     ('request_decode_time_seconds_sum', 'decode_s'),
                                     ('prefix_cache_hits_total', 'prefix_hit_tok'),
                                     ('in_flight_at_start', 'in_flight')):
                            if a in v:
                                info[b] = _r(v[a])
                    if op.startswith('LLM.'):          # what the call was for: how its first message begins
                        msgs = (s.get('kwargs') or {}).get('messages') or []
                        if msgs and isinstance(msgs[0], dict) and isinstance(msgs[0].get('content'), str):
                            info['prompt'] = ' '.join(msgs[0]['content'].split())[:72]
                    if k == 'action_error':
                        info['error'] = True
                    actions.append([ts, t, op, pid_group.get(pid, 'other'), pid,
                                    1 if s.get('parent_action_id') is None else 0,
                                    1 if op.startswith('LLM.') else 0, info or None, e.get('action_id')])
                elif k == 'episode_start':
                    ep_open[(e.get('session_id'), e.get('step'))] = t
                elif k == 'episode_end':
                    key = (e.get('session_id'), e.get('step'))
                    if key in ep_open:
                        eps.append([ep_open.pop(key), t, key[0] or '', key[1]])
    for a in actions:            # [8] leaf: nothing nested inside (the memory lanes count leaves)
        a[8] = 0 if a[8] in children else 1
    sessions = {e[2] for e in eps}
    eps.sort()
    episodes = [[s, e, (f'{sess} · ' if len(sessions) > 1 else '') + f'episode {step}'] for s, e, sess, step in eps]
    actions.sort(key=lambda a: a[0])
    return actions, episodes, ep_open


def render(data):
    raw = gzip.compress(json.dumps(data, separators=(',', ':')).encode(), 6)
    return HTML.replace('__DATA__', base64.b64encode(raw).decode()).replace('{{RUN}}', data['run'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    data = build(a.run)
    out = a.out or a.run / 'resource_view.html'
    out.write_text(render(data), encoding='utf-8')
    print(f'{data["n_samples"]} samples, {len(data["panels"])} charts, {len(data["actions"])} actions, '
          f'{len(data["episodes"])} episodes -> {out} ({out.stat().st_size / 1e6:.1f} MB)')


HTML = r'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Resources · {{RUN}}</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
.viz-root{color-scheme:dark;--page:#0b0b0b;--surface-1:#191919;--surface-2:#222;--border:rgba(255,255,255,.10);
 --text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;
 --s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--s7:#9887ef;--s8:#eb6263;
 --good:#0aac23;--warning:#fbb315;--serious:#f18a59;--critical:#dc3c3d}
*{box-sizing:border-box}
html,body{margin:0;background:#0b0b0b}
body{font:13px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif}
.viz-root{background:var(--page);color:var(--text-primary);min-height:100vh;padding:0 16px 40px}
header{display:flex;align-items:baseline;gap:12px;padding:14px 0 6px;flex-wrap:wrap}
header h1{font-size:16px;margin:0;font-weight:600}
header .sub{color:var(--text-secondary)}
.hwline{color:var(--text-secondary);font-size:12.5px;margin:0 0 6px}.hwline b{color:var(--text);font-weight:600}
.badge{display:inline-block;font-size:10.5px;line-height:16px;padding:0 6px;border-radius:8px;margin-left:6px;vertical-align:middle;cursor:help;white-space:nowrap}
.badge.mixed{background:rgba(220,60,61,.14);color:#c2403f;border:1px solid rgba(220,60,61,.35)}.badge.perturbed{background:rgba(217,119,6,.13);color:#b45f06;border:1px solid rgba(217,119,6,.35)}
.hwline .badge{margin-left:0;margin-right:4px}
.filters{position:sticky;top:0;z-index:5;background:var(--page);padding:8px 0;border-bottom:1px solid var(--border);
 display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center}
.fgroup{display:flex;gap:4px;align-items:center;flex-wrap:wrap}
.fgroup>.lbl{color:var(--text-secondary);font-size:11px;text-transform:uppercase;letter-spacing:.04em;margin-right:2px}
.chip{display:inline-flex;gap:6px;align-items:center;background:var(--surface-2);border:1px solid var(--border);border-radius:999px;
 padding:2px 9px;cursor:pointer;user-select:none;color:var(--text-primary);font:inherit;font-size:12px}
.chip:hover{background:#2c2c2c}
.chip.on{border-color:#e76624;color:#e76624}
.chip.off{opacity:.38}
.dot{width:8px;height:8px;border-radius:50%;flex:none}
select,button,input[type=search]{background:var(--surface-2);color:var(--text-primary);border:1px solid var(--border);border-radius:6px;
 padding:3px 8px;font:inherit;font-size:12px}
button{cursor:pointer}
.rangetxt{color:var(--text-secondary);font-variant-numeric:tabular-nums;font-size:12px}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:10px;margin:14px 0}
.tile{background:var(--surface-1);border:1px solid var(--border);border-radius:8px;padding:10px 12px}
.tile .k{color:var(--text-secondary);font-size:12px}
.tile .v{font-size:20px;font-weight:600;margin-top:2px}
.tile .d{color:var(--text-secondary);font-size:12px;margin-top:2px}
.status{display:inline-flex;align-items:center;gap:5px;font-size:12px;margin-top:4px}
.status i{font-style:normal;width:14px;height:14px;border-radius:50%;display:inline-flex;align-items:center;justify-content:center;
 font-size:10px;font-weight:700;color:#0b0b0b}
h2{font-size:14px;margin:22px 0 8px;font-weight:600}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(480px,1fr));gap:10px}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:8px;padding:10px 12px 8px}
.card .head{display:flex;gap:8px;align-items:baseline}
.card .title{font-weight:600}
.card .unit{color:var(--text-secondary);font-size:12px}
.card .note{color:var(--text-secondary);font-size:11px;margin-left:auto;text-align:right}
.legend{display:flex;flex-wrap:wrap;gap:2px 10px;margin:4px 0 2px;min-height:18px}
.legend span{display:inline-flex;align-items:center;gap:5px;cursor:pointer;color:var(--text-secondary);font-size:12px;user-select:none}
.legend span.off{opacity:.35}
.legend b{display:inline-block;width:12px;height:0;border-top:2px solid}
.wrap{position:relative;height:150px}
.wrap canvas{position:absolute;inset:0;width:100%;height:100%}
.wrap canvas.ov{cursor:crosshair}
.empty{color:var(--text-secondary);font-size:12px;position:absolute;left:60px;top:60px}
#tip{position:fixed;pointer-events:none;z-index:20;background:#2a2a2a;border:1px solid var(--border);border-radius:6px;padding:6px 9px;
 font-size:12px;display:none;max-width:380px;box-shadow:0 4px 16px rgba(0,0,0,.5)}
#tip .t{color:var(--text-secondary);margin-bottom:3px}
#tip .r{display:flex;align-items:center;gap:7px;white-space:nowrap}
#tip .r b{font-weight:600;font-variant-numeric:tabular-nums}
#tip .r em{font-style:normal;color:var(--text-secondary)}
#tip .key{display:inline-block;width:10px;border-top:2px solid}
table{border-collapse:collapse;width:100%;font-size:12px}
th,td{padding:4px 8px;border-bottom:1px solid var(--grid);text-align:right;font-variant-numeric:tabular-nums}
th{color:var(--text-secondary);font-weight:500;cursor:pointer;user-select:none;position:sticky;top:0;background:var(--surface-1)}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
tr.sel td{background:#26323f}
tbody tr{cursor:pointer}
tbody tr:hover td{background:#242424}
.tablewrap{max-height:460px;overflow:auto}
#loading{padding:40px;color:var(--text-secondary)}
</style></head>
<body><div class="viz-root">
<div id="loading">Loading…</div>
<div id="app" style="display:none">
<header><h1>Resource monitor</h1><span class="sub" id="sub"></span></header>
<div class="hwline" id="hw"></div>
<div class="hwline" id="shared"></div>
<div class="filters" id="filters"></div>
<div class="tiles" id="tiles"></div>
<div class="card"><div class="head"><span class="title">Timeline</span><span class="unit">episodes · who was working · agent turns · memory system calls and what it did inside · environment · GPU throttling</span>
<span class="note">click a bar to zoom to it · drag to zoom · double-click to reset</span></div>
<div class="note" id="mlegend" style="font-size:12px;color:var(--text-secondary);margin:-4px 0 6px"></div>
<div class="wrap" id="tlwrap"><canvas id="tl"></canvas><canvas id="tlov" class="ov"></canvas></div></div>
<h2>What happened, in order</h2>
<div class="card"><div style="display:flex;gap:10px;align-items:center;margin-bottom:6px;flex-wrap:wrap">
<input type="search" id="whoq" placeholder="filter who or what"><label class="rangetxt"><input type="checkbox" id="whomin" checked> hide pieces under 1 s</label>
<span class="rangetxt" id="whoinfo"></span><span class="rangetxt" style="margin-left:auto">one row per piece of time with exactly one worker · click a row to zoom to it</span></div>
<div class="tablewrap"><table id="whotab"><thead><tr><th>start</th><th>clock</th><th>duration</th><th>who</th><th>what</th><th>episode · turn</th><th>tokens in → out</th></tr></thead><tbody></tbody></table></div></div>
<div id="sections"></div>
<h2>Actions in range</h2>
<div class="card"><div style="display:flex;gap:8px;align-items:center;margin-bottom:6px">
<input type="search" id="opq" placeholder="filter operation or group"><span class="rangetxt" id="tabinfo"></span>
<span class="rangetxt" style="margin-left:auto">click a row to highlight it on the timeline</span></div>
<div class="tablewrap"><table id="tab"><thead></thead><tbody></tbody></table></div></div>
</div>
<div id="tip"></div>
</div>
<script id="data" type="application/octet-stream">__DATA__</script>
<script>
'use strict';
const SLOTS=['--s1','--s2','--s3','--s4','--s5','--s6','--s7','--s8'];
const css=n=>getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(n).trim();
const GREY=['#8a8a8a','#6b6b6b','#bdbdbd','#575757'];
let D,T,N,R=[0,0],FULL=[0,0],hoverT=null,sel=null,hlOp=null;
const off={group:new Set(),gpu:new Set(),iface:new Set(),server:new Set(),sec:new Set()};
const ovl={episodes:true,throttle:true,throttleAll:false,caller:true};
// who was working: the agent's own LLM calls vs the memory system (any backend: the memory service
// process is group 'memory'; its roots are memory.update.<backend> / memory.retrieval.<backend>)
const MK={agent:'#338ced',upd:'#e76624',ret:'#00a888',init:'#6b6b6b',mllm:'#e76624',embed:'#9887ef',store:'#d28e05',mpy:'#f3b58a',env:'#e24d8b',glue:'#8a8a8a',out:'#5a5a5a',idle:'#353535'};
// WHO: the run's time cut into pieces, each with exactly one worker: the innermost thing on the
// runner's critical path at that moment (memory-service leaf > memory service python > agent LLM
// call > environment > runner between calls > runner outside episodes > idle). No gaps, no overlap,
// so any instant has one answer and the pieces of a range add up to the range.
let WHO=[],MSHADE={},MSHADES=['#e76624','#9a2f0c','#f2a65a','#5c1a06'];   // memory LLM calls by how their prompt begins
function mshade(a){const inf=a[7]||{};const k=(inf.prompt||'').slice(0,40);if(!(k in MSHADE))MSHADE[k]=MSHADES[Math.min(Object.keys(MSHADE).length,MSHADES.length-1)];return MSHADE[k]}
function mlabel(a){const inf=a[7]||{};return (D.memory_backend||'memory system')+' LLM call'+(inf.prompt?': “'+inf.prompt.slice(0,40)+'…”':'')}
function whoBuild(){const be=D.memory_backend||'memory system',P=[];
 for(const a of D.actions){const k=mkind(a);if(!k)continue;let p,lab,col;
  if(k==='mllm'){p=5;lab=mlabel(a);col=mshade(a)}else if(k==='embed'){p=5;lab=be+' embedding call';col=MK.embed}else if(k==='store'){p=5;lab=be+' store write';col=MK.store}
  else if(k==='mother'){p=5;lab=be+' (python)';col=MK.mpy}else if(k==='rmem'){p=4;lab=be+' (python)';col=MK.mpy}else if(k==='agent'){p=3;lab='agent LLM call';col=MK.agent}
  else if(k==='env'){p=2;lab='environment';col=MK.env}else continue;P.push([a[0],a[1],p,lab,col,a])}
 for(const e of D.episodes)P.push([e[0],e[1],1,'runner between calls',MK.glue,null]);
 for(const a of D.actions)if(a[3]==='runner'&&a[5]&&!D.episodes.some(e=>a[0]>=e[0]&&a[1]<=e[1]))P.push([a[0],a[1],.5,'runner: '+a[2],MK.out,a]);
 const ev=[];P.forEach((x,i)=>{ev.push([x[0],1,i]);ev.push([x[1],-1,i])});ev.sort((u,v)=>u[0]-v[0]||u[1]-v[1]);
 const act=new Set(),segs=[];let cur=null,t0=FULL[0];
 const top=()=>{let b=null;for(const i of act){const x=P[i];if(!b||x[2]>b[2]||(x[2]===b[2]&&x[0]>b[0]))b=x}return b};
 const idle={label:'idle (outside episodes)',col:MK.idle,p:-1,a:null};
 for(const[t,d,i]of ev){if(d>0)act.add(i);else act.delete(i);const b=top();const nx=b?{label:b[3],col:b[4],p:b[2],a:b[5]}:idle;
  if(cur&&nx.label===cur.label&&nx.a===cur.a)continue;if(cur&&t>t0)segs.push(Object.assign({s:t0,e:t},cur));cur=nx;t0=t}
 if(cur&&FULL[1]>t0)segs.push(Object.assign({s:t0,e:FULL[1]},cur));WHO=segs;
 AG=[];const cnt={};for(const a of D.actions){if(mkind(a)!=='agent')continue;const ei=D.episodes.findIndex(e=>a[0]>=e[0]&&a[0]<e[1]);cnt[ei]=(cnt[ei]||0)+1;AG.push([a[0],ei,cnt[ei]])}}
let AG=[];
function whoWhere(t){const ei=D.episodes.findIndex(e=>t>=e[0]&&t<e[1]);if(ei<0)return D.episodes.length&&t<D.episodes[0][0]?'before episode 1':D.episodes.length&&t>=D.episodes[D.episodes.length-1][1]?'after the last episode':'between episodes';
 let turn=null,at=false;for(const[s,e,n]of AG){if(e!==ei||s>t)break;turn=n;at=true}if(!at)return D.episodes[ei][2];return D.episodes[ei][2]+' · turn '+turn}
function whoTable(){const[a,b]=R,q=document.getElementById('whoq').value.trim().toLowerCase(),min=document.getElementById('whomin').checked?1:0;const tb=document.querySelector('#whotab tbody');tb.replaceChildren();let n=0,shown=0;
 for(const sg of WHO){if(sg.e<a||sg.s>b)continue;const d=sg.e-sg.s;if(d<min)continue;const inf=(sg.a&&sg.a[7])||{};const what=sg.a?sg.a[2]+(inf.prompt?' · “'+inf.prompt+'…”':''):sg.label;
  if(q&&!(sg.label.toLowerCase().includes(q)||what.toLowerCase().includes(q)))continue;n++;if(shown>=600)continue;shown++;
  const tr=h('tr',{},h('td',{},fmtT(sg.s)),h('td',{},wall(sg.s)),h('td',{},fmtDur(d)),h('td',{},h('span',{style:'display:inline-flex;gap:5px;align-items:center'},h('span',{class:'dot',style:'background:'+sg.col}),sg.label)),
   h('td',{},what),h('td',{},whoWhere(sg.s)),h('td',{},inf.prompt_tok!=null||inf.gen_tok!=null?si(inf.prompt_tok||0)+' → '+si(inf.gen_tok||0):''));
  tr.onclick=()=>{const pad=Math.max(2,d*.15);setRange([Math.max(FULL[0],sg.s-pad),Math.min(FULL[1],sg.e+pad)]);rangeSel.value='custom'};tb.append(tr)}
 document.getElementById('whoinfo').textContent=n+' pieces in range'+(n>shown?' (first '+shown+' shown)':'')}
function whoAt(t){let lo=0,hi=WHO.length;while(lo<hi){const m=(lo+hi)>>1;if(WHO[m].e<=t)lo=m+1;else hi=m}return WHO[lo]&&WHO[lo].s<=t?WHO[lo]:null}
const STORE_RE=/sqlite|qdrant|vector|store|faiss|chroma|index|graph|neo4j|\bdb\b|history|upsert|insert/i;
function mkind(a){const op=a[2],g=a[3];
 if(g==='memory'){if(op.startsWith('memory.'))return op.includes('.update.')?'upd':op.includes('.retrieval.')?'ret':'init';
  if(!a[8])return null;if(/embed/i.test(op))return'embed';if(op.startsWith('LLM.'))return'mllm';if(STORE_RE.test(op))return'store';return'mother'}
 if(g==='runner'){if(op.startsWith('memory.'))return'rmem';if(/^(environment|env)\./.test(op))return'env';if(op.startsWith('LLM.')&&!/embed/i.test(op))return'agent'}
 return null}
const charts=[];const visible=new Set();
function h(tag,attrs,...kids){const e=document.createElement(tag);for(const[k,v]of Object.entries(attrs||{})){if(k==='class')e.className=v;else if(k==='style')e.style.cssText=v;else if(k.startsWith('on'))e.addEventListener(k.slice(2),v);else e.setAttribute(k,v)}
 for(const c of kids){if(c==null)continue;e.append(c.nodeType?c:document.createTextNode(String(c)))}return e}
// fixed colour per entity, by its dimension's order (never re-assigned when filters change)
const colorCache={};
function color(dim,ent){const k=dim+'|'+ent;if(colorCache[k])return colorCache[k];let c;
 if(dim==='fixed'){c=null}else{const list=D.dims[dim]||[];const i=list.indexOf(ent);
  if(dim==='group'&&!['llm','embed','memory','runner','env','webshop','classifier','java'].includes(ent)){const j=list.filter(g=>!['llm','embed','memory','runner','env','webshop','classifier','java'].includes(g)).indexOf(ent);c=GREY[j%GREY.length]}
  else c=i>=0&&i<8?css(SLOTS[i]):GREY[(i-8)%GREY.length]}
 return colorCache[k]=c}
function pcolor(p,ent){if(p.dim!=='fixed')return color(p.dim,ent);const i=p.keys.indexOf(ent);return i<8?css(SLOTS[i]):GREY[(i-8)%GREY.length]}
// formatting
function sig(v){const a=Math.abs(v);if(a===0)return'0';if(a>=100)return v.toFixed(0);if(a>=10)return v.toFixed(1);if(a>=1)return v.toFixed(2);if(a>=.01)return v.toFixed(3);return v.toExponential(1)}
function bin(v){const u=['B','KiB','MiB','GiB','TiB','PiB'];let i=0;while(Math.abs(v)>=1024&&i<u.length-1){v/=1024;i++}return sig(v)+' '+u[i]}
function si(v){const u=['','k','M','G','T','P'];let i=0;while(Math.abs(v)>=1000&&i<u.length-1){v/=1000;i++}return sig(v)+u[i]}
function fmt(v,unit){if(v==null||Number.isNaN(v))return'–';switch(unit){case'B':return bin(v);case'B/s':return bin(v)+'/s';case'/s':return si(v)+'/s';
 case'%':return sig(v)+'%';case'cores':return sig(v);case'':return si(v);default:return sig(v)+' '+unit}}
function fmtT(s){s=Math.max(0,s);const hh=Math.floor(s/3600),mm=Math.floor(s%3600/60),ss=s%60;
 return(hh?hh+':'+String(mm).padStart(2,'0'):String(mm))+':'+(ss<10?'0':'')+(Number.isInteger(ss)?ss:ss.toFixed(ss<10?1:0))}
function fmtDur(s){if(s<1)return(s*1e3).toFixed(s<.01?2:0)+' ms';if(s<60)return s.toFixed(s<10?2:1)+' s';return fmtT(Math.round(s))}
function wall(t){const d=new Date(Number(BigInt(D.wall0_ns)/1000000n)+t*1e3);return d.toLocaleTimeString([], {hour12:false})}
function lb(a,x){let lo=0,hi=a.length;while(lo<hi){const m=(lo+hi)>>1;if(a[m]<x)lo=m+1;else hi=m}return lo}
function niceStep(span,n){const raw=span/n,p=Math.pow(10,Math.floor(Math.log10(raw))),f=raw/p;return(f<1.5?1:f<3?2:f<7?5:10)*p}
function timeStep(span,px){const want=span/Math.max(2,px/90);const c=[.1,.2,.5,1,2,5,10,15,30,60,120,300,600,900,1800,3600,7200];for(const x of c)if(x>=want)return x;return 14400}
function dimOn(dim,ent){return dim==='fixed'||!off[dim].has(ent)}
function setupCanvas(c){const r=c.getBoundingClientRect(),dpr=window.devicePixelRatio||1;const w=Math.max(1,Math.round(r.width*dpr)),hh=Math.max(1,Math.round(r.height*dpr));
 if(c.width!==w||c.height!==hh){c.width=w;c.height=hh}const x=c.getContext('2d');x.setTransform(dpr,0,0,dpr,0,0);return[x,r.width,r.height]}
const M={l:74,r:10,t:6,b:18};
// ---------------------------------------------------------------- charts
class Chart{
 constructor(p,host){this.p=p;this.hidden=new Set();this.dirty=true;
  this.leg=h('div',{class:'legend'});this.base=h('canvas');this.ov=h('canvas',{class:'ov'});this.wrap=h('div',{class:'wrap'},this.base,this.ov);
  this.card=h('div',{class:'card'},h('div',{class:'head'},h('span',{class:'title'},p.title),h('span',{class:'unit'},p.unit?'('+p.unit+')':''),
   (p.shared&&sharedOn())?badge(p.shared,p.shared_why):h('span',{}),h('span',{class:'note'},p.note||'')),this.leg,this.wrap);host.append(this.card);this.card._chart=this;
  for(const k of p.keys){const s=h('span',{},h('b',{style:'border-color:'+pcolor(p,k)}),k);s.dataset.k=k;
   s.onclick=()=>{this.hidden.has(k)?this.hidden.delete(k):this.hidden.add(k);s.classList.toggle('off');this.dirty=true;this.draw()};this.leg.append(s)}
  attachPointer(this.ov,this)}
 keys(){return this.p.keys.filter(k=>dimOn(this.p.dim,k)&&!this.hidden.has(k))}
 legendSync(){for(const s of this.leg.children){s.style.display=dimOn(this.p.dim,s.dataset.k)?'':'none'}}
 x(t){return M.l+(t-R[0])/(R[1]-R[0])*(this.w-M.l-M.r)}
 tAt(px){return R[0]+(px-M.l)/(this.w-M.l-M.r)*(R[1]-R[0])}
 draw(){if(!visible.has(this.card))return;this.dirty=false;const[c,w,hh]=setupCanvas(this.base);this.w=w;this.h=hh;c.clearRect(0,0,w,hh);
  const p=this.p,keys=this.keys(),i0=Math.max(0,lb(T,R[0])-1),i1=Math.min(N-1,lb(T,R[1])+1);
  let lo=Infinity,hi=-Infinity;for(const k of keys){const a=D.series[p.id+'|'+k];for(let i=i0;i<=i1;i++){const v=a[i];if(v==null)continue;if(v<lo)lo=v;if(v>hi)hi=v}}
  this.empty=!isFinite(lo);if(this.empty){lo=0;hi=1}
  if(p.zero)lo=Math.min(0,lo);if(p.max!=null)hi=Math.max(hi,p.max>hi?Math.min(p.max,hi*1.05||1):hi);if(hi===lo)hi=lo+1;if(p.cap!=null&&p.cap<=hi*2.5)hi=Math.max(hi,p.cap);
  if(!p.zero){const pad=(hi-lo)*.08;lo-=pad;hi+=pad}
  const st=niceStep(hi-lo,3);lo=Math.floor(lo/st)*st;hi=Math.ceil(hi/st)*st;if(p.max!=null&&hi>p.max&&p.max>=lo+st)hi=Math.max(hi,p.max);
  this.lo=lo;this.hi=hi;const Y=v=>M.t+(1-(v-lo)/(hi-lo))*(hh-M.t-M.b);this.Y=Y;
  // bands: throttling on GPU charts (or all when the overlay is on), episodes
  if(ovl.throttle&&(p.sec==='GPU'||ovl.throttleAll)){const gpus=p.dim==='gpu'?keys:D.dims.gpu.filter(g=>!off.gpu.has(g));for(const g of gpus){const a=D.series['_thr|'+g];if(!a)continue;
   c.fillStyle='rgba(220,60,61,.13)';let s=null;for(let i=i0;i<=i1+1;i++){const on=i<=i1&&a[i];if(on&&s==null)s=i;else if(!on&&s!=null){const xa=this.x(T[Math.max(0,s-1)]),xb=this.x(T[i-1]);c.fillRect(Math.max(M.l,xa),M.t,Math.max(1,Math.min(w-M.r,xb)-Math.max(M.l,xa)),hh-M.t-M.b);s=null}}}}
  if(ovl.caller&&(p.sec==='GPU'||p.sec==='vLLM')){for(const a of D.actions){if(!a[6]||a[1]<R[0]||a[0]>R[1]||off.group.has(a[3]))continue;const k=mkind(a);if(k!=='agent'&&k!=='mllm')continue;
   c.fillStyle=k==='agent'?'rgba(51,140,237,.11)':'rgba(231,102,36,.17)';const xa=Math.max(M.l,this.x(a[0])),xb=Math.min(w-M.r,this.x(a[1]));c.fillRect(xa,M.t,Math.max(1,xb-xa),hh-M.t-M.b)}}
  c.strokeStyle=css('--grid');c.lineWidth=1;c.fillStyle=css('--text-secondary');c.font='11px system-ui,sans-serif';c.textAlign='right';c.textBaseline='middle';
  for(let v=lo;v<=hi+st*1e-6;v+=st){const y=Math.round(Y(v))+.5;c.beginPath();c.moveTo(M.l,y);c.lineTo(w-M.r,y);c.stroke();c.fillText(fmt(v,p.unit),M.l-6,y)}
  c.textAlign='center';c.textBaseline='top';const ts=timeStep(R[1]-R[0],w-M.l-M.r);for(let t=Math.ceil(R[0]/ts)*ts;t<=R[1];t+=ts){const x=this.x(t);c.fillText(fmtT(+t.toFixed(1)),x,hh-M.b+4)}
  c.strokeStyle=css('--axis');c.beginPath();c.moveTo(M.l,Math.round(Y(Math.max(lo,0)))+.5);c.lineTo(w-M.r,Math.round(Y(Math.max(lo,0)))+.5);c.stroke();
  if(p.cap!=null&&p.cap>=lo&&p.cap<=hi){const y=Math.round(Y(p.cap))+.5;c.setLineDash([6,4]);c.strokeStyle='#d97706';c.beginPath();c.moveTo(M.l,y);c.lineTo(w-M.r,y);c.stroke();c.setLineDash([]);c.fillStyle='#d97706';c.textAlign='right';c.textBaseline='bottom';c.fillText('capacity '+fmt(p.cap,p.unit),w-M.r-4,y-1)}
  if(ovl.episodes){c.setLineDash([3,3]);c.strokeStyle='#5a5a5a';for(const e of D.episodes)for(const t of[e[0],e[1]])if(t>=R[0]&&t<=R[1]){const x=Math.round(this.x(t))+.5;c.beginPath();c.moveTo(x,M.t);c.lineTo(x,hh-M.b);c.stroke()}c.setLineDash([])}
  c.save();c.beginPath();c.rect(M.l,0,w-M.l-M.r,hh);c.clip();c.lineWidth=1.5;c.lineJoin='round';
  for(const k of keys){const a=D.series[p.id+'|'+k];c.strokeStyle=pcolor(p,k);c.beginPath();let col=null,mn,mx,first,last,started=false;
   const flush=()=>{if(col==null)return;const y=Y(first);started?c.lineTo(col,y):c.moveTo(col,y);if(mn!==mx){c.lineTo(col,Y(mn));c.lineTo(col,Y(mx))}c.lineTo(col,Y(last));started=true};
   for(let i=i0;i<=i1;i++){const v=a[i];if(v==null){flush();col=null;started=false;continue}const cx=Math.round(this.x(T[i]));
    if(cx!==col){flush();col=cx;mn=mx=first=last=v}else{if(v<mn)mn=v;if(v>mx)mx=v;last=v}}flush();c.stroke()}
  c.restore();
  if(this.empty){c.fillStyle=css('--text-secondary');c.textAlign='left';c.fillText(keys.length?'no data in this range':'all series filtered out',M.l+8,M.t+8)}
  this.drawOv()}
 drawOv(){if(!visible.has(this.card))return;const[c,w,hh]=setupCanvas(this.ov);c.clearRect(0,0,w,hh);
  if(sel){const a=this.x(Math.min(sel[0],sel[1])),b=this.x(Math.max(sel[0],sel[1]));c.fillStyle='rgba(51,140,237,.15)';c.fillRect(a,M.t,b-a,hh-M.t-M.b)}
  if(hoverT!=null&&hoverT>=R[0]&&hoverT<=R[1]){const i=nearest(hoverT),x=Math.round(this.x(T[i]))+.5;c.strokeStyle='#bdbdbd';c.lineWidth=1;c.beginPath();c.moveTo(x,M.t);c.lineTo(x,hh-M.b);c.stroke();
   if(this.Y)for(const k of this.keys()){const v=D.series[this.p.id+'|'+k][i];if(v==null)continue;c.fillStyle=pcolor(this.p,k);c.strokeStyle=css('--surface-1');c.lineWidth=2;c.beginPath();c.arc(x,this.Y(v),3.5,0,7);c.fill();c.stroke()}}}
 tip(i){const p=this.p,rows=[];for(const k of this.keys()){const v=D.series[p.id+'|'+k][i];rows.push([pcolor(p,k),fmt(v,p.unit)+(p.cap&&v!=null?' · '+sig(100*v/p.cap)+'% of '+fmt(p.cap,p.unit):''),k])}return rows}
}
function nearest(t){let i=lb(T,t);if(i>=N)i=N-1;if(i>0&&Math.abs(T[i-1]-t)<Math.abs(T[i]-t))i--;return i}
// pointer: crosshair, drag-zoom, double-click reset, shared by charts and timeline
function attachPointer(cv,obj){let down=null;
 cv.addEventListener('pointerdown',e=>{const r=cv.getBoundingClientRect();down={x:e.clientX-r.left,t:obj.tAt(e.clientX-r.left)};cv.setPointerCapture(e.pointerId)});
 cv.addEventListener('pointermove',e=>{const r=cv.getBoundingClientRect(),px=e.clientX-r.left,t=obj.tAt(px);
  if(down&&Math.abs(px-down.x)>4){sel=[down.t,t];hideTip()}else if(!down){obj.hover?obj.hover(e,px,e.clientY-r.top,t):chartHover(obj,e,t)}
  hoverT=Math.max(R[0],Math.min(R[1],t));drawOverlays()});
 cv.addEventListener('pointerup',e=>{const r=cv.getBoundingClientRect(),px=e.clientX-r.left;
  if(down&&Math.abs(px-down.x)>4){const a=Math.max(FULL[0],Math.min(sel[0],sel[1])),b=Math.min(FULL[1],Math.max(sel[0],sel[1]));sel=null;if(b-a>1e-3)setRange([a,b])}
  else if(down&&obj.click)obj.click(px,e.clientY-r.top);down=null;sel=null;drawOverlays()});
 cv.addEventListener('pointerleave',()=>{hoverT=null;hideTip();drawOverlays()});
 cv.addEventListener('dblclick',()=>{setRange(FULL.slice());rangeSel.value='all'})}
const tipEl=()=>document.getElementById('tip');
function showTip(e,title,rows){const t=tipEl();t.replaceChildren(h('div',{class:'t'},title));for(const[c,v,k]of rows)t.append(h('div',{class:'r'},c?h('span',{class:'key',style:'border-color:'+c}):null,h('b',{},v),h('em',{},k)));
 t.style.display='block';const W=t.offsetWidth,H=t.offsetHeight;let x=e.clientX+14,y=e.clientY+14;if(x+W>innerWidth-6)x=e.clientX-W-14;if(y+H>innerHeight-6)y=e.clientY-H-14;t.style.left=x+'px';t.style.top=y+'px'}
function hideTip(){tipEl().style.display='none'}
function chartHover(ch,e,t){if(t<R[0]||t>R[1]){hideTip();return}const i=nearest(t);const ex=[];
 for(const g of D.dims.gpu){const a=D.series['_thr|'+g];if(a&&a[i])ex.push([css('--critical'),'thermal / HW throttle',g])}
 {const sg=whoAt(T[i]);if(sg){const inf=(sg.a&&sg.a[7])||{};if(inf.prompt)ex.unshift([null,'“'+inf.prompt+'…”',sg.a[2]]);ex.unshift([sg.col,sg.label+' · '+fmtDur(T[i]-sg.s)+' in, '+fmtDur(sg.e-sg.s)+' long · '+whoWhere(T[i]),'working now'])}}
 showTip(e,fmtT(T[i])+'  ·  '+wall(T[i]),ch.tip(i).concat(ex))}
let ovPending=false;function drawOverlays(){if(ovPending)return;ovPending=true;requestAnimationFrame(()=>{ovPending=false;for(const c of charts)c.drawOv();TL.drawOv()})}
// ---------------------------------------------------------------- timeline
const TL={lanes:[],
 build(){const L=[];if(D.episodes.length)L.push({name:'episodes',kind:'ep'});if(WHO.length)L.push({name:'who was working',kind:'who'});
  const be=D.memory_backend||'memory system';const hasMem=D.actions.some(a=>a[3]==='memory');
  if(AG.length)L.push({name:'agent turns',kind:'turn',g:'runner'});else L.push({name:'LLM calls',kind:'llm'});
  if(hasMem){L.push({name:be+' calls',kind:'mop',g:'memory'});L.push({name:be+' inside',kind:'mint',g:'memory'})}
  if(D.actions.some(a=>mkind(a)==='env'))L.push({name:'environment',kind:'env',g:'env'});
  const covered=new Set(['runner','memory','env']);const gs=[...new Set(D.actions.filter(a=>a[5]&&!a[6]&&!covered.has(a[3])).map(a=>a[3]))];const order=D.dims.group;gs.sort((a,b)=>(order.indexOf(a)+1||99)-(order.indexOf(b)+1||99));
  for(const g of gs)L.push({name:g+' actions',kind:'grp',g});for(const g of D.dims.gpu)L.push({name:g+' throttle',kind:'thr',g});this.lanes=L;
  const lg=document.getElementById('mlegend');lg.replaceChildren(h('b',{},'How to read it: '),'top to bottom, each lane answers one question. ',h('b',{},'who was working'),' cuts the whole run into pieces with exactly one worker: ',
   ...[['agent','agent LLM call'],['env','environment step'],['glue','runner between calls'],['out','runner outside episodes']].flatMap(([k,l])=>[h('span',{class:'dot',style:'background:'+MK[k]+';margin-left:6px'}),' '+l]),
   ...(hasMem?[', '+be+': '].concat(...[['embed','embedding'],['store','store write'],['mpy','python']].map(([k,l])=>[h('span',{class:'dot',style:'background:'+MK[k]+';margin-left:6px'}),' '+l])):[]),
   h('br'),h('b',{},'agent turns'),' one bar per turn, numbered. ',...(hasMem?[h('b',{},be+' calls'),' one bar per memory write (',h('span',{class:'dot',style:'background:'+MK.upd}),' add k = k-th write of the episode) or read (',h('span',{class:'dot',style:'background:'+MK.ret}),' search). ',h('b',{},be+' inside'),' what it did meanwhile; its LLM calls are shaded by prompt: ']:[]));
  if(hasMem){for(const a of D.actions)if(mkind(a)==='mllm')mshade(a);Object.entries(MSHADE).forEach(([k,c],i)=>lg.append(h('span',{class:'dot',style:'background:'+c+';margin-left:6px'}),' “'+(k||'no prompt')+'…”'))}
  document.getElementById('tlwrap').style.height=(L.length*20+26)+'px';this.cv=document.getElementById('tl');this.ovc=document.getElementById('tlov');attachPointer(this.ovc,this)},
 items(l){if(l.g&&off.group.has(l.g))return[];if(l.kind==='ep')return D.episodes.map(e=>({s:e[0],e:e[1],label:e[2]}));
  if(l.kind==='llm')return D.actions.filter(a=>a[6]&&!off.group.has(a[3])).map(a=>{const k=mkind(a);return{s:a[0],e:a[1],a,col:k==='agent'?MK.agent:k==='mllm'?MK.mllm:null}});   // same colours as the caller bands
  if(l.kind==='grp')return D.actions.filter(a=>a[5]&&!a[6]&&a[3]===l.g).map(a=>({s:a[0],e:a[1],a}));
  if(l.kind==='who')return WHO.filter(sg=>!off.group.has(sg.a?sg.a[3]:sg.label==='environment'?'env':/^runner|between/.test(sg.label)?'runner':'')).map(sg=>({s:sg.s,e:sg.e,col:sg.col,label:sg.label}));
  if(l.kind==='turn'){const out=[];let i=0;for(const a of D.actions){if(mkind(a)!=='agent')continue;const g=AG[i++];out.push({s:a[0],e:a[1],a,col:MK.agent,text:g?String(g[2]):''})}return out}
  if(l.kind==='env')return D.actions.filter(a=>mkind(a)==='env').map(a=>({s:a[0],e:a[1],a,col:MK.env}));
  if(l.kind==='mop'){const out=[];let ep=-1,k=0;for(const a of D.actions){const m=mkind(a);if(m!=='upd'&&m!=='ret'&&m!=='init')continue;if(!a[5])continue;const ei=D.episodes.findIndex(e=>a[0]>=e[0]&&a[0]<e[1]);if(ei!==ep){ep=ei;k=0}
    const text=m==='upd'?'add '+(++k):m==='ret'?'search':'init';out.push({s:a[0],e:a[1],a,col:MK[m],text})}return out}
  if(l.kind==='mint')return D.actions.filter(a=>a[3]==='memory'&&!a[5]).map(a=>{const k=mkind(a);return k&&MK[k]&&k!=='upd'&&k!=='ret'&&k!=='init'?{s:a[0],e:a[1],a,col:k==='mllm'?mshade(a):MK[k]}:null}).filter(Boolean);return[]},
 x(t){return M.l+60+(t-R[0])/(R[1]-R[0])*(this.w-M.l-60-M.r)},tAt(px){return R[0]+(px-M.l-60)/(this.w-M.l-60-M.r)*(R[1]-R[0])},
 laneY(i){return 4+i*20},
 draw(){const[c,w,hh]=setupCanvas(this.cv);this.w=w;c.clearRect(0,0,w,hh);c.font='11px system-ui,sans-serif';c.textBaseline='middle';
  const x0=M.l+60,x1=w-M.r;this.cache=[];
  this.lanes.forEach((l,li)=>{const y=this.laneY(li);c.fillStyle=css('--text-secondary');c.globalAlpha=l.g&&off.group.has(l.g)?.35:1;c.textAlign='right';c.fillText(l.name,x0-8,y+8);c.globalAlpha=1;
   c.fillStyle='#202020';c.fillRect(x0,y,x1-x0,16);const items=[];
   if(l.kind==='thr'){const a=D.series['_thr|'+l.g],pw=D.series['_pwr|'+l.g];for(const[arr,col,lab]of[[pw,'rgba(251,179,21,.55)','power cap (sw_power)'],[a,css('--critical'),'thermal / HW throttle']]){if(!arr)continue;let s=null;
     for(let i=0;i<=N;i++){const on=i<N&&arr[i];if(on&&s==null)s=i;else if(!on&&s!=null){items.push({s:T[Math.max(0,s-1)],e:T[i-1],label:lab,col});s=null}}}}
   else items.push(...this.items(l));
   for(const it of items){if(it.e<R[0]||it.s>R[1])continue;const xa=Math.max(x0,this.x(it.s)),xb=Math.min(x1,this.x(it.e));let col=it.col;
    if(!col)col=l.kind==='ep'?'#5c5c5c':color('group',it.a[3]);c.globalAlpha=hlOp&&it.a&&it.a[2]!==hlOp?.18:(l.kind==='ep'?1:.85);c.fillStyle=col;c.fillRect(xa,y+1,Math.max(1.5,xb-xa),14);
    if(it.a&&it.a[7]&&it.a[7].error){c.fillStyle=css('--critical');c.fillRect(xa,y+12,Math.max(1.5,xb-xa),3)}
    c.globalAlpha=1;if(l.kind==='ep'&&xb-xa>60){c.fillStyle='#efefef';c.textAlign='left';c.fillText(it.label,xa+5,y+8)}
    else if(it.text&&xb-xa>(it.text.length>2?34:14)){c.fillStyle='#fff';c.textAlign='center';c.fillText(it.text,(xa+xb)/2,y+8)}it.li=li;items._x=1;this.cache.push(it)}});
  c.fillStyle=css('--text-secondary');c.textAlign='center';c.textBaseline='top';const ts=timeStep(R[1]-R[0],x1-x0);const yb=this.laneY(this.lanes.length)+2;
  for(let t=Math.ceil(R[0]/ts)*ts;t<=R[1];t+=ts)c.fillText(fmtT(+t.toFixed(1)),this.x(t),yb);this.drawOv()},
 hit(px,py){const li=Math.floor((py-4)/20);const t=this.tAt(px),tol=3*(R[1]-R[0])/(this.w-M.l-60-M.r);let best=null;
  for(const it of this.cache||[])if(it.li===li&&it.s-tol<=t&&it.e+tol>=t){if(!best||(it.e-it.s)<(best.e-best.s))best=it}return best},
 hover(e,px,py,t){const it=this.hit(px,py);if(!it){hideTip();return}const rows=[];
  if(it.a){const a=it.a;rows.push([it.col||color('group',a[3]),fmtDur(a[1]-a[0]),(it.text?it.text+' · ':'')+a[2]],[null,whoWhere(it.s),a[3]+' · pid '+a[4]]);const pr=(a[7]||{}).prompt;if(pr)rows.push([null,'“'+pr+'…”','prompt begins']);
   const inf=a[7]||{};for(const[k,lab,f]of[['prompt_tok','prompt tokens',si],['gen_tok','generated tokens',si],['prefix_hit_tok','prefix-cache hit tokens',si],
    ['queue_s','vLLM queue',fmtDur],['prefill_s','prefill',fmtDur],['decode_s','decode',fmtDur],['in_flight','other requests in flight at start',String]])if(inf[k]!=null)rows.push([null,f(inf[k]),lab]);
   if(inf.error)rows.push([css('--critical'),'error','action_error'])}
  else{rows.push([it.col||null,fmtDur(it.e-it.s),it.label]);if(WHO.length&&it.label&&!/throttle|power cap/.test(it.label)){const sg=whoAt(it.s+1e-6);if(sg&&sg.a){const inf=sg.a[7]||{};rows.push([null,sg.a[2]+(inf.prompt?' · “'+inf.prompt+'…”':''),whoWhere(it.s)]);if(inf.gen_tok!=null)rows.push([null,si(inf.prompt_tok||0)+' → '+si(inf.gen_tok||0),'tokens in → out'])}else rows.push([null,whoWhere(it.s),''])}}
  showTip(e,fmtT(it.s)+' → '+fmtT(it.e)+'  ·  '+wall(it.s),rows)},
 click(px,py){const it=this.hit(px,py);if(!it)return;const pad=Math.max(2,(it.e-it.s)*.15);setRange([Math.max(FULL[0],it.s-pad),Math.min(FULL[1],it.e+pad)]);rangeSel.value='custom'},
 drawOv(){const[c,w,hh]=setupCanvas(this.ovc);c.clearRect(0,0,w,hh);const yb=this.laneY(this.lanes.length);
  if(sel){const a=this.x(Math.min(...sel)),b=this.x(Math.max(...sel));c.fillStyle='rgba(51,140,237,.18)';c.fillRect(a,0,b-a,yb)}
  if(hoverT!=null){const x=Math.round(this.x(hoverT))+.5;c.strokeStyle='#bdbdbd';c.beginPath();c.moveTo(x,0);c.lineTo(x,yb);c.stroke()}}};
// ---------------------------------------------------------------- range, tiles, table
let rangeSel;
function setRange(r){R=r;document.getElementById('rtxt').textContent=fmtT(R[0])+' – '+fmtT(R[1])+'  ('+fmtDur(R[1]-R[0])+')';redrawAll()}
function redrawAll(){for(const c of charts){c.dirty=true;c.draw()}TL.draw();tiles();table();whoTable()}
function integ(key,a,b){const s=D.series[key];if(!s)return null;let tot=0,any=false;const i0=lb(T,a),i1=lb(T,b);
 for(let i=Math.max(1,i0);i<Math.min(N,i1+1);i++){const v=s[i];if(v==null)continue;const lo=Math.max(a,T[i-1]),hi=Math.min(b,T[i]);if(hi>lo){tot+=v*(hi-lo);any=true}}return any?tot:null}
function stat(key,a,b,fn){const s=D.series[key];if(!s)return null;const i0=lb(T,a),i1=Math.min(N-1,lb(T,b));let acc=[];for(let i=i0;i<=i1;i++)if(s[i]!=null)acc.push(s[i]);return acc.length?fn(acc):null}
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length,max=a=>Math.max(...a);
function badge(kind,why){return h('span',{class:'badge '+kind,title:why},kind==='mixed'?'node-wide: others included':'shared hardware')}
function sharedOn(){return D.shared_node!==false}
function tile(k,v,d,status,shared){const t=h('div',{class:'tile'},h('div',{class:'k'},k,(shared&&sharedOn())?badge(shared[0],shared[1]):''),h('div',{class:'v'},v));if(d)t.append(h('div',{class:'d'},d));
 if(status){const[lvl,txt]=status,icon={good:'✓',warning:'!',serious:'!',critical:'✕'}[lvl];t.append(h('div',{class:'status'},h('i',{style:'background:'+css('--'+lvl)},icon),txt))}return t}
function tiles(){const el=document.getElementById('tiles');el.replaceChildren();const[a,b]=R;
 el.append(tile('Range',fmtDur(b-a),wall(a)+' → '+wall(b)));
 const llm=D.actions.filter(x=>x[6]&&x[0]>=a&&x[1]<=b);let pt=0,gt=0,na=0,nm=0;for(const x of llm){pt+=(x[7]&&x[7].prompt_tok)||0;gt+=(x[7]&&x[7].gen_tok)||0;const k=mkind(x);if(k==='agent')na++;else if(k==='mllm')nm++}
 el.append(tile('LLM calls',String(llm.length),(na||nm?na+' agent · '+nm+' memory system · ':'')+si(pt)+' prompt · '+si(gt)+' generated tokens'));
 {// episode time by who was working: the WHO pieces inside the range (and inside episodes, when any)
  const eps=D.episodes.filter(e=>e[1]>a&&e[0]<b);const epT=eps.length?eps.reduce((t,e)=>t+Math.min(e[1],b)-Math.max(e[0],a),0):b-a;
  const C=eps.length?(s,e)=>{let t=0;for(const ep of eps){const lo=Math.max(s,ep[0],a),hi=Math.min(e,ep[1],b);if(hi>lo)t+=hi-lo}return t}:(s,e)=>Math.max(0,Math.min(e,b)-Math.max(s,a));
  const be=D.memory_backend||'memory system',W={};for(const sg of WHO){if(sg.e<a||sg.s>b)continue;const d=C(sg.s,sg.e);if(d>0)W[sg.label]=(W[sg.label]||0)+d}
  const n={rmem:0,mllm:0,upd:0,ret:0,embed:0,store:0};let mgen=0;
  for(const x of D.actions){if(x[1]<a||x[0]>b)continue;const k=mkind(x);if(k==='upd'||k==='ret'){if(x[5])n[k]++}else if(k in n){n[k]++;if(k==='mllm')mgen+=(x[7]&&x[7].gen_tok)||0}}
  const g=l=>W[l]||0,agent=g('agent LLM call'),mllm=Object.keys(W).filter(l=>l.startsWith(be+' LLM call')).reduce((t,l)=>t+W[l],0),memb=g(be+' embedding call'),mst=g(be+' store write'),mpy=g(be+' (python)'),mem=mllm+memb+mst+mpy,env=g('environment');
  if(epT>0&&(agent||mem)){const pc=v=>{const x=100*v/epT;return fmtDur(v)+' ('+(x>=10?x.toFixed(0):x>=1?x.toFixed(1):x>=.1?x.toFixed(1):x>0?'<0.1':'0')+'%)'},other=Math.max(0,epT-agent-mem-env);
   const st=mem>agent?['warning',be+' took more of the time than the agent\'s own LLM calls']:['good','the agent\'s own LLM calls took most of the time'];
   el.append(tile(eps.length?'Episode time: who was working':'Time in range: who was working',fmtDur(epT),'agent LLM '+pc(agent)+' · '+be+' '+pc(mem)+' · environment '+pc(env)+' · runner between calls '+pc(other),st));
   el.append(tile('Memory system · '+be,fmtDur(mem),'of '+fmtDur(epT)+' · ' +n.upd+' updates · '+n.ret+' retrievals · '+n.rmem+' calls, mean '+fmtDur(n.rmem?mem/n.rmem:0)+' · '+n.mllm+' LLM calls, '+si(mgen)+' generated tokens · inside: LLM '+pc(mllm)+', embeddings '+pc(memb)+' ('+n.embed+'), store writes '+pc(mst)+' ('+n.store+'), its Python '+pc(mpy)))}}
 for(const g of D.dims.gpu){if(off.gpu.has(g))continue;const u=stat('gutil|'+g,a,b,mean),thr=stat('_thr|'+g,a,b,mean),tm=stat('gtemp|'+g,a,b,max),sm=stat('gsm|'+g,a,b,mean);
  const pct=thr==null?null:thr*100;const st=pct==null?null:pct>5?['critical',sig(pct)+'% of time thermal/HW-throttled']:pct>0?['warning',sig(pct)+'% of time throttled']:['good','no thermal throttling'];
  const gi=((D.hardware&&D.hardware.gpus)||[]).find(x=>'GPU '+x.index===g),gm=stat('gmem|'+g,a,b,max);
  el.append(tile(g+' utilization'+(gi&&gi.name?' · '+gi.name:''),u==null?'–':sig(u)+'%',(gm!=null?'peak memory '+bin(gm)+(gi&&gi.mem_total?' of '+bin(gi.mem_total):'')+' · ':'')+'peak '+(tm==null?'–':tm+' °C')+' · mean SM '+(sm==null?'–':sig(sm)+' MHz')+(gi&&gi.max_sm_mhz?' of '+gi.max_sm_mhz:''),st,['perturbed','our GPU, but power and cooling are shared: neighbours\' heat lowers clocks and utilization']))}
 {let cs=null;for(const g of D.dims.group){if(off.group.has(g))continue;const m=stat('cpu|'+g,a,b,mean);if(m!=null)cs=(cs||0)+m}const hc=(D.hardware&&D.hardware.cpu)||{};
  if(cs!=null)el.append(tile('CPU used (mean)',sig(cs)+' cores',hc.job_cores?'of '+hc.job_cores+' allocated to the job'+(hc.node_cores?' · the node has '+hc.node_cores:''):'selected groups'))}
 const cm=stat('cgmem|current',a,b,max),cx=stat('cgmem|max',a,b,max),an=stat('cgmem|anon',a,b,max),fc=stat('cgmem|file',a,b,max);
 if(cm!=null){const base=an!=null?an:cm,fr=cx?base/cx:null,lbl=an!=null?'Job memory peak (anon)':'Job memory peak';
  const d=(an!=null?'processes '+bin(an)+(fc!=null?' · file cache '+bin(fc):'')+' · cgroup total '+bin(cm):'')+(cx?' · limit '+bin(cx):'');
  const st=fr==null?null:fr>.9?['serious',sig(fr*100)+'% of limit held by processes']:fr>.7?['warning',sig(fr*100)+'% of limit held by processes']:['good',sig(fr*100)+'% of limit held by processes'+(cm&&cx&&cm/cx>.95?'; the rest was page cache, reclaimed at the limit':'')];
  el.append(tile(lbl,bin(base),d,st))}
 let dw=0,dr=0;for(const g of D.dims.group){if(off.group.has(g))continue;dw+=integ('diskw|'+g,a,b)||0;dr+=integ('diskr|'+g,a,b)||0}
 el.append(tile('Storage I/O',bin(dr+dw),bin(dr)+' read · '+bin(dw)+' written (selected groups)',null,['perturbed','our bytes; the storage path is shared, so timing depends on other jobs\' I/O']));
 const lo=integ('netrx|lo',a,b),ns=D.hardware&&D.hardware.netns;if(lo!=null)el.append(tile(ns?'Loopback traffic (this job)':'Loopback traffic (node-wide)',bin(lo),ns?'the job IPC: runner, memory server, env server, vLLM, sampler scrapes (private network namespace)':'lo of the whole node: the job IPC plus other jobs on a shared node; see Network',ns?null:['mixed','node-wide lo: other jobs\' loopback traffic is added']));
 const ps=stat('psi|memory some',a,b,mean);if(ps!=null)el.append(tile('Memory pressure (PSI some)',sig(ps)+'%','mean share of time the job stalled on memory'))}
let sortCol=2,sortDir=-1;
function table(){const[a,b]=R,q=document.getElementById('opq').value.trim().toLowerCase();const agg=new Map();
 for(const x of D.actions){if(x[1]<a||x[0]>b||off.group.has(x[3]))continue;const key=x[2]+'\u0000'+x[3];let o=agg.get(key);if(!o)agg.set(key,o={op:x[2],g:x[3],d:[],err:0});o.d.push(x[1]-x[0]);if(x[7]&&x[7].error)o.err++}
 let rows=[...agg.values()].filter(o=>!q||o.op.toLowerCase().includes(q)||o.g.includes(q)).map(o=>{o.d.sort((x,y)=>x-y);const tot=o.d.reduce((x,y)=>x+y,0);
  return[o.op,o.g,o.d.length,tot,tot/o.d.length,o.d[Math.min(o.d.length-1,Math.floor(o.d.length*.5))],o.d[Math.min(o.d.length-1,Math.floor(o.d.length*.9))],o.d[o.d.length-1],o.err]});
 rows.sort((x,y)=>{const u=x[sortCol],v=y[sortCol];return(typeof u==='string'?u.localeCompare(v):u-v)*sortDir});
 const hd=['operation','group','count','total','mean','p50','p90','max','errors'];const th=document.querySelector('#tab thead');th.replaceChildren(h('tr',{},...hd.map((t,i)=>{const e=h('th',{},t+(i===sortCol?(sortDir<0?' ↓':' ↑'):''));
  e.onclick=()=>{if(sortCol===i)sortDir=-sortDir;else{sortCol=i;sortDir=i<2?1:-1}table()};return e})));
 const tb=document.querySelector('#tab tbody');tb.replaceChildren();for(const r of rows.slice(0,400)){const tr=h('tr',{class:hlOp===r[0]?'sel':''},
  h('td',{},r[0]),h('td',{},h('span',{style:'display:inline-flex;gap:5px;align-items:center'},h('span',{class:'dot',style:'background:'+color('group',r[1])}),r[1])),
  h('td',{},r[2]),h('td',{},fmtDur(r[3])),h('td',{},fmtDur(r[4])),h('td',{},fmtDur(r[5])),h('td',{},fmtDur(r[6])),h('td',{},fmtDur(r[7])),h('td',{},r[8]||''));
  tr.onclick=()=>{hlOp=hlOp===r[0]?null:r[0];TL.draw();table()};tb.append(tr)}
 document.getElementById('tabinfo').textContent=rows.length+' operations'+(rows.length>400?' (first 400 shown)':'')+(sharedOn()?' · durations on a shared node: other jobs can lengthen them (GPU clocks, cache, storage); counts are exact':'')}
// ---------------------------------------------------------------- filters
function chipRow(label,dim,items,colorOf){const g=h('div',{class:'fgroup'},h('span',{class:'lbl'},label));
 for(const it of items){const c=h('button',{class:'chip'+(off[dim].has(it)?' off':'')},colorOf?h('span',{class:'dot',style:'background:'+colorOf(it)}):null,it);
  c.onclick=()=>{off[dim].has(it)?off[dim].delete(it):off[dim].add(it);c.classList.toggle('off');applyFilters()};g.append(c)}return g}
function applyFilters(){for(const s of document.querySelectorAll('section[data-sec]'))s.style.display=off.sec.has(s.dataset.sec)?'none':'';
 for(const c of charts){const any=c.p.keys.some(k=>dimOn(c.p.dim,k));c.card.style.display=any?'':'none';c.legendSync()}redrawAll()}
function buildFilters(){const f=document.getElementById('filters');rangeSel=h('select',{});rangeSel.append(h('option',{value:'all'},'Whole run'));
 D.episodes.forEach((e,i)=>rangeSel.append(h('option',{value:String(i)},e[2]+' ('+fmtDur(e[1]-e[0])+')')));rangeSel.append(h('option',{value:'custom',hidden:''},'Custom (zoomed)'));
 rangeSel.onchange=()=>{const v=rangeSel.value;if(v==='all')setRange(FULL.slice());else if(v!=='custom'){const e=D.episodes[+v];setRange([e[0],e[1]])}};
 const reset=h('button',{},'Reset zoom');reset.onclick=()=>{rangeSel.value='all';setRange(FULL.slice())};
 f.append(h('div',{class:'fgroup'},h('span',{class:'lbl'},'Range'),rangeSel,reset,h('span',{class:'rangetxt',id:'rtxt'})));
 const secs=[...new Set(D.panels.map(p=>p.sec))];f.append(chipRow('Sections','sec',secs));
 {const gr=chipRow('Groups','group',D.dims.group,g=>color('group',g));const be=D.memory_backend;
  if(be&&D.dims.group.includes('memory')){const keep=new Set(['memory','llm','embed']);const btn=h('button',{class:'chip',style:'margin-left:10px;border-style:dashed'},'only '+be);let on=false;
   btn.onclick=()=>{on=!on;btn.classList.toggle('on',on);const q=document.getElementById('whoq');
    if(on){for(const g of D.dims.group)if(!keep.has(g))off.group.add(g);q.value=be}else{for(const g of D.dims.group)off.group.delete(g);q.value=''}
    for(const c of gr.querySelectorAll('.chip'))if(!c.style.borderStyle)c.classList.toggle('off',off.group.has(c.textContent));applyFilters()};
   gr.append(btn)}
  f.append(gr)}
 if(D.dims.gpu.length)f.append(chipRow('GPUs','gpu',D.dims.gpu,g=>color('gpu',g)));
 if(D.dims.iface.length){for(const i of D.dims.iface)if(!/^(lo|ib|en|eth)/.test(i))off.iface.add(i);f.append(chipRow('Interfaces','iface',D.dims.iface,i=>color('iface',i)))}
 if(D.dims.server.length)f.append(chipRow('vLLM','server',D.dims.server,s=>color('server',s)));
 const og=h('div',{class:'fgroup'},h('span',{class:'lbl'},'Overlays'));for(const[k,lab]of[['episodes','episode boundaries'],['caller','LLM caller bands: agent vs memory system'],['throttle','throttle bands: GPU charts'],['throttleAll','throttle bands: all charts']]){
  const c=h('button',{class:'chip'+(ovl[k]?'':' off')},lab);c.onclick=()=>{ovl[k]=!ovl[k];c.classList.toggle('off');redrawAll()};og.append(c)}f.append(og)}
// ---------------------------------------------------------------- start
async function load(){const b64=document.getElementById('data').textContent.trim();const bin=atob(b64);const u=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);
 if(typeof DecompressionStream==='undefined')throw new Error('This browser has no DecompressionStream; open the file in a current Chrome, Edge, Firefox or Safari.');
 const txt=await new Response(new Blob([u]).stream().pipeThrough(new DecompressionStream('gzip'))).text();return JSON.parse(txt)}
load().then(d=>{D=d;T=D.t;N=T.length;FULL=[T[0],T[N-1]];R=FULL.slice();whoBuild();
 document.getElementById('loading').remove();document.getElementById('app').style.display='';
 document.getElementById('sub').textContent=D.run+(D.host?'  ·  '+D.host:'')+'  ·  '+N+' samples every '+D.period+' s'+(D.gaps.length?'  ·  '+D.gaps.length+' sampler gaps':'')+(D.hw&&D.hw.reason?'  ·  HW counters off: '+D.hw.reason:'');
 {const hw=document.getElementById('hw');if(D.hardware_text){hw.append(h('b',{},'Hardware: '),D.hardware_text)}
  const sh=document.getElementById('shared');if(D.shared_node===false)sh.append(h('b',{},'Node to itself: '),'the job had every core of the node, so no other job ran beside it');
  else{sh.append(h('b',{},D.shared_node==null?'Node sharing unknown: ':'Shared node: '),(D.shared_node==null?'':'other jobs could run on the node. '),'Marks on the charts: ',badge('mixed','node-wide counter: other jobs\' activity is added to ours'),' ',badge('perturbed','our counter, shared hardware: other jobs can shift the value (cache, power and cooling, PCIe, storage paths)'),'. Unmarked charts are decided by this job alone (its own cores, memory and GPU objects).')}}
 buildFilters();TL.build();
 const io=new IntersectionObserver(es=>{for(const e of es){if(e.isIntersecting){visible.add(e.target);const c=e.target._chart;if(c&&c.dirty)c.draw()}else visible.delete(e.target)}},{rootMargin:'300px'});
 const host=document.getElementById('sections');let sec=null,grid=null;
 for(const p of D.panels){if(p.sec!==sec){sec=p.sec;const s=h('section',{'data-sec':sec},h('h2',{},sec));grid=h('div',{class:'grid'});s.append(grid);host.append(s)}
  const c=new Chart(p,grid);charts.push(c);io.observe(c.card)}
 document.getElementById('opq').addEventListener('input',table);document.getElementById('whoq').addEventListener('input',whoTable);document.getElementById('whomin').addEventListener('change',whoTable);
 let rt;addEventListener('resize',()=>{clearTimeout(rt);rt=setTimeout(redrawAll,120)});
 setRange(FULL.slice());applyFilters()}).catch(e=>{document.getElementById('loading').textContent='Could not load the data: '+e.message});
</script></body></html>
'''

if __name__ == '__main__':
    main()
