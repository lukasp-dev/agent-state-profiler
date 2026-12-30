"""The charts of the resource view (resource_view.py): which panels exist, and what each one's
values are a share of.

    PANELS              one row per chart: id, section, title, unit, dimension, zero-based,
                        fixed maximum, note
    make_panels(...)    the panels that have data, with their series keys in display order
    annotate(panels, hw)  capacity line and note from analysis/hardware.py, plus the
                        shared-node mark of each panel
    shared_node(hw)     whether other jobs could run on the node
"""
from agent_state_profiler.analysis.hardware import gib, gpu_summary

GIB = 2 ** 30
KIB = 1024
# Process groups in display (and colour) order; other groups follow, sorted.
GROUP_ORDER = ['llm', 'embed', 'memory', 'runner', 'env', 'webshop', 'classifier', 'java']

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
    ('vkvb', 'vLLM', 'KV cache held by running requests', 'B', 'server', True, None,
     'blocks of the requests in flight: prefill writes the prompt at once, then each decode step appends one token; freed when the request ends'),
    ('vkvp', 'vLLM', 'Prefix cache content (estimate)', 'B', 'server', True, None,
     'distinct KV blocks written so far, kept after their request ends so a later request with the same prefix reuses them'),
    ('vptok', 'vLLM', 'Prompt tokens', '/s', 'server', True, None, ''),
    ('vgtok', 'vLLM', 'Generated tokens', '/s', 'server', True, None, ''),
    ('vhit', 'vLLM', 'Prefix-cache hit rate', '%', 'server', True, 100, 'hits / queries in the interval'),
    ('vreq', 'vLLM', 'Requests finished', '/s', 'server', True, None, ''),
    ('vpre', 'vLLM', 'Preemptions', '/s', 'server', True, None, ''),
    ('scost', 'Sampler', 'Sampler cost per sample', 'ms', 'fixed', True, None, 'time to collect one sample, by part'),
]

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
# Why a panel is marked, by the shared resource behind it (SHARED_KIND).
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
NETWORK_PANELS = ('netrx', 'nettx', 'netrxp', 'nettxp')
PRIVATE_LO_NOTE = 'lo is this job alone (private network namespace)'
SHARED_LO_NOTE = ('node-wide: on a shared node lo also carries other jobs '
                  '(1 MB/s before this job had a server up, 2026-12-21)')


def _panel_of(key):
    return key.split('|', 1)[0]


def _entity_of(key):
    return key.split('|', 1)[1]


def dimensions(series):
    """The entities of each dimension, in display order: process groups, GPUs, network
    interfaces (lo first), vLLM servers (llm first)."""
    groups_seen = {_entity_of(k) for k in series if _panel_of(k) in ('cpu', 'rss', 'gprocmem')}
    return {
        'group': [g for g in GROUP_ORDER if g in groups_seen] + sorted(groups_seen - set(GROUP_ORDER)),
        'gpu': sorted({_entity_of(k) for k in series if k.startswith('gutil|')}, key=lambda x: int(x.split()[1])),
        'iface': sorted({_entity_of(k) for k in series if k.startswith('netrx|')}, key=lambda x: (x != 'lo', x)),
        'server': sorted({_entity_of(k) for k in series if k.startswith('vrun|')}, key=lambda x: (x != 'llm', x)),
    }


def make_panels(series, dims):
    """One dict per PANELS row that has series, with its keys (entities) ordered by dimension."""
    panels = []
    for panel_id, section, title, unit, dim, zero, fixed_max, note in PANELS:
        keys = [_entity_of(k) for k in series if _panel_of(k) == panel_id]
        if not keys:
            continue
        if dim != 'fixed':
            order = dims[dim]
            keys.sort(key=lambda e: order.index(e) if e in order else len(order))
        elif panel_id == 'scost':
            keys.sort(key=lambda e: (e != 'total', e))
        panels.append(dict(id=panel_id, sec=section, title=title, unit=unit, dim=dim, zero=zero, max=fixed_max,
                           note=note, keys=keys))
    return panels


def shared_node(hw):
    """True when other jobs could run on the node (the job had fewer cores than the node),
    False when it had the whole node, None when unknown."""
    cpu = hw.get('cpu') or {}
    if cpu.get('job_cores') and cpu.get('node_cores'):
        return cpu['job_cores'] < cpu['node_cores']
    return None


def _kv_size_text(kv):
    return '; '.join(f"{n}: {x['kv_cache_gib']:.3g} GiB = {x['kv_cache_tokens']:,} tokens, "
                     f"{x['kv_cache_gib'] * GIB / x['kv_cache_tokens'] / KIB:.0f} KB per token"
                     for n, x in kv.items())


def _capacity(p, hw):
    """(cap, note) of one panel: the whole its values are a share of; either may be None."""
    gpus, cpu, mem, srv = hw.get('gpus') or [], hw.get('cpu') or {}, hw.get('memory') or {}, hw.get('servers') or {}
    names = gpu_summary(hw)

    def gmax(field):
        return max((g.get(field) or 0) for g in gpus) or None if gpus else None
    pid = p['id']
    cap = note = None
    if pid == 'gmem' and gmax('mem_total'):
        cap, note = gmax('mem_total'), f'of {gib(gmax("mem_total"))} per GPU ({names})'
    elif pid == 'gprocmem' and gmax('mem_total'):
        note = f'each GPU has {gib(gmax("mem_total"))} ({names})'
    elif pid in ('gutil', 'gmutil', 'gtemp', 'gpcierx', 'gpcietx') and names:
        note = names
    elif pid == 'gpower' and gmax('power_limit_w'):
        cap, note = gmax('power_limit_w'), f'power cap {gmax("power_limit_w"):.0f} W'
    elif pid == 'gsm' and gmax('max_sm_mhz'):
        cap, note = gmax('max_sm_mhz'), f'max {gmax("max_sm_mhz")} MHz'
    elif pid == 'gmemclk' and gmax('max_mem_mhz'):
        cap, note = gmax('max_mem_mhz'), f'max {gmax("max_mem_mhz")} MHz'
    elif pid == 'cpu' and (cpu.get('job_cores') or cpu.get('node_cores')):
        cap = cpu.get('job_cores') or cpu.get('node_cores')
        if cpu.get('job_cores') and cpu.get('node_cores'):
            note = f"the job may use {cpu['job_cores']} of the node's {cpu['node_cores']} cores"
        else:
            note = f'{cap} cores'
        if cpu.get('model'):
            note += f" ({cpu['model']})"
    elif pid in ('rss', 'pss') and (mem.get('cgroup_limit') or mem.get('node_total')):
        parts = [f"job limit {gib(mem['cgroup_limit'])}" if mem.get('cgroup_limit') else '',
                 f"node RAM {gib(mem['node_total'])}" if mem.get('node_total') else '']
        note = ' · '.join(x for x in parts if x)
    elif pid == 'cgmem' and mem.get('cgroup_limit'):
        cap, note = mem['cgroup_limit'], f"limit {gib(mem['cgroup_limit'])}"
    elif pid == 'nodemem' and mem.get('node_total'):
        note = f"the node has {gib(mem['node_total'])}"
        if mem.get('swap_total'):
            note += f", swap {gib(mem['swap_total'])}"
    elif pid in ('vkvb', 'vkvp') and any(x.get('kv_cache_gib') and x.get('kv_cache_tokens') for x in srv.values()):
        kv = {n: x for n, x in srv.items() if x.get('kv_cache_gib') and x.get('kv_cache_tokens') and n in p['keys']}
        if kv:
            size = _kv_size_text(kv)
            if pid == 'vkvb':
                note = f"cache size {size}"
            else:
                cap = max(x['kv_cache_gib'] * GIB for x in kv.values())
                note = (f"estimate: Σ(prompt tokens − prefix-cache hits + generated tokens) × bytes per token, "
                        f"from the counters (vLLM exports no cached-block gauge) · flat at the cache size = eviction has begun · {size}")
    elif pid in ('vrun', 'vwait') and any(x.get('max_concurrency') for x in srv.values()):
        note = 'full-length requests that fit the KV cache: ' + '; '.join(
            f"{n}: {x['max_concurrency']:.3g} of {x['max_model_len']:,} tokens" if x.get('max_model_len')
            else f"{n}: {x['max_concurrency']:.3g}"
            for n, x in srv.items() if x.get('max_concurrency'))
    elif pid in NETWORK_PANELS:
        if hw.get('netns'):
            note = PRIVATE_LO_NOTE
        elif hw.get('netns') is False or hw.get('netns') is None:
            note = SHARED_LO_NOTE
        else:
            note = ''
    elif pid in ('vptok', 'vgtok') and any(x.get('max_model_len') for x in srv.values()):
        note = 'context: ' + '; '.join(f"{n}: {x['max_model_len']:,} tokens" for n, x in srv.items() if x.get('max_model_len'))
    return cap, note


def annotate(panels, hw):
    """Give each panel the capacity its values are a share of (analysis/hardware.py): `cap`
    is drawn as a dashed reference line and used in the hover readout; the note says what
    the whole is. Panels whose values are far below the whole (RSS vs. node RAM) get only the
    note, so the chart keeps its detail. Panels other jobs can reach into get a shared-node
    mark (SHARED)."""
    for p in panels:
        cap, note = _capacity(p, hw)
        if cap is not None:
            p['cap'] = cap
        if note:
            p['note'] = f"{p['note']} · {note}" if p['note'] else note
        if p['id'] in SHARED:
            kind = SHARED_KIND[p['id']]
            if kind == 'net' and hw.get('netns'):
                p['shared'] = 'perturbed'
                p['shared_why'] = 'lo is this job alone (private namespace); other interfaces are node-wide'
            else:
                p['shared'], p['shared_why'] = SHARED[p['id']], SHARED_WHY[kind]
