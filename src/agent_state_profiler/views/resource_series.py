"""Time series of the resource view (resource_view.py), from resources.jsonl samples.

    series_from_samples(samples, clk, hw) -> (series, pid_group)
      series      {'<panel id>|<entity>': [value per sample]}; entity is a process group, GPU,
                  network interface, vLLM server or a fixed name (e.g. 'MemAvailable')
      pid_group   {pid: process group}, for the trace's actions

Counters are cumulative in the samples (monitor/resources.py); a rate is the difference of
two consecutive samples divided by their interval. Per-process counters are diffed per pid:
a process seen for the first time contributes from its second sample (0 until then).
Node-wide values (vmstat, /proc/net/dev, meminfo) include other jobs on the node.
"""
from collections import defaultdict

GIB = 2 ** 30
KIB = 1024
NS_PER_S = 1e9
NS_PER_MS = 1e6
PSI_US_TO_PCT = 1e4            # stalled µs per s -> % of time
# GPU throttle reasons that slow the chip down for heat or a hardware fault ('sw_power',
# the power cap, is shown on its own)
BAD_THROTTLE = {'sw_thermal', 'hw_thermal', 'hw_slowdown', 'hw_power_brake'}
NODE_SCAN = ('pgscan_kswapd', 'pgscan_direct', 'pgsteal_kswapd', 'pgsteal_direct')
CG_REC = ('pgscan', 'pgsteal', 'pgscan_direct', 'pgsteal_direct', 'pgmajfault', 'workingset_refault_file',
          'workingset_refault_anon')
# per-process rate panels that start at 0 for a process in its first sample
PROCESS_RATE_PANELS = ('cpu', 'minflt', 'majflt', 'ctxsw', 'nvcsw', 'diskr', 'diskw', 'sysr', 'sysw')
PROCESS_IO_PANELS = (('diskr', 'read_bytes'), ('diskw', 'write_bytes'), ('sysr', 'rchar'), ('sysw', 'wchar'))
NET_PANELS = (('netrx', 'rx_bytes'), ('nettx', 'tx_bytes'), ('netrxp', 'rx_packets'), ('nettxp', 'tx_packets'))
# panel, NVML field, multiplier to the panel's unit
GPU_PANELS = (('gutil', 'util', 1), ('gmutil', 'mem_util', 1), ('gmem', 'mem_used', 1),
              ('gpcierx', 'pcie_rx_kbps', KIB), ('gpcietx', 'pcie_tx_kbps', KIB),
              ('gpower', 'power_mw', 1e-3), ('gsm', 'sm_clock', 1), ('gmemclk', 'mem_clock', 1),
              ('gtemp', 'temperature_c', 1))


def _grown(now, before, key):
    """Increase of a cumulative counter, never negative (a reset counts as 0)."""
    return max(0, (now.get(key) or 0) - (before.get(key) or 0))


class _Series:
    """Builds the series sample by sample; the order of the calls fixes the order of the
    keys (and so of the panels' entities and the page's data)."""

    def __init__(self, n_samples, clk, hw):
        self.values = defaultdict(lambda: [None] * n_samples)
        self.clk = clk
        self.pid_group = {}
        servers = hw.get('servers') or {}
        # KV cache size per vLLM server, in bytes and per token (analysis/hardware.py reads the vllm log)
        self.kv_bytes = {k: v['kv_cache_gib'] * GIB for k, v in servers.items() if v.get('kv_cache_gib')}
        self.kv_bytes_per_token = {k: self.kv_bytes[k] / v['kv_cache_tokens'] for k, v in servers.items()
                                   if k in self.kv_bytes and v.get('kv_cache_tokens')}
        self.kv_tokens_written = defaultdict(float)     # distinct KV tokens written so far, per server

    def put(self, panel, entity, i, value):
        self.values[f'{panel}|{entity}'][i] = value

    def add(self, panel, entity, i, value):
        a = self.values[f'{panel}|{entity}']
        a[i] = (a[i] or 0) + value

    def processes(self, i, s, prev, dt):
        """RSS, threads, PSS and per-process counter rates, summed per process group."""
        procs = s.get('procs') or {}
        prev_procs = (prev.get('procs') or {}) if prev else {}
        for pid, p in procs.items():
            g = p.get('group') or 'other'
            self.pid_group[int(pid)] = g
            self.add('rss', g, i, p.get('rss') or 0)
            self.add('threads', g, i, p.get('threads') or 0)
            if 'pss' in p:
                self.add('pss', g, i, p['pss'])
            q = prev_procs.get(pid)
            if not dt or not q or q.get('start_ticks') != p.get('start_ticks'):
                if dt:          # new process: no previous counters, contributes from its next sample
                    for k in PROCESS_RATE_PANELS:
                        self.add(k, g, i, 0)
                continue
            self.add('cpu', g, i, (_grown(p, q, 'utime') + _grown(p, q, 'stime')) / self.clk / dt)
            self.add('minflt', g, i, _grown(p, q, 'minflt') / dt)
            self.add('majflt', g, i, _grown(p, q, 'majflt') / dt)
            self.add('ctxsw', g, i, (_grown(p, q, 'vcsw') + _grown(p, q, 'nvcsw')) / dt)
            self.add('nvcsw', g, i, _grown(p, q, 'nvcsw') / dt)
            io, qio = p.get('io') or {}, q.get('io') or {}
            for key, field in PROCESS_IO_PANELS:
                self.add(key, g, i, max(0, io.get(field, 0) - qio.get(field, 0)) / dt)

    def hw_counters(self, i, s, dt):
        """perf counters per process group (IPC, cycles, LLC and dTLB misses)."""
        for g, h in (s.get('hw') or {}).items():
            if h.get('ipc') is not None:
                self.put('ipc', g, i, h['ipc'])
            self.put('gcyc', g, i, h.get('cycles', 0) / dt)
            self.put('llcbw', g, i, h.get('approx_llc_miss_bytes', 0) / dt)
            self.put('llcrd', g, i, h.get('llc_read_misses', 0) / dt)
            self.put('dtlb', g, i, h.get('dtlb_read_misses', 0) / dt)

    def memory_levels(self, i, s):
        """Node memory (meminfo) and the job cgroup's memory, as levels."""
        mi = s.get('meminfo') or {}
        for k in ('MemAvailable', 'Cached', 'Dirty'):
            if k in mi:
                self.put('nodemem', k, i, mi[k])
        cg = s.get('cgroup') or {}
        for k in ('current', 'max', 'peak'):
            if cg.get(k) is not None:
                self.put('cgmem', k, i, cg[k])
        for k in ('anon', 'file', 'kernel'):
            if (cg.get('stat') or {}).get(k) is not None:
                self.put('cgmem', k, i, cg['stat'][k])

    def node_rates(self, i, s, prev, dt):
        """Node reclaim and stalls (/proc/vmstat), node-wide."""
        vm, pvm = s.get('vmstat') or {}, (prev.get('vmstat') or {}) if prev else {}

        def per_s(k):
            return max(0, vm.get(k, 0) - pvm.get(k, 0)) / dt
        for k in NODE_SCAN:
            self.put('nodescan', k, i, per_s(k))
        self.put('nodestall', 'allocstall', i, per_s('allocstall_normal') + per_s('allocstall_movable'))
        self.put('nodestall', 'compact_stall', i, per_s('compact_stall'))
        self.put('nodestall', 'pgmajfault', i, per_s('pgmajfault'))
        self.put('nodestall', 'refault', i, per_s('workingset_refault_anon') + per_s('workingset_refault_file'))
        self.put('nodestall', 'swap in', i, per_s('pswpin'))
        self.put('nodestall', 'swap out', i, per_s('pswpout'))
        self.put('nodestall', 'oom_kill', i, per_s('oom_kill'))

    def cgroup_rates(self, i, s, prev, dt):
        """The job cgroup's reclaim / fault events and pressure stall (PSI)."""
        cg = s.get('cgroup') or {}
        pcg = (prev.get('cgroup') or {}) if prev else {}
        st, pst = cg.get('stat') or {}, pcg.get('stat') or {}
        for k in CG_REC:
            if k in st:
                self.put('cgrec', k, i, max(0, st[k] - pst.get(k, 0)) / dt)
        for res in ('memory', 'io', 'cpu'):
            a, b = cg.get(f'psi_{res}_us') or {}, pcg.get(f'psi_{res}_us') or {}
            for kind in ('some', 'full'):
                if kind in a and kind in b:
                    self.put('psi', f'{res} {kind}', i, max(0, a[kind] - b[kind]) / dt / PSI_US_TO_PCT)

    def network(self, i, s, prev, dt):
        """Bytes and packets per interface (/proc/net/dev)."""
        net, pnet = s.get('net') or {}, prev.get('net') or {}
        for ifc, x in net.items():
            y = pnet.get(ifc)
            if not y:
                continue
            for key, field in NET_PANELS:
                self.put(key, ifc, i, max(0, x[field] - y[field]) / dt)

    def vllm_rates(self, i, s, prev, dt):
        """Tokens, requests, preemptions and prefix-cache hits per vLLM server, and the
        estimated prefix-cache content."""
        vl, pvl = s.get('vllm') or {}, prev.get('vllm') or {}
        for srv, x in vl.items():
            y = pvl.get(srv)
            if not y:
                continue

            def grown(k):
                return max(0, x.get(k, 0) - y.get(k, 0))
            self.put('vptok', srv, i, grown('prompt_tokens_total') / dt)
            self.put('vgtok', srv, i, grown('generation_tokens_total') / dt)
            self.put('vreq', srv, i, grown('request_success_total') / dt)
            self.put('vpre', srv, i, grown('num_preemptions_total') / dt)
            queries = grown('prefix_cache_queries_total')
            if queries:
                self.put('vhit', srv, i, 100 * grown('prefix_cache_hits_total') / queries)
            if srv in self.kv_bytes_per_token:
                # new KV written in this interval: prompt tokens not served from the prefix cache, plus
                # every generated token. Full blocks stay cached after the request ends, so the running
                # sum is the prefix cache's content until the cache is full and eviction starts.
                self.kv_tokens_written[srv] += (max(0, grown('prompt_tokens_total') - grown('prefix_cache_hits_total'))
                                                + grown('generation_tokens_total'))
                self.put('vkvp', srv, i, min(self.kv_tokens_written[srv] * self.kv_bytes_per_token[srv],
                                             self.kv_bytes[srv]))

    def vllm_levels(self, i, s, prev):
        """Requests running / waiting and KV cache held, per vLLM server."""
        for srv, x in (s.get('vllm') or {}).items():
            self.put('vrun', srv, i, x.get('num_requests_running'))
            self.put('vwait', srv, i, x.get('num_requests_waiting'))
            if x.get('kv_cache_usage_perc') is not None and srv in self.kv_bytes:
                self.put('vkvb', srv, i, x['kv_cache_usage_perc'] * self.kv_bytes[srv])
                if prev is None:
                    self.put('vkvp', srv, i, 0)

    def gpus(self, i, s):
        """NVML values per GPU, throttle flags ('_thr', '_pwr': for the bands, not charts) and
        GPU memory per process group."""
        for gd in s.get('gpu') or []:
            name = f'GPU {gd["index"]}'
            for key, field, mul in GPU_PANELS:
                if gd.get(field) is not None:
                    self.put(key, name, i, gd[field] * mul)
            reasons = gd.get('throttle') or []
            self.values[f'_thr|{name}'][i] = 1 if BAD_THROTTLE & set(reasons) else 0
            self.values[f'_pwr|{name}'][i] = 1 if 'sw_power' in reasons else 0
            for pid, mem in (gd.get('procs') or {}).items():
                if mem:
                    self.add('gprocmem', self.pid_group.get(int(pid), 'other'), i, mem)

    def sampler_cost(self, i, s):
        self.put('scost', 'total', i, s.get('sample_cost_ns', 0) / NS_PER_MS)
        for k, v in (s.get('sample_cost_parts_ms') or {}).items():
            self.put('scost', k, i, v)

    def drop_silent_interfaces(self):
        """Network interfaces that never moved a byte carry no information."""
        values = self.values
        for ifc in {k.split('|', 1)[1] for k in values if k.startswith('netrx|')}:
            if not any(any(values[f'{p}|{ifc}']) for p in ('netrx', 'nettx')):
                for p in ('netrx', 'nettx', 'netrxp', 'nettxp'):
                    values.pop(f'{p}|{ifc}', None)


def series_from_samples(samples, clk, hw):
    """{'<panel>|<entity>': [value per sample]} and {pid: process group}; see the module doc."""
    b = _Series(len(samples), clk, hw)
    prev = None
    for i, s in enumerate(samples):
        dt = (s['mono_ns'] - prev['mono_ns']) / NS_PER_S if prev else None
        b.processes(i, s, prev, dt)
        if dt:
            b.hw_counters(i, s, dt)
        b.memory_levels(i, s)
        if dt:
            b.node_rates(i, s, prev, dt)
            b.cgroup_rates(i, s, prev, dt)
            b.network(i, s, prev, dt)
            b.vllm_rates(i, s, prev, dt)
        b.vllm_levels(i, s, prev)
        b.gpus(i, s)
        b.sampler_cost(i, s)
        prev = s
    b.drop_silent_interfaces()
    return b.values, b.pid_group
