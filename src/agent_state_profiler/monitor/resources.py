"""Machine-readable resource samples for a run: $ASP_OUT/resources.jsonl.

progress.log is for people; this file is for analysis. Every ASP_RES_PERIOD_S seconds
(default 1) it appends one `res_sample` record with *raw cumulative counters*, never
rates, so any interval (one action, one episode) can be measured as a difference of two
samples. Each record carries mono_ns (CLOCK_MONOTONIC, the same clock as mono_ns in
trace-*.jsonl and as nsys) and time_ns (wall clock).

  procs   one entry per process of the job tree, with its group (llm, embed, runner,
          memory, env, webshop, java, job): rss/pss/swap bytes, minor/major page faults,
          utime/stime ticks, voluntary/involuntary context switches (summed over the
          process's threads; main thread only before 2026-12-22), threads, and
          /proc/<pid>/io (rchar/wchar: all read/write syscalls incl. sockets and pipes;
          read_bytes/write_bytes: bytes that reached storage). Counters of a process
          that exits disappear with it, so always diff per pid.
  vmstat  node-wide /proc/vmstat: faults, reclaim scans/steals (kswapd vs direct),
          refaults, swap in/out, allocation stalls, compaction, THP.
  cgroup  the job's memory cgroup (first ancestor with a limit): memory.current/max,
          memory.stat (anon/file/faults/reclaim/refaults), memory.events, and PSI
          (memory/io/cpu .pressure 'total' in us) where the node exposes them.
  net     /proc/net/dev bytes and packets; 'lo' is the job's loopback IPC (HTTP between
          runner, memory server, env server, vLLM).
  gpu     NVML per device: util, memory used, PCIe rx/tx KB/s (NVML's own ~20 ms
          sample, so a coarse indicator, not a transfer count), per-process GPU memory,
          temperature_c, sm_clock / mem_clock MHz, and throttle: the active clock-event
          reasons as names (sw_power, sw_thermal, hw_slowdown, hw_thermal,
          hw_power_brake, sync_boost, app_clocks, display_clocks; gpu_idle is left out).
          An LLM call is throttled when its interval holds samples with a non-empty list.
  vllm    selected Prometheus series of the LLM and embedding servers.
  hw      (ASP_HWCOUNTERS=1, the default) per process group, user-space hardware counter
          deltas since the previous sample: cycles, instructions, cache references and
          misses, LLC and dTLB read misses, ipc, and approx_llc_miss_bytes (an
          approximate DRAM-traffic proxy). See hwcounters.py. When perf_event_open is not
          available, res_meta.hw.reason says why and samples carry no hw field.
  gap_s   present when this sample comes more than 2 periods after the previous one:
          the sampler's blind spot in seconds (node overload, blocked filesystem).
  sample_cost_ns, sample_cost_parts_ms   time spent collecting, in total and per part.

The first record, res_meta, carries the sampler's settings and `capacity`: the machine's
static limits (GPU model, memory, power cap and max clocks; node and job CPU counts; RAM and
the cgroup limits), read once by analysis/hardware.py.

Cost (the sampler had taken 0.3-0.5 s per sample):
  - the job tree is followed through /proc/<pid>/task/<tid>/children from the root.
    The old way read /proc/*/stat for every process on the node (~4000 on a shared
    node, ~150 ms). A full scan runs only when the children files are missing.
  - pss* (smaps_rollup) is read by a background thread every ASP_RES_PSS_PERIOD_S
    (default 5) s. smaps_rollup walks every mapping of a process, which is slow for vLLM's
    huge address space, and it blocks while the process holds its mmap lock. Samples
    carry the latest values plus pss_age_ms. pss fields are absent until the first read.
  - vLLM /metrics scrapes time out after ASP_RES_SCRAPE_TIMEOUT_S (default 0.5) s.

Kernel event tracing (eBPF, tracefs) is not used: it needs privileges the cluster does
not grant. Page faults and reclaim are therefore counters per sample, and attributing
them to an action means intersecting that action's interval with samples.

    python -m agent_state_profiler.monitor.resources --root-pid <job shell pid>
"""
import json
import os
import socket
import threading
import time
import urllib.request
from pathlib import Path

from agent_state_profiler.monitor.progress import _label, _proc_tree

PERIOD = float(os.environ.get('ASP_RES_PERIOD_S', '1'))
PSS_PERIOD = float(os.environ.get('ASP_RES_PSS_PERIOD_S', '5'))
SCRAPE_TIMEOUT = float(os.environ.get('ASP_RES_SCRAPE_TIMEOUT_S', '0.5'))
THROTTLE = ((0x2, 'app_clocks'), (0x4, 'sw_power'), (0x8, 'hw_slowdown'), (0x10, 'sync_boost'),
            (0x20, 'sw_thermal'), (0x40, 'hw_thermal'), (0x80, 'hw_power_brake'), (0x100, 'display_clocks'))

VMSTAT = ('pgfault', 'pgmajfault', 'pgscan_kswapd', 'pgscan_direct', 'pgsteal_kswapd', 'pgsteal_direct',
          'pgscan_khugepaged', 'pgsteal_khugepaged', 'workingset_refault_anon', 'workingset_refault_file',
          'workingset_activate_anon', 'workingset_activate_file', 'pswpin', 'pswpout', 'pgpgin', 'pgpgout',
          'allocstall_normal', 'allocstall_movable', 'compact_stall', 'thp_fault_alloc', 'oom_kill',
          'nr_free_pages', 'nr_file_pages', 'nr_anon_pages', 'nr_dirty', 'nr_writeback')
MEMINFO = ('MemTotal', 'MemAvailable', 'Cached', 'SwapTotal', 'SwapFree', 'Dirty', 'Writeback')
CG_STAT = ('anon', 'file', 'kernel', 'sock', 'shmem', 'file_dirty', 'file_writeback', 'pgfault', 'pgmajfault',
           'pgscan', 'pgsteal', 'pgscan_direct', 'pgsteal_direct', 'pgscan_kswapd', 'pgsteal_kswapd',
           'workingset_refault_anon', 'workingset_refault_file', 'pgactivate', 'pgdeactivate', 'thp_fault_alloc')
VLLM = ('vllm:num_requests_running', 'vllm:num_requests_waiting', 'vllm:kv_cache_usage_perc',
        'vllm:prompt_tokens_total', 'vllm:generation_tokens_total', 'vllm:num_preemptions_total',
        'vllm:prefix_cache_hits_total', 'vllm:prefix_cache_queries_total',
        'vllm:request_queue_time_seconds_sum', 'vllm:request_prefill_time_seconds_sum',
        'vllm:request_decode_time_seconds_sum', 'vllm:request_success_total')


def _kv_file(path, keys=None):
    out = {}
    try:
        for line in open(path):     # "key value", "Key:  value kB"
            parts = line.replace(':', ' ', 1).split()
            if len(parts) >= 2 and (keys is None or parts[0] in keys):
                try:
                    out[parts[0]] = int(parts[1])
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def _job_cgroup():
    try:
        rel = next(l.split(':', 2)[2].strip() for l in open('/proc/self/cgroup') if l.startswith('0::'))
    except (OSError, StopIteration):
        return None
    base = Path('/sys/fs/cgroup') / rel.lstrip('/')
    for d in [base, *base.parents]:
        try:
            if (d / 'memory.max').read_text().strip() != 'max':
                return d
        except OSError:
            pass
        if d == Path('/sys/fs/cgroup'):
            break
    return base if (base / 'memory.stat').exists() else None


def _psi(path):
    try:
        out = {}
        for line in open(path):
            kind, *fields = line.split()
            out[kind] = int(dict(f.split('=') for f in fields)['total'])
        return out
    except (OSError, KeyError, ValueError):
        return None


def _cgroup(d):
    if d is None:
        return None
    rec = {'path': str(d)}
    for name in ('memory.current', 'memory.max', 'memory.swap.current', 'memory.peak'):
        try:
            v = (d / name).read_text().strip()
            rec[name.split('.', 1)[1]] = None if v == 'max' else int(v)
        except (OSError, ValueError):
            pass
    rec['stat'] = _kv_file(d / 'memory.stat', CG_STAT)
    rec['events'] = _kv_file(d / 'memory.events')
    for res in ('memory', 'io', 'cpu'):
        p = _psi(d / f'{res}.pressure')
        if p:
            rec[f'psi_{res}_us'] = p
    return rec


def _ctxt_switches(pid):
    """vcsw / nvcsw summed over every thread of the process. /proc/<pid>/status counts the main
    thread only, which for vLLM's engine (60+ threads) missed most switches before 2026-12-22;
    /proc/<pid>/task/<tid>/status has each thread's. ~20 us per thread."""
    v = n = 0
    try:
        tids = os.listdir(f'/proc/{pid}/task')
    except OSError:
        return {'vcsw': None, 'nvcsw': None}
    for tid in tids:
        try:
            with open(f'/proc/{pid}/task/{tid}/status') as f:
                for line in f:
                    if line.startswith('voluntary_ctxt_switches:'):
                        v += int(line.split()[1])
                    elif line.startswith('nonvoluntary_ctxt_switches:'):
                        n += int(line.split()[1])
                        break
        except (OSError, ValueError):
            continue                  # a thread that exited between listdir and open
    return {'vcsw': v, 'nvcsw': n}


def _proc(pid):
    rec = {}
    try:
        stat = open(f'/proc/{pid}/stat').read()
        r = stat[stat.rindex(')') + 2:].split()
        rec.update(state=r[0], minflt=int(r[7]), majflt=int(r[9]), utime=int(r[11]), stime=int(r[12]),
                   threads=int(r[17]), start_ticks=int(r[19]))
    except (OSError, ValueError, IndexError):
        return None
    st = _kv_file(f'/proc/{pid}/status', ('VmRSS', 'VmSwap', 'VmHWM'))
    rec.update(rss=st.get('VmRSS', 0) * 1024, swap=st.get('VmSwap', 0) * 1024, hwm=st.get('VmHWM', 0) * 1024)
    rec.update(_ctxt_switches(pid))
    io = {}
    try:
        for line in open(f'/proc/{pid}/io'):
            k, v = line.split(': ')
            io[k] = int(v)
    except (OSError, ValueError):
        pass
    rec['io'] = io or None
    return rec


def _pss(pid):
    sm = _kv_file(f'/proc/{pid}/smaps_rollup', ('Pss', 'Pss_Anon', 'Pss_File', 'Pss_Shmem'))
    if not sm:
        return None
    return dict(pss=sm.get('Pss', 0) * 1024, pss_anon=sm.get('Pss_Anon', 0) * 1024,
                pss_file=sm.get('Pss_File', 0) * 1024, pss_shmem=sm.get('Pss_Shmem', 0) * 1024)


class _PssReader(threading.Thread):
    """smaps_rollup off the sampling loop: a slow or blocked read delays only this thread."""
    def __init__(self):
        super().__init__(daemon=True)
        self.pids, self.latest = (), {}          # pid -> (mono_ns, values)

    def run(self):
        while True:
            t0 = time.monotonic()
            for pid in list(self.pids):
                v = _pss(pid)
                if v:
                    self.latest[pid] = (time.monotonic_ns(), v)
            for pid in [p for p in self.latest if p not in self.pids]:
                self.latest.pop(pid, None)
            time.sleep(max(0.2, PSS_PERIOD - (time.monotonic() - t0)))


def _tree(root):
    """pid -> [ppid, cmdline] for root and its descendants, via the children files. None if
    the kernel has no /proc/<pid>/task/<tid>/children (then use progress._proc_tree)."""
    if not os.path.exists(f'/proc/{root}/task/{root}/children'):
        return None
    tree, todo = {}, [(root, None)]
    while todo:
        pid, ppid = todo.pop()
        if pid in tree:
            continue
        try:
            cmd = open(f'/proc/{pid}/cmdline', 'rb').read().replace(b'\0', b' ').decode(errors='replace')
            tids = os.listdir(f'/proc/{pid}/task')
        except OSError:
            continue
        tree[pid] = [ppid, cmd]
        for tid in tids:
            try:
                kids = open(f'/proc/{pid}/task/{tid}/children').read().split()
            except OSError:
                continue
            todo.extend((int(k), pid) for k in kids)
    return tree


def _metrics(url):
    vals = {}
    with urllib.request.urlopen(url, timeout=SCRAPE_TIMEOUT) as r:
        for line in r.read().decode().splitlines():
            if not line.startswith('vllm:'):
                continue
            name, val = line.rsplit(' ', 1)
            base = name.split('{', 1)[0]
            try:
                vals[base] = vals.get(base, 0.0) + float(val)
            except ValueError:
                pass
    return vals


def _net():
    out = {}
    try:
        for line in list(open('/proc/net/dev'))[2:]:
            name, data = line.split(':', 1)
            x = data.split()
            out[name.strip()] = {'rx_bytes': int(x[0]), 'rx_packets': int(x[1]),
                                 'tx_bytes': int(x[8]), 'tx_packets': int(x[9])}
    except OSError:
        pass
    return out


class _Background(threading.Thread):
    """A slow read kept off the sampling loop: the thread refreshes `latest` on its own, the loop
    takes the newest value with its age. Used for reads that wait rather than compute (NVML's
    PCIe counters sleep ~20 ms per call; an HTTP scrape waits on a busy server)."""
    def __init__(self, period):
        super().__init__(daemon=True)
        self.period, self.latest = period, {}        # key -> (mono_ns, value)

    def read(self):                                  # -> {key: value}
        return {}

    def run(self):
        while True:
            t0 = time.monotonic()
            try:
                for k, v in self.read().items():
                    self.latest[k] = (time.monotonic_ns(), v)
            except Exception:
                pass
            time.sleep(max(0.05, self.period - (time.monotonic() - t0)))

    def get(self, key, now_ns):
        got = self.latest.get(key)
        return (got[1], (now_ns - got[0]) // 1_000_000) if got else (None, None)


class _PcieReader(_Background):
    """PCIe rx/tx of the GPUs this job uses. nvmlDeviceGetPcieThroughput measures over a ~20 ms
    window and blocks for it, so 2 calls x 8 GPUs took ~330 ms of every 1 s sample on a whole
    node (ASP_EXCLUSIVE=1). Only GPUs that run one of the job's processes are read
    (ASP_SAMPLE_GPUS=0,1 overrides)."""
    def __init__(self, nv, period):
        super().__init__(period)
        self.nv, self.wanted = nv, ()
        fixed = os.environ.get('ASP_SAMPLE_GPUS')
        self.fixed = tuple(int(x) for x in fixed.split(',') if x.strip()) if fixed else None

    def read(self):
        nv, out = self.nv, {}
        for i in (self.fixed if self.fixed is not None else self.wanted):
            h = nv.nvmlDeviceGetHandleByIndex(i)
            out[i] = (nv.nvmlDeviceGetPcieThroughput(h, nv.NVML_PCIE_UTIL_RX_BYTES),
                      nv.nvmlDeviceGetPcieThroughput(h, nv.NVML_PCIE_UTIL_TX_BYTES))
        return out


class _MetricsReader(_Background):
    """vLLM /metrics scrapes (HTTP; slow when the server is busy) off the sampling loop."""
    def __init__(self, urls, period):
        super().__init__(period)
        self.urls = urls                             # name -> url

    def read(self):
        out = {}
        for name, url in self.urls.items():
            try:
                m = _metrics(url)
                out[name] = {k.removeprefix('vllm:'): m[k] for k in VLLM if k in m}
            except Exception:
                pass
        return out


class _GPU:
    def __init__(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
        except Exception:
            self.nv = None
        self.pcie = None
        if self.nv is not None:
            self.pcie = _PcieReader(self.nv, PERIOD)
            self.pcie.start()

    def sample(self, job_pids=()):
        """Every visible GPU's fast NVML fields (well under 1 ms per GPU), plus the newest PCIe
        reading of the GPUs the job uses (pcie_age_ms: how old it is). Also tells the PCIe
        reader which GPUs those are: the ones running a process of the job."""
        nv = self.nv
        if nv is None:
            return None
        out, used, now_ns = [], [], time.monotonic_ns()
        for i in range(nv.nvmlDeviceGetCount()):
            h = nv.nvmlDeviceGetHandleByIndex(i)
            d = {'index': i}
            for key, fn in (('util', lambda: nv.nvmlDeviceGetUtilizationRates(h).gpu),
                            ('mem_util', lambda: nv.nvmlDeviceGetUtilizationRates(h).memory),
                            ('mem_used', lambda: nv.nvmlDeviceGetMemoryInfo(h).used),
                            ('power_mw', lambda: nv.nvmlDeviceGetPowerUsage(h)),
                            ('sm_clock', lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)),
                            ('mem_clock', lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM)),
                            ('temperature_c', lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)),
                            ('throttle', lambda: self._reasons(h)),
                            ('procs', lambda: {p.pid: p.usedGpuMemory for p in nv.nvmlDeviceGetComputeRunningProcesses(h)})):
                try:
                    d[key] = fn()
                except Exception:
                    pass
            if job_pids and any(pid in job_pids for pid in (d.get('procs') or {})):
                used.append(i)
            v, age = self.pcie.get(i, now_ns)
            if v is not None:
                d['pcie_rx_kbps'], d['pcie_tx_kbps'], d['pcie_age_ms'] = v[0], v[1], age
            out.append(d)
        self.pcie.wanted = tuple(used)
        return out

    def _reasons(self, h):
        nv = self.nv
        fn = getattr(nv, 'nvmlDeviceGetCurrentClocksEventReasons', None) or nv.nvmlDeviceGetCurrentClocksThrottleReasons
        bits = fn(h)
        return [name for bit, name in THROTTLE if bits & bit]


def _capacity(gpu, cg_dir):
    """Static limits of the machine, written once into res_meta.capacity so percentages can
    be read against the whole (analysis/hardware.py): every visible GPU's name, memory,
    power cap, max clocks and NUMA node; the node's and the job's CPU count; RAM, swap and the
    job cgroup's memory and CPU limits."""
    cap = {'host': socket.gethostname(), 'gpus': [], 'cpu': {}, 'memory': {}}
    nv = gpu.nv
    if nv is not None:
        try:
            for i in range(nv.nvmlDeviceGetCount()):
                h = nv.nvmlDeviceGetHandleByIndex(i)
                g = {'index': i}
                for key, fn in (('name', lambda: nv.nvmlDeviceGetName(h)),
                                ('mem_total', lambda: nv.nvmlDeviceGetMemoryInfo(h).total),
                                ('power_limit_w', lambda: nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000),
                                ('max_sm_mhz', lambda: nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_SM)),
                                ('max_mem_mhz', lambda: nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_MEM)),
                                ('bus_id', lambda: nv.nvmlDeviceGetPciInfo(h).busId)):
                    try:
                        v = fn()
                        g[key] = v.decode() if isinstance(v, bytes) else v
                    except Exception:
                        pass
                bus = g.get('bus_id')
                if bus:                      # NVML "00000000:BB:00.0" -> sysfs "0000:bb:00.0"
                    try:
                        g['numa'] = int(Path(f'/sys/bus/pci/devices/{bus[-12:].lower()}/numa_node').read_text())
                    except (OSError, ValueError):
                        pass
                cap['gpus'].append(g)
        except Exception:
            pass
    try:
        cap['cpu']['node_cores'] = os.cpu_count()
        cap['cpu']['job_cores'] = len(os.sched_getaffinity(0))
        cap['cpu']['numa_nodes'] = len([d for d in os.listdir('/sys/devices/system/node') if d.startswith('node') and d[4:].isdigit()])
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):
                cap['cpu']['model'] = line.split(':', 1)[1].strip()
                break
    except Exception:
        pass
    try:
        mi = {}
        for line in open('/proc/meminfo'):
            k, v = line.split(':', 1)
            if k in ('MemTotal', 'SwapTotal'):
                mi[k] = int(v.split()[0]) * 1024
        cap['memory']['node_total'], cap['memory']['swap_total'] = mi.get('MemTotal'), mi.get('SwapTotal')
    except Exception:
        pass
    if cg_dir:
        try:
            v = (cg_dir / 'memory.max').read_text().strip()
            cap['memory']['cgroup_limit'] = int(v) if v != 'max' else None
        except (OSError, ValueError):
            pass
        try:
            q, per = (cg_dir / 'cpu.max').read_text().split()
            cap['cpu']['cpu_quota_cores'] = round(int(q) / int(per), 2) if q != 'max' else None
        except (OSError, ValueError):
            pass
    return cap


def sample(root_pid, llm_port, embed_port):
    out = Path(os.environ['ASP_OUT'])
    path = out / 'resources.jsonl'
    cg_dir = _job_cgroup()
    gpu = _GPU()
    hw, hw_info = None, {'reason': 'ASP_HWCOUNTERS=0'}
    if os.environ.get('ASP_HWCOUNTERS', '1') == '1':
        try:
            from agent_state_profiler.monitor.hwcounters import HwCounters
            hw = HwCounters()
            hw_info = hw.info()
        except Exception as e:
            hw_info = {'reason': f'{type(e).__name__}: {e}'}
    if hw and not hw.events:
        hw = None
    pss = _PssReader()
    pss.start()
    vllm = _MetricsReader({name: f'http://127.0.0.1:{port}/metrics'
                           for name, port in (('llm', llm_port), ('embed', embed_port)) if port}, PERIOD)
    vllm.start()
    labels = {}
    me = os.getpid()
    prev_mono = None
    with path.open('a') as f:
        f.write(json.dumps({'kind': 'res_meta', 'time_ns': time.time_ns(), 'mono_ns': time.monotonic_ns(),
                            'period_s': PERIOD, 'clk_tck': os.sysconf('SC_CLK_TCK'),
                            'page_size': os.sysconf('SC_PAGE_SIZE'), 'cgroup': str(cg_dir) if cg_dir else None,
                            'root_pid': root_pid, 'pss_period_s': PSS_PERIOD, 'hw': hw_info,
                            'gpu_nvml': gpu.nv is not None, 'capacity': _capacity(gpu, cg_dir)}) + '\n')
        while True:
            t0 = time.monotonic()
            parts = {}

            def lap(name, _t=[t0]):
                now = time.monotonic()
                parts[name] = round((now - _t[0]) * 1e3, 2)
                _t[0] = now

            rec = {'kind': 'res_sample', 'time_ns': time.time_ns(), 'mono_ns': time.monotonic_ns()}
            if prev_mono is not None and rec['mono_ns'] - prev_mono > 2 * PERIOD * 1e9:
                rec['gap_s'] = round((rec['mono_ns'] - prev_mono) / 1e9, 3)
            prev_mono = rec['mono_ns']
            tree = (_tree(root_pid) if root_pid else {})
            if tree is None:
                tree = _proc_tree(root_pid)
            lap('tree')

            def group(pid):
                if pid in labels:
                    return labels[pid]
                ppid, cmd = tree[pid][0], tree[pid][1]
                g = _label(pid, cmd, llm_port, embed_port)
                if g is None:
                    g = group(ppid) if ppid in tree and ppid != root_pid else 'job'
                labels[pid] = g
                return g

            procs = {}
            now_ns = time.monotonic_ns()
            for pid in tree:
                if pid == me:
                    continue
                p = _proc(pid)
                if p:
                    p['group'] = group(pid)
                    got = pss.latest.get(pid)
                    if got:
                        p.update(got[1])
                        p['pss_age_ms'] = (now_ns - got[0]) // 1_000_000
                    procs[pid] = p
            pss.pids = tuple(procs)
            rec['procs'] = procs
            lap('procs')
            if hw:
                try:
                    rec['hw'] = hw.sample({pid: p['group'] for pid, p in procs.items()})
                except Exception as e:
                    rec['hw_error'] = repr(e)
                lap('hw')
            rec['vmstat'] = _kv_file('/proc/vmstat', VMSTAT)
            rec['meminfo'] = {k: v * 1024 for k, v in _kv_file('/proc/meminfo', MEMINFO).items()}
            rec['cgroup'] = _cgroup(cg_dir)
            rec['net'] = _net()
            lap('node')
            rec['gpu'] = gpu.sample(set(procs))
            lap('gpu')
            vl, now_ns = {}, time.monotonic_ns()
            for name in vllm.urls:
                v, age = vllm.get(name, now_ns)
                if v is not None:
                    vl[name] = dict(v, age_ms=age)
            rec['vllm'] = vl
            lap('vllm')
            rec['sample_cost_ns'] = int((time.monotonic() - t0) * 1e9)
            rec['sample_cost_parts_ms'] = parts
            f.write(json.dumps(rec) + '\n')
            f.flush()
            time.sleep(max(0.05, PERIOD - (time.monotonic() - t0)))


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root-pid', type=int, default=os.getppid())
    ap.add_argument('--port', type=int, default=int(os.environ.get('ASP_LLM_PORT', '18080')))
    ap.add_argument('--embed-port', type=int, default=int(os.environ.get('ASP_EMBED_PORT', '18081')))
    a = ap.parse_args()
    sample(a.root_pid, a.port, a.embed_port)


if __name__ == '__main__':
    main()
