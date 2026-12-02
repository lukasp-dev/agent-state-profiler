"""Machine-readable resource samples for a run: $ASP_OUT/resources.jsonl.

progress.log is for people; this file is for analysis. Every ASP_RES_PERIOD_S seconds
(default 1) it appends one `res_sample` record with *raw cumulative counters*, never
rates, so any interval (one action, one episode) can be measured as a difference of two
samples. Each record carries mono_ns (CLOCK_MONOTONIC, the same clock as mono_ns in
trace-*.jsonl and as nsys) and time_ns (wall clock).

  procs   one entry per process of the job tree, with its group (llm, embed, runner,
          memory, env, webshop, java, job): rss/pss/swap bytes, minor/major page faults,
          utime/stime ticks, voluntary/involuntary context switches, threads, and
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
          sample, so a coarse indicator, not a transfer count), and per-process GPU memory.
  vllm    selected Prometheus series of the LLM and embedding servers.

Kernel event tracing (perf, eBPF, tracefs) is not used: it needs privileges the
cluster does not grant. Page faults and reclaim are therefore counters per sample, and
attributing them to an action means intersecting that action's interval with samples.

    python -m agent_state_profiler.resources --root-pid <job shell pid>
"""
import json
import os
import time
from pathlib import Path

from agent_state_profiler.progress import _label, _metrics, _proc_tree

PERIOD = float(os.environ.get('ASP_RES_PERIOD_S', '1'))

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


def _proc(pid):
    rec = {}
    try:
        stat = open(f'/proc/{pid}/stat').read()
        r = stat[stat.rindex(')') + 2:].split()
        rec.update(state=r[0], minflt=int(r[7]), majflt=int(r[9]), utime=int(r[11]), stime=int(r[12]),
                   threads=int(r[17]), start_ticks=int(r[19]))
    except (OSError, ValueError, IndexError):
        return None
    st = _kv_file(f'/proc/{pid}/status', ('VmRSS', 'VmSwap', 'VmHWM', 'voluntary_ctxt_switches',
                                          'nonvoluntary_ctxt_switches'))
    rec.update(rss=st.get('VmRSS', 0) * 1024, swap=st.get('VmSwap', 0) * 1024, hwm=st.get('VmHWM', 0) * 1024,
               vcsw=st.get('voluntary_ctxt_switches'), nvcsw=st.get('nonvoluntary_ctxt_switches'))
    sm = _kv_file(f'/proc/{pid}/smaps_rollup', ('Pss', 'Pss_Anon', 'Pss_File', 'Pss_Shmem'))
    if sm:
        rec.update(pss=sm.get('Pss', 0) * 1024, pss_anon=sm.get('Pss_Anon', 0) * 1024,
                   pss_file=sm.get('Pss_File', 0) * 1024, pss_shmem=sm.get('Pss_Shmem', 0) * 1024)
    io = {}
    try:
        for line in open(f'/proc/{pid}/io'):
            k, v = line.split(': ')
            io[k] = int(v)
    except (OSError, ValueError):
        pass
    rec['io'] = io or None
    return rec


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


class _GPU:
    def __init__(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
        except Exception:
            self.nv = None

    def sample(self):
        nv = self.nv
        if nv is None:
            return None
        out = []
        for i in range(nv.nvmlDeviceGetCount()):
            h = nv.nvmlDeviceGetHandleByIndex(i)
            d = {'index': i}
            for key, fn in (('util', lambda: nv.nvmlDeviceGetUtilizationRates(h).gpu),
                            ('mem_util', lambda: nv.nvmlDeviceGetUtilizationRates(h).memory),
                            ('mem_used', lambda: nv.nvmlDeviceGetMemoryInfo(h).used),
                            ('pcie_rx_kbps', lambda: nv.nvmlDeviceGetPcieThroughput(h, nv.NVML_PCIE_UTIL_RX_BYTES)),
                            ('pcie_tx_kbps', lambda: nv.nvmlDeviceGetPcieThroughput(h, nv.NVML_PCIE_UTIL_TX_BYTES)),
                            ('power_mw', lambda: nv.nvmlDeviceGetPowerUsage(h)),
                            ('sm_clock', lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)),
                            ('procs', lambda: {p.pid: p.usedGpuMemory for p in nv.nvmlDeviceGetComputeRunningProcesses(h)})):
                try:
                    d[key] = fn()
                except Exception:
                    pass
            out.append(d)
        return out


def sample(root_pid, llm_port, embed_port):
    out = Path(os.environ['ASP_OUT'])
    path = out / 'resources.jsonl'
    cg_dir = _job_cgroup()
    gpu = _GPU()
    labels = {}
    me = os.getpid()
    with path.open('a') as f:
        f.write(json.dumps({'kind': 'res_meta', 'time_ns': time.time_ns(), 'mono_ns': time.monotonic_ns(),
                            'period_s': PERIOD, 'clk_tck': os.sysconf('SC_CLK_TCK'),
                            'page_size': os.sysconf('SC_PAGE_SIZE'), 'cgroup': str(cg_dir) if cg_dir else None,
                            'root_pid': root_pid}) + '\n')
        while True:
            t0 = time.monotonic()
            rec = {'kind': 'res_sample', 'time_ns': time.time_ns(), 'mono_ns': time.monotonic_ns()}
            tree = _proc_tree(root_pid) if root_pid else {}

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
            for pid in tree:
                if pid == me:
                    continue
                p = _proc(pid)
                if p:
                    p['group'] = group(pid)
                    procs[pid] = p
            rec['procs'] = procs
            rec['vmstat'] = _kv_file('/proc/vmstat', VMSTAT)
            rec['meminfo'] = {k: v * 1024 for k, v in _kv_file('/proc/meminfo', MEMINFO).items()}
            rec['cgroup'] = _cgroup(cg_dir)
            rec['net'] = _net()
            rec['gpu'] = gpu.sample()
            vl = {}
            for name, port in (('llm', llm_port), ('embed', embed_port)):
                try:
                    m = _metrics(f'http://127.0.0.1:{port}/metrics')
                    vl[name] = {k.removeprefix('vllm:'): m[k] for k in VLLM if k in m}
                except Exception:
                    pass
            rec['vllm'] = vl
            rec['sample_cost_ns'] = int((time.monotonic() - t0) * 1e9)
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
