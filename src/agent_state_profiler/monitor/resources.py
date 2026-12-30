"""Machine-readable resource samples for a run: $ASP_OUT/resources.jsonl.

Runs as its own process beside the job, from job start to teardown (scripts/lib.sh):

    python -m agent_state_profiler.monitor.resources --root-pid <job shell pid>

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

The readers live in system_readers.py (/proc, /sys), background_readers.py (slow reads on
their own threads), machine.py (GPUs, capacity) and processes.py (the job tree and groups).
"""
import json
import os
import time
from pathlib import Path

from agent_state_profiler.monitor import system_readers as sysread
from agent_state_profiler.monitor.background_readers import PssReader, VllmMetricsReader, age_ms
from agent_state_profiler.monitor.machine import GpuSampler, capacity
from agent_state_profiler.monitor.processes import ProcessGroups, full_scan_tree, job_tree

PERIOD = float(os.environ.get('ASP_RES_PERIOD_S', '1'))
PSS_PERIOD = float(os.environ.get('ASP_RES_PSS_PERIOD_S', '5'))
SCRAPE_TIMEOUT = float(os.environ.get('ASP_RES_SCRAPE_TIMEOUT_S', '0.5'))
GAP_PERIODS = 2                   # a sample this many periods late records gap_s
MIN_SLEEP_S = 0.05


def _hardware_counters():
    """(HwCounters or None, res_meta.hw info)."""
    if os.environ.get('ASP_HWCOUNTERS', '1') != '1':
        return None, {'reason': 'ASP_HWCOUNTERS=0'}
    try:
        from agent_state_profiler.monitor.hwcounters import HwCounters
        counters = HwCounters()
        info = counters.info()
    except Exception as e:
        return None, {'reason': f'{type(e).__name__}: {e}'}
    return (counters if counters.events else None), info


class _Laps:
    """Milliseconds spent on each part of one sample (sample_cost_parts_ms)."""

    def __init__(self, started):
        self.last, self.parts = started, {}

    def __call__(self, name):
        now = time.monotonic()
        self.parts[name] = round((now - self.last) * 1e3, 2)
        self.last = now


class ResourceSampler:
    """Writes res_meta once, then one res_sample per period."""

    def __init__(self, root_pid, llm_port, embed_port):
        self.root_pid, self.llm_port, self.embed_port = root_pid, llm_port, embed_port
        self.cgroup_dir = sysread.job_cgroup()
        self.gpus = GpuSampler(PERIOD)
        self.hw, self.hw_info = _hardware_counters()
        self.pss = PssReader(PSS_PERIOD)
        self.pss.start()
        urls = {name: f'http://127.0.0.1:{port}/metrics'
                for name, port in (('llm', llm_port), ('embed', embed_port)) if port}
        self.vllm = VllmMetricsReader(urls, PERIOD, SCRAPE_TIMEOUT)
        self.vllm.start()
        self.group_cache = {}          # pid -> group, kept for the whole run
        self.my_pid = os.getpid()
        self.previous_mono_ns = None

    def meta(self):
        return {'kind': 'res_meta', 'time_ns': time.time_ns(), 'mono_ns': time.monotonic_ns(),
                'period_s': PERIOD, 'clk_tck': os.sysconf('SC_CLK_TCK'),
                'page_size': os.sysconf('SC_PAGE_SIZE'),
                'cgroup': str(self.cgroup_dir) if self.cgroup_dir else None,
                'root_pid': self.root_pid, 'pss_period_s': PSS_PERIOD, 'hw': self.hw_info,
                'gpu_nvml': self.gpus.nvml is not None, 'capacity': capacity(self.gpus, self.cgroup_dir)}

    def _tree(self):
        tree = job_tree(self.root_pid) if self.root_pid else {}
        return full_scan_tree(self.root_pid) if tree is None else tree

    def _processes(self, tree):
        groups = ProcessGroups(tree, self.root_pid, self.llm_port, self.embed_port, cache=self.group_cache)
        procs = {}
        now_ns = time.monotonic_ns()
        for pid in tree:
            if pid == self.my_pid:
                continue
            record = sysread.process_record(pid)
            if record:
                record['group'] = groups.of(pid)
                pss = self.pss.latest.get(pid)
                if pss:
                    record.update(pss[1])
                    record['pss_age_ms'] = age_ms(pss[0], now_ns)
                procs[pid] = record
        self.pss.pids = tuple(procs)
        return procs

    def _vllm(self):
        servers, now_ns = {}, time.monotonic_ns()
        for name in self.vllm.urls:
            values, age = self.vllm.get(name, now_ns)
            if values is not None:
                servers[name] = dict(values, age_ms=age)
        return servers

    def sample(self, started):
        lap = _Laps(started)
        record = {'kind': 'res_sample', 'time_ns': time.time_ns(), 'mono_ns': time.monotonic_ns()}
        if (self.previous_mono_ns is not None
                and record['mono_ns'] - self.previous_mono_ns > GAP_PERIODS * PERIOD * 1e9):
            record['gap_s'] = round((record['mono_ns'] - self.previous_mono_ns) / 1e9, 3)
        self.previous_mono_ns = record['mono_ns']
        tree = self._tree()
        lap('tree')
        record['procs'] = procs = self._processes(tree)
        lap('procs')
        if self.hw:
            try:
                record['hw'] = self.hw.sample({pid: p['group'] for pid, p in procs.items()})
            except Exception as e:
                record['hw_error'] = repr(e)
            lap('hw')
        record['vmstat'] = sysread.vmstat()
        record['meminfo'] = sysread.meminfo_bytes()
        record['cgroup'] = sysread.cgroup_record(self.cgroup_dir)
        record['net'] = sysread.net_counters()
        lap('node')
        record['gpu'] = self.gpus.sample(set(procs))
        lap('gpu')
        record['vllm'] = self._vllm()
        lap('vllm')
        record['sample_cost_ns'] = int((time.monotonic() - started) * 1e9)
        record['sample_cost_parts_ms'] = lap.parts
        return record


def sample(root_pid, llm_port, embed_port):
    """Append res_meta and then a res_sample every PERIOD seconds, forever."""
    path = Path(os.environ['ASP_OUT']) / 'resources.jsonl'
    sampler = ResourceSampler(root_pid, llm_port, embed_port)
    with path.open('a') as f:
        f.write(json.dumps(sampler.meta()) + '\n')
        while True:
            started = time.monotonic()
            f.write(json.dumps(sampler.sample(started)) + '\n')
            f.flush()
            time.sleep(max(MIN_SLEEP_S, PERIOD - (time.monotonic() - started)))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root-pid', type=int, default=os.getppid())
    parser.add_argument('--port', type=int, default=int(os.environ.get('ASP_LLM_PORT', '18080')))
    parser.add_argument('--embed-port', type=int, default=int(os.environ.get('ASP_EMBED_PORT', '18081')))
    args = parser.parse_args()
    sample(args.root_pid, args.port, args.embed_port)


if __name__ == '__main__':
    main()
