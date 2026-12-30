"""Slow reads kept off the resources.jsonl sampling loop, each on its own daemon thread.

Used by resources.py. Each thread refreshes `latest` on its own period; the loop takes the
newest value and records how old it is (pss_age_ms, pcie_age_ms, vllm.<server>.age_ms). These
reads wait rather than compute (smaps_rollup holds the target's mmap lock, NVML's PCIe counters
sleep ~20 ms per call, an HTTP scrape waits on a busy server), so a slow one delays only its
own thread:

    pss = PssReader(period_s=5); pss.start()
    pss.pids = (1234, 5678)            # which processes to read, updated every sample
    pss.latest.get(1234)               # -> (mono_ns of the reading, {'pss': ..., ...})
"""
import os
import threading
import time

from agent_state_profiler.monitor.prometheus import scrape
from agent_state_profiler.monitor.system_readers import proportional_memory

PSS_MIN_SLEEP_S = 0.2
MIN_SLEEP_S = 0.05

# vLLM series recorded in resources.jsonl (without the 'vllm:' prefix).
VLLM_SERIES = ('vllm:num_requests_running', 'vllm:num_requests_waiting', 'vllm:kv_cache_usage_perc',
               'vllm:prompt_tokens_total', 'vllm:generation_tokens_total', 'vllm:num_preemptions_total',
               'vllm:prefix_cache_hits_total', 'vllm:prefix_cache_queries_total',
               'vllm:request_queue_time_seconds_sum', 'vllm:request_prefill_time_seconds_sum',
               'vllm:request_decode_time_seconds_sum', 'vllm:request_success_total')


def age_ms(read_at_ns, now_ns):
    return (now_ns - read_at_ns) // 1_000_000


class PssReader(threading.Thread):
    """smaps_rollup of the job's processes. smaps_rollup walks every mapping of a process,
    which is slow for vLLM's huge address space, and it blocks while the process holds its
    mmap lock."""

    def __init__(self, period_s):
        super().__init__(daemon=True)
        self.period_s = period_s
        self.pids = ()
        self.latest = {}          # pid -> (mono_ns, values)

    def run(self):
        while True:
            started = time.monotonic()
            for pid in list(self.pids):
                values = proportional_memory(pid)
                if values:
                    self.latest[pid] = (time.monotonic_ns(), values)
            for pid in [p for p in self.latest if p not in self.pids]:
                self.latest.pop(pid, None)
            time.sleep(max(PSS_MIN_SLEEP_S, self.period_s - (time.monotonic() - started)))


class PeriodicReader(threading.Thread):
    """Calls read() every period_s; keeps {key: (mono_ns, value)} of the newest results."""

    def __init__(self, period_s):
        super().__init__(daemon=True)
        self.period_s = period_s
        self.latest = {}          # key -> (mono_ns, value)

    def read(self):
        """-> {key: value}; overridden by subclasses."""
        return {}

    def run(self):
        while True:
            started = time.monotonic()
            try:
                for key, value in self.read().items():
                    self.latest[key] = (time.monotonic_ns(), value)
            except Exception:
                pass
            time.sleep(max(MIN_SLEEP_S, self.period_s - (time.monotonic() - started)))

    def get(self, key, now_ns):
        """(newest value, its age in ms), or (None, None)."""
        got = self.latest.get(key)
        return (got[1], age_ms(got[0], now_ns)) if got else (None, None)


class PcieReader(PeriodicReader):
    """PCIe rx/tx of the GPUs this job uses. nvmlDeviceGetPcieThroughput measures over a ~20 ms
    window and blocks for it, so 2 calls x 8 GPUs took ~330 ms of every 1 s sample on a whole
    node (ASP_EXCLUSIVE=1). Only GPUs that run one of the job's processes are read
    (ASP_SAMPLE_GPUS=0,1 overrides)."""

    def __init__(self, nvml, period_s):
        super().__init__(period_s)
        self.nvml = nvml
        self.wanted = ()          # set by the GPU sampler every sample
        fixed = os.environ.get('ASP_SAMPLE_GPUS')
        self.fixed = tuple(int(x) for x in fixed.split(',') if x.strip()) if fixed else None

    def read(self):
        nv, out = self.nvml, {}
        for index in (self.fixed if self.fixed is not None else self.wanted):
            handle = nv.nvmlDeviceGetHandleByIndex(index)
            out[index] = (nv.nvmlDeviceGetPcieThroughput(handle, nv.NVML_PCIE_UTIL_RX_BYTES),
                          nv.nvmlDeviceGetPcieThroughput(handle, nv.NVML_PCIE_UTIL_TX_BYTES))
        return out


class VllmMetricsReader(PeriodicReader):
    """vLLM /metrics scrapes (HTTP; slow when the server is busy)."""

    def __init__(self, urls, period_s, timeout_s):
        super().__init__(period_s)
        self.urls = urls          # server name -> url
        self.timeout_s = timeout_s

    def read(self):
        out = {}
        for name, url in self.urls.items():
            try:
                metrics = scrape(url, self.timeout_s, only_prefix='vllm:')
                out[name] = {key.removeprefix('vllm:'): metrics[key] for key in VLLM_SERIES if key in metrics}
            except Exception:
                pass
        return out
