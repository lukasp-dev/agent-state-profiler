"""GPU readings for each resources.jsonl sample, and the machine's static capacity.

Used by resources.py:

    gpus = GpuSampler(period_s=1)       # NVML; .nvml is None when unavailable
    gpus.sample(job_pids)  -> [{'index': 0, 'util': 97, 'mem_used': ..., 'throttle': [], ...}, ...]
    capacity(gpus, job_cgroup())        -> {'host', 'gpus': [...], 'cpu': {...}, 'memory': {...}}
"""
import os
import socket
import time
from pathlib import Path

from agent_state_profiler.monitor.background_readers import PcieReader

# NVML clocks-event reason bits and their names in resources.jsonl (gpu_idle, 0x1, is left out).
THROTTLE = ((0x2, 'app_clocks'), (0x4, 'sw_power'), (0x8, 'hw_slowdown'), (0x10, 'sync_boost'),
            (0x20, 'sw_thermal'), (0x40, 'hw_thermal'), (0x80, 'hw_power_brake'), (0x100, 'display_clocks'))


def _read_fields(readers):
    """{key: reader()} for the readers that succeed."""
    fields = {}
    for key, read in readers:
        try:
            fields[key] = read()
        except Exception:
            pass
    return fields


class GpuSampler:
    """Every visible GPU's fast NVML fields (well under 1 ms per GPU), plus the newest PCIe
    reading of the GPUs the job uses (from a PcieReader thread)."""

    def __init__(self, period_s):
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nvml = pynvml
        except Exception:
            self.nvml = None
        self.pcie = None
        if self.nvml is not None:
            self.pcie = PcieReader(self.nvml, period_s)
            self.pcie.start()

    def sample(self, job_pids=()):
        """One dict per GPU (pcie_age_ms: how old the PCIe reading is). Also tells the PCIe
        reader which GPUs the job uses: the ones running a process of the job."""
        nv = self.nvml
        if nv is None:
            return None
        gpus, used, now_ns = [], [], time.monotonic_ns()
        for index in range(nv.nvmlDeviceGetCount()):
            gpu = {'index': index, **self._fields(nv.nvmlDeviceGetHandleByIndex(index))}
            if job_pids and any(pid in job_pids for pid in (gpu.get('procs') or {})):
                used.append(index)
            pcie, age = self.pcie.get(index, now_ns)
            if pcie is not None:
                gpu['pcie_rx_kbps'], gpu['pcie_tx_kbps'], gpu['pcie_age_ms'] = pcie[0], pcie[1], age
            gpus.append(gpu)
        self.pcie.wanted = tuple(used)
        return gpus

    def _fields(self, handle):
        nv = self.nvml
        return _read_fields((
            ('util', lambda: nv.nvmlDeviceGetUtilizationRates(handle).gpu),
            ('mem_util', lambda: nv.nvmlDeviceGetUtilizationRates(handle).memory),
            ('mem_used', lambda: nv.nvmlDeviceGetMemoryInfo(handle).used),
            ('power_mw', lambda: nv.nvmlDeviceGetPowerUsage(handle)),
            ('sm_clock', lambda: nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM)),
            ('mem_clock', lambda: nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_MEM)),
            ('temperature_c', lambda: nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU)),
            ('throttle', lambda: self._throttle_reasons(handle)),
            ('procs', lambda: {p.pid: p.usedGpuMemory for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)}),
        ))

    def _throttle_reasons(self, handle):
        nv = self.nvml
        get_reasons = (getattr(nv, 'nvmlDeviceGetCurrentClocksEventReasons', None)
                       or nv.nvmlDeviceGetCurrentClocksThrottleReasons)
        bits = get_reasons(handle)
        return [name for bit, name in THROTTLE if bits & bit]


# ------------------------------------------------------------------------ capacity
def _add_gpu_capacity(nv, gpus):
    """Appends one dict per GPU to gpus (those read before an NVML failure stay)."""
    for index in range(nv.nvmlDeviceGetCount()):
        handle = nv.nvmlDeviceGetHandleByIndex(index)
        gpu = {'index': index}
        for key, value in _read_fields((
                ('name', lambda: nv.nvmlDeviceGetName(handle)),
                ('mem_total', lambda: nv.nvmlDeviceGetMemoryInfo(handle).total),
                ('power_limit_w', lambda: nv.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000),
                ('max_sm_mhz', lambda: nv.nvmlDeviceGetMaxClockInfo(handle, nv.NVML_CLOCK_SM)),
                ('max_mem_mhz', lambda: nv.nvmlDeviceGetMaxClockInfo(handle, nv.NVML_CLOCK_MEM)),
                ('bus_id', lambda: nv.nvmlDeviceGetPciInfo(handle).busId))).items():
            gpu[key] = value.decode() if isinstance(value, bytes) else value
        bus_id = gpu.get('bus_id')
        if bus_id:                      # NVML "00000000:BB:00.0" -> sysfs "0000:bb:00.0"
            try:
                gpu['numa'] = int(Path(f'/sys/bus/pci/devices/{bus_id[-12:].lower()}/numa_node').read_text())
            except (OSError, ValueError):
                pass
        gpus.append(gpu)


def _cpu_capacity(cpu):
    cpu['node_cores'] = os.cpu_count()
    cpu['job_cores'] = len(os.sched_getaffinity(0))
    cpu['numa_nodes'] = len([d for d in os.listdir('/sys/devices/system/node')
                             if d.startswith('node') and d[4:].isdigit()])
    with open('/proc/cpuinfo') as f:
        for line in f:
            if line.startswith('model name'):
                cpu['model'] = line.split(':', 1)[1].strip()
                break


def _memory_totals():
    totals = {}
    with open('/proc/meminfo') as f:
        for line in f:
            key, value = line.split(':', 1)
            if key in ('MemTotal', 'SwapTotal'):
                totals[key] = int(value.split()[0]) * 1024
    return totals


def capacity(gpus, cgroup_dir):
    """Static limits of the machine, written once into res_meta.capacity so percentages can
    be read against the whole (analysis/hardware.py): every visible GPU's name, memory,
    power cap, max clocks and NUMA node; the node's and the job's CPU count; RAM, swap and the
    job cgroup's memory and CPU limits."""
    cap = {'host': socket.gethostname(), 'gpus': [], 'cpu': {}, 'memory': {}}
    if gpus.nvml is not None:
        try:
            _add_gpu_capacity(gpus.nvml, cap['gpus'])
        except Exception:
            pass
    try:
        _cpu_capacity(cap['cpu'])
    except Exception:
        pass
    try:
        totals = _memory_totals()
        cap['memory']['node_total'], cap['memory']['swap_total'] = totals.get('MemTotal'), totals.get('SwapTotal')
    except Exception:
        pass
    if cgroup_dir:
        try:
            limit = (cgroup_dir / 'memory.max').read_text().strip()
            cap['memory']['cgroup_limit'] = int(limit) if limit != 'max' else None
        except (OSError, ValueError):
            pass
        try:
            quota, period = (cgroup_dir / 'cpu.max').read_text().split()
            cap['cpu']['cpu_quota_cores'] = round(int(quota) / int(period), 2) if quota != 'max' else None
        except (OSError, ValueError):
            pass
    return cap
