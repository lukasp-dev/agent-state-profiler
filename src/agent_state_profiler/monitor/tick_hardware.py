"""The `hw` line of each progress.log tick: GPU clocks and throttling, memory, CPU, disk,
network and per-group process I/O, as short human-readable text.

Used by ticks.py (`python -m agent_state_profiler.monitor.progress sample`). Rates are over
the last tick; each reader returns None when its source is unavailable on the node:

    hw = TickHardware()
    hw.gpu(dt)   -> 'gpu0 41C sm 1980MHz mem 2619MHz membusy 12% pcie rx 3 tx 1MB/s throttle=none'
    hw.cpu(dt)   -> 'cpu usr 12% sys 3% iowait 0% busy-cores 2/96'
"""
import os
import subprocess
from pathlib import Path

GIB = 2 ** 30
MIB = 2 ** 20
KIB_PER_GIB = 2 ** 20                # /proc/meminfo is in kB
SECTOR_BYTES = 512
MIN_SHOWN_RATE = 0.1 * MIB           # disks / interfaces / groups below this are not listed
BUSY_CORE_FRACTION = 0.9             # a core counts as busy above this share of non-idle time
CGROUP_ROOT = Path('/sys/fs/cgroup')
# NVML clocks-event (throttle) reason bits; 0x1 (idle) and 0x2 (app clocks) are not throttling.
THROTTLE_REASONS = {0x4: 'sw-power', 0x8: 'hw-slowdown', 0x10: 'sync-boost', 0x20: 'sw-thermal',
                    0x40: 'hw-thermal', 0x80: 'power-brake', 0x100: 'display-clock'}


class TickHardware:
    """Hardware counters for the `hw` tick line; keeps the previous readings for rates."""

    def __init__(self):
        self.previous = {}
        self.nvml = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nvml = pynvml
        except Exception:
            pass

    def _rate(self, key, value, dt):
        """Per-second change of a counter since the last call; None at first or after a drop."""
        old = self.previous.get(key)
        self.previous[key] = value
        return None if old is None or value < old else (value - old) / dt

    # ------------------------------------------------------------------------ GPU
    def gpu(self, dt):
        nv = self.nvml
        if nv is None:
            return self._gpu_from_smi()
        try:
            count = nv.nvmlDeviceGetCount()
        except Exception:
            return None
        parts = []
        for index in range(count):
            try:
                parts.append(self._one_gpu(index))
            except Exception:
                parts.append(f"gpu{index} ?")
        return ' '.join(parts)

    def _one_gpu(self, index):
        nv = self.nvml
        handle = nv.nvmlDeviceGetHandleByIndex(index)
        readers = (
            lambda: f"{nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU)}C",
            lambda: f"sm {nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM)}MHz",
            lambda: f"mem {nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_MEM)}MHz",
            lambda: f"membusy {nv.nvmlDeviceGetUtilizationRates(handle).memory}%",
            lambda: (f"pcie rx {nv.nvmlDeviceGetPcieThroughput(handle, nv.NVML_PCIE_UTIL_RX_BYTES) / 1024:.0f}"
                     f" tx {nv.nvmlDeviceGetPcieThroughput(handle, nv.NVML_PCIE_UTIL_TX_BYTES) / 1024:.0f}MB/s"),
            lambda: 'throttle=' + (','.join(self._throttle_reasons(handle)) or 'none'),
        )
        fields = [f"gpu{index}"]
        for read in readers:
            try:
                fields.append(read())
            except Exception:
                pass
        return ' '.join(fields)

    def _throttle_reasons(self, handle):
        nv = self.nvml
        get_reasons = (getattr(nv, 'nvmlDeviceGetCurrentClocksEventReasons', None)
                       or nv.nvmlDeviceGetCurrentClocksThrottleReasons)
        bits = get_reasons(handle)
        return [name for bit, name in THROTTLE_REASONS.items() if bits & bit]

    def _gpu_from_smi(self):
        try:
            out = subprocess.run(['nvidia-smi', '--query-gpu=temperature.gpu,clocks.sm,clocks.mem,utilization.memory',
                                  '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5).stdout
            rows = [line.split(',') for line in out.strip().splitlines()]
            return ' '.join(f"gpu{i} {temp.strip()}C sm {sm.strip()}MHz mem {mem.strip()}MHz membusy {busy.strip()}%"
                            for i, (temp, sm, mem, busy) in enumerate(rows))
        except Exception:
            return None

    # --------------------------------------------------------------------- memory
    def mem(self):
        fields = []
        try:
            cgroup = _job_cgroup_memory()
            if cgroup:
                fields.append(cgroup)
        except Exception:
            pass
        try:
            with open('/proc/meminfo') as f:
                meminfo = {line.split(':')[0]: int(line.split()[1]) for line in f}
            fields.append(f"node avail {meminfo['MemAvailable'] / KIB_PER_GIB:.0f}GiB")
            fields.append(f"swap {(meminfo['SwapTotal'] - meminfo['SwapFree']) / KIB_PER_GIB:.1f}GiB")
        except Exception:
            pass
        return ' '.join(fields) or None

    # ------------------------------------------------------------------------ CPU
    def cpu(self, dt):
        try:
            with open('/proc/stat') as f:
                lines = [line.split() for line in f if line.startswith('cpu')]
        except OSError:
            return None
        summary, busy_cores = None, 0
        for fields in lines:
            name = fields[0]
            ticks = [int(x) for x in fields[1:9]]   # user nice system idle iowait irq softirq steal
            old = self.previous.get(('cpu', name))
            self.previous[('cpu', name)] = ticks
            if old is None or sum(ticks) <= sum(old):
                continue
            delta = [new - previous for new, previous in zip(ticks, old)]
            total = sum(delta)
            if name == 'cpu':
                summary = (f"cpu usr {(delta[0] + delta[1]) / total * 100:.0f}% "
                           f"sys {(delta[2] + delta[5] + delta[6]) / total * 100:.0f}% "
                           f"iowait {delta[4] / total * 100:.0f}%")
                if delta[7]:
                    summary += f" steal {delta[7] / total * 100:.0f}%"
            elif (total - delta[3] - delta[4]) / total > BUSY_CORE_FRACTION:
                busy_cores += 1
        if summary:
            summary += f" busy-cores {busy_cores}/{len(lines) - 1}"
        return summary

    # ------------------------------------------------------------- disk / network
    def disk(self, dt):
        fields = []
        try:
            with open('/proc/diskstats') as f:
                for line in f:
                    x = line.split()
                    device = x[2]
                    if device.startswith(('loop', 'ram', 'zram', 'sr')):
                        continue
                    if not os.path.exists(f'/sys/block/{device}'):      # skip partitions
                        continue
                    read = self._rate(('dr', device), int(x[5]) * SECTOR_BYTES, dt)
                    written = self._rate(('dw', device), int(x[9]) * SECTOR_BYTES, dt)
                    if read is not None and (read + written) >= MIN_SHOWN_RATE:
                        fields.append(f"{device} r {read / MIB:.1f} w {written / MIB:.1f}MB/s")
        except OSError:
            return None
        return 'disk ' + (' '.join(fields) if fields else 'idle')

    def net(self, dt):
        fields = []
        try:
            with open('/proc/net/dev') as f:
                lines = list(f)[2:]
            for line in lines:
                name, data = line.split(':', 1)
                name, x = name.strip(), data.split()
                if name == 'lo':
                    continue
                received = self._rate(('nr', name), int(x[0]), dt)
                sent = self._rate(('nt', name), int(x[8]), dt)
                if received is not None and (received + sent) >= MIN_SHOWN_RATE:
                    fields.append(f"{name} rx {received / MIB:.1f} tx {sent / MIB:.1f}MB/s")
        except OSError:
            return None
        return 'net ' + (' '.join(fields) if fields else 'idle')

    # ----------------------------------------------------------- per-group I/O
    def proc_io(self, pids_by_group, dt):
        """Per group: RSS, and read/write MB/s from /proc/<pid>/io read_bytes/write_bytes
        (bytes that reached storage: local disks and shared filesystems; page-cache hits
        and socket/pipe traffic are not counted)."""
        fields = []
        for group, (pids, rss) in pids_by_group.items():
            read_bytes = write_bytes = 0
            for pid in pids:
                try:
                    with open(f'/proc/{pid}/io') as f:
                        io = dict(line.split(': ') for line in f.read().splitlines())
                    read_bytes += int(io['read_bytes'])
                    write_bytes += int(io['write_bytes'])
                except (OSError, ValueError, KeyError):
                    pass
            # per-group counters drop when a process exits; _rate treats that as unknown
            read = self._rate(('pr', group), read_bytes, dt)
            written = self._rate(('pw', group), write_bytes, dt)
            text = f"{group} {rss / GIB:.1f}G"
            if read is not None and (read + written) >= MIN_SHOWN_RATE:
                text += f" io r {read / MIB:.1f} w {written / MIB:.1f}MB/s"
            fields.append(text)
        return ('rss ' + ' '.join(fields)) if fields else None


def _job_cgroup_memory():
    """'cgroup <used>/<limit>GiB' of the first ancestor cgroup with a memory limit (the Slurm
    job / step cgroup), None if there is none."""
    with open('/proc/self/cgroup') as f:
        cgroup_lines = f.read().splitlines()
    path = next(line.split(':', 2)[2] for line in cgroup_lines if line.startswith('0::'))
    base = CGROUP_ROOT / path.lstrip('/')
    for directory in [base, *base.parents]:
        limit, current = directory / 'memory.max', directory / 'memory.current'
        if limit.exists() and current.exists() and limit.read_text().strip() != 'max':
            return f"cgroup {int(current.read_text()) / GIB:.1f}/{int(limit.read_text()) / GIB:.0f}GiB"
        if directory == CGROUP_ROOT:
            break
    return None
