"""Raw counters of processes, the job's cgroup and the node, read from /proc and /sys.

Used by resources.py (the resources.jsonl sampler, started beside the job by scripts/lib.sh).
Every reader returns cumulative counters, never rates, and None / {} when its source is
missing on the node:

    process_record(pid)   -> {'state': 'S', 'minflt': ..., 'utime': ..., 'rss': ..., 'io': {...}}
    cgroup_record(job_cgroup())  -> {'path': ..., 'current': ..., 'stat': {...}, 'psi_memory_us': {...}}
"""
import os
from pathlib import Path

CGROUP_ROOT = Path('/sys/fs/cgroup')
KIB = 1024

VMSTAT = ('pgfault', 'pgmajfault', 'pgscan_kswapd', 'pgscan_direct', 'pgsteal_kswapd', 'pgsteal_direct',
          'pgscan_khugepaged', 'pgsteal_khugepaged', 'workingset_refault_anon', 'workingset_refault_file',
          'workingset_activate_anon', 'workingset_activate_file', 'pswpin', 'pswpout', 'pgpgin', 'pgpgout',
          'allocstall_normal', 'allocstall_movable', 'compact_stall', 'thp_fault_alloc', 'oom_kill',
          'nr_free_pages', 'nr_file_pages', 'nr_anon_pages', 'nr_dirty', 'nr_writeback')
MEMINFO = ('MemTotal', 'MemAvailable', 'Cached', 'SwapTotal', 'SwapFree', 'Dirty', 'Writeback')
CGROUP_STAT = ('anon', 'file', 'kernel', 'sock', 'shmem', 'file_dirty', 'file_writeback', 'pgfault', 'pgmajfault',
               'pgscan', 'pgsteal', 'pgscan_direct', 'pgsteal_direct', 'pgscan_kswapd', 'pgsteal_kswapd',
               'workingset_refault_anon', 'workingset_refault_file', 'pgactivate', 'pgdeactivate', 'thp_fault_alloc')
CGROUP_MEMORY_FILES = ('memory.current', 'memory.max', 'memory.swap.current', 'memory.peak')
PRESSURE_RESOURCES = ('memory', 'io', 'cpu')


def key_value_file(path, keys=None):
    """{key: int} of a "key value" or "Key:  value kB" file (only `keys` if given)."""
    out = {}
    try:
        with open(path) as f:
            for line in f:
                parts = line.replace(':', ' ', 1).split()
                if len(parts) >= 2 and (keys is None or parts[0] in keys):
                    try:
                        out[parts[0]] = int(parts[1])
                    except ValueError:
                        pass
    except OSError:
        pass
    return out


# ----------------------------------------------------------------------- node
def vmstat():
    return key_value_file('/proc/vmstat', VMSTAT)


def meminfo_bytes():
    return {key: value * KIB for key, value in key_value_file('/proc/meminfo', MEMINFO).items()}


def net_counters():
    """{interface: rx/tx bytes and packets} from /proc/net/dev."""
    out = {}
    try:
        with open('/proc/net/dev') as f:
            lines = list(f)[2:]
        for line in lines:
            name, data = line.split(':', 1)
            x = data.split()
            out[name.strip()] = {'rx_bytes': int(x[0]), 'rx_packets': int(x[1]),
                                 'tx_bytes': int(x[8]), 'tx_packets': int(x[9])}
    except OSError:
        pass
    return out


# --------------------------------------------------------------------- cgroup
def job_cgroup():
    """The job's memory cgroup: the first ancestor with a memory limit (else this process's
    own cgroup if it has memory.stat), None without cgroup v2."""
    try:
        with open('/proc/self/cgroup') as f:
            relative = next(line.split(':', 2)[2].strip() for line in f if line.startswith('0::'))
    except (OSError, StopIteration):
        return None
    base = CGROUP_ROOT / relative.lstrip('/')
    for directory in [base, *base.parents]:
        try:
            if (directory / 'memory.max').read_text().strip() != 'max':
                return directory
        except OSError:
            pass
        if directory == CGROUP_ROOT:
            break
    return base if (base / 'memory.stat').exists() else None


def _pressure_totals(path):
    """{'some': us, 'full': us} of a PSI file, None if unreadable."""
    try:
        out = {}
        with open(path) as f:
            for line in f:
                kind, *fields = line.split()
                out[kind] = int(dict(field.split('=') for field in fields)['total'])
        return out
    except (OSError, KeyError, ValueError):
        return None


def cgroup_record(directory):
    if directory is None:
        return None
    record = {'path': str(directory)}
    for name in CGROUP_MEMORY_FILES:
        try:
            value = (directory / name).read_text().strip()
            record[name.split('.', 1)[1]] = None if value == 'max' else int(value)
        except (OSError, ValueError):
            pass
    record['stat'] = key_value_file(directory / 'memory.stat', CGROUP_STAT)
    record['events'] = key_value_file(directory / 'memory.events')
    for resource in PRESSURE_RESOURCES:
        pressure = _pressure_totals(directory / f'{resource}.pressure')
        if pressure:
            record[f'psi_{resource}_us'] = pressure
    return record


# ------------------------------------------------------------------- processes
def context_switches(pid):
    """vcsw / nvcsw summed over every thread of the process. /proc/<pid>/status counts the main
    thread only, which for vLLM's engine (60+ threads) missed most switches before 2026-12-22;
    /proc/<pid>/task/<tid>/status has each thread's. ~20 us per thread."""
    voluntary = involuntary = 0
    try:
        tids = os.listdir(f'/proc/{pid}/task')
    except OSError:
        return {'vcsw': None, 'nvcsw': None}
    for tid in tids:
        try:
            with open(f'/proc/{pid}/task/{tid}/status') as f:
                for line in f:
                    if line.startswith('voluntary_ctxt_switches:'):
                        voluntary += int(line.split()[1])
                    elif line.startswith('nonvoluntary_ctxt_switches:'):
                        involuntary += int(line.split()[1])
                        break
        except (OSError, ValueError):
            continue                  # a thread that exited between listdir and open
    return {'vcsw': voluntary, 'nvcsw': involuntary}


def _io_counters(pid):
    io = {}
    try:
        with open(f'/proc/{pid}/io') as f:
            for line in f:
                key, value = line.split(': ')
                io[key] = int(value)
    except (OSError, ValueError):
        pass
    return io or None


def process_record(pid):
    """State, faults, CPU ticks, threads, memory, context switches and I/O of one process;
    None if it is gone."""
    record = {}
    try:
        with open(f'/proc/{pid}/stat') as f:
            stat = f.read()
        fields = stat[stat.rindex(')') + 2:].split()
        record.update(state=fields[0], minflt=int(fields[7]), majflt=int(fields[9]), utime=int(fields[11]),
                      stime=int(fields[12]), threads=int(fields[17]), start_ticks=int(fields[19]))
    except (OSError, ValueError, IndexError):
        return None
    status = key_value_file(f'/proc/{pid}/status', ('VmRSS', 'VmSwap', 'VmHWM'))
    record.update(rss=status.get('VmRSS', 0) * KIB, swap=status.get('VmSwap', 0) * KIB,
                  hwm=status.get('VmHWM', 0) * KIB)
    record.update(context_switches(pid))
    record['io'] = _io_counters(pid)
    return record


def proportional_memory(pid):
    """pss / pss_anon / pss_file / pss_shmem bytes from smaps_rollup (slow: see
    background_readers.PssReader), None if unreadable."""
    rollup = key_value_file(f'/proc/{pid}/smaps_rollup', ('Pss', 'Pss_Anon', 'Pss_File', 'Pss_Shmem'))
    if not rollup:
        return None
    return dict(pss=rollup.get('Pss', 0) * KIB, pss_anon=rollup.get('Pss_Anon', 0) * KIB,
                pss_file=rollup.get('Pss_File', 0) * KIB, pss_shmem=rollup.get('Pss_Shmem', 0) * KIB)
