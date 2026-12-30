"""Per-process hardware counters through perf_event_open(2), without the perf binary.

Used by the resources.jsonl sampler (resources.py, the `hw` field of each sample) and, one
group per thread, by tracing/action_counters.py inside traced processes.

The cluster nodes have no perf binary, and kernel.perf_event_paranoid is 2. At that level
an unprivileged user can still count user-space events of its own processes
(exclude_kernel=1, exclude_hv=1). This module opens one counter group per thread of the
job's processes through ctypes and reads it every sample:

  cycles, instructions                   CPU work (IPC = instructions / cycles)
  cache_references, cache_misses         generic last-level-cache events
  llc_read_misses                        PERF_TYPE_HW_CACHE LL / READ / MISS
  dtlb_read_misses                       PERF_TYPE_HW_CACHE DTLB / READ / MISS

Each value is scaled by time_enabled / time_running when the PMU had to multiplex the
group. running_frac (time running / time enabled, summed over a group's threads) reports how
much of the time the counters were actually on the PMU.

approx_llc_miss_bytes = cache_misses * 64 is an APPROXIMATE proxy for DRAM traffic caused by
user code. cache_misses is the generic last-level-cache miss event (LONGEST_LAT_CACHE.MISS
on Intel). The proxy ignores prefetches, writebacks, kernel-side traffic and other
processes. llc_read_misses (the HW_CACHE LL/READ/MISS event) is kept raw. On the login
node's Xeon 6972P it read about 500/s against about 15M/s cache_misses for a streaming
loop, so do not use it as the traffic proxy. True memory bandwidth needs uncore (IMC)
counters, which require system-wide access that paranoid=2 does not allow.

Threads: counters are per thread (no inherit), so every sample rescans /proc/<pid>/task
and attaches new threads. A thread that exited keeps its final count in the open fd. That
count is added once and the fd is closed. Attachment stops at ASP_HW_MAX_FDS open fds
(default: 60% of RLIMIT_NOFILE). threads_attached / threads_seen show the coverage.

    hw = HwCounters()            # reason stays set (and nothing is counted) if unavailable
    hw.sample({pid: group, ...}) # -> {group: {counter: delta since last call, ...}, ...}
"""
import ctypes
import os
import resource
import struct

PERF_TYPE_HARDWARE, PERF_TYPE_HW_CACHE = 0, 3
HW = {'cycles': 0, 'instructions': 1, 'cache_references': 2, 'cache_misses': 3}
# config = cache_id | (op << 8) | (result << 16); LL=2, DTLB=3, READ=0, MISS=1
CACHE = {'llc_read_misses': 2 | (0 << 8) | (1 << 16), 'dtlb_read_misses': 3 | (0 << 8) | (1 << 16)}
EVENTS = [(PERF_TYPE_HARDWARE, HW[k], k) for k in HW] + [(PERF_TYPE_HW_CACHE, v, k) for k, v in CACHE.items()]
NAMES = [k for _, _, k in EVENTS]

PERF_FORMAT_TOTAL_TIME_ENABLED, PERF_FORMAT_TOTAL_TIME_RUNNING, PERF_FORMAT_GROUP = 1, 2, 8
READ_FORMAT = PERF_FORMAT_GROUP | PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING
# flag bits: disabled 0, inherit 1, pinned 2, exclusive 3, exclude_user 4, exclude_kernel 5, exclude_hv 6
FLAGS = (1 << 5) | (1 << 6)
PERF_FLAG_FD_CLOEXEC = 8
SYS_perf_event_open = {'x86_64': 298, 'aarch64': 241}.get(os.uname().machine)
ATTR_SIZE = 128

_libc = ctypes.CDLL(None, use_errno=True)


def _attr(type_, config):
    buf = bytearray(ATTR_SIZE)
    # type u32, size u32, config u64, sample_period u64, sample_type u64, read_format u64, flags u64
    struct.pack_into('IIQQQQQ', buf, 0, type_, ATTR_SIZE, config, 0, 0, READ_FORMAT, FLAGS)
    return (ctypes.c_char * ATTR_SIZE).from_buffer(buf)


def _open(type_, config, tid, group_fd):
    if SYS_perf_event_open is None:
        raise OSError(0, 'unsupported architecture')
    attr = _attr(type_, config)
    fd = _libc.syscall(SYS_perf_event_open, ctypes.byref(attr), ctypes.c_int(tid), ctypes.c_int(-1),
                       ctypes.c_int(group_fd), ctypes.c_ulong(PERF_FLAG_FD_CLOEXEC))
    if fd < 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))
    return fd


class ThreadCounterGroup:
    """One perf counter group (the given events) on one thread; tid 0 is the calling thread."""
    __slots__ = ('fds', 'last', 'events', 'times')

    def __init__(self, tid, events):
        self.fds, self.events = [], events
        try:
            for type_, config, _ in events:
                self.fds.append(_open(type_, config, tid, self.fds[0] if self.fds else -1))
        except OSError:
            self.close()
            raise
        self.last = [0] * len(events)
        self.times = (0, 0)

    def read(self):
        """Scaled cumulative counts and (time_enabled, time_running) ns; None if unreadable."""
        n = len(self.fds)
        try:
            data = os.read(self.fds[0], 8 * (3 + n))
        except OSError:
            return None
        if len(data) < 8 * (3 + n):
            return None
        nr, enabled, running, *vals = struct.unpack(f'{3 + n}Q', data)
        scale = enabled / running if running else 0.0
        return [int(v * scale) for v in vals[:nr]], (enabled, running)

    def close(self):
        for fd in self.fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self.fds = []


class HwCounters:
    """Counter groups on every thread of the job's processes, summed per process group."""

    def __init__(self):
        self.reason = None
        self.threads = {}               # tid -> ThreadCounterGroup
        self.owner = {}                 # tid -> pid
        self.failed = set()             # tids that could not be attached (gone or refused)
        self.events = list(EVENTS)
        soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
        self.max_fds = int(os.environ.get('ASP_HW_MAX_FDS') or max(64, int(soft * 0.6)))
        self.dropped_events = []
        self._probe()

    def _probe(self):
        """Open the group on this thread. Drop events the PMU does not support; give up if
        the first event cannot be opened (denied, a VM without a PMU, ...)."""
        tid = ctypes.CDLL(None).syscall(186) if os.uname().machine == 'x86_64' else os.getpid()
        while self.events:
            try:
                ThreadCounterGroup(tid, self.events).close()
                return
            except OSError as e:
                if len(self.events) == 1 or e.errno in (1, 13):     # EPERM / EACCES: no point
                    self.reason = f'perf_event_open: {e.strerror} (errno {e.errno})'
                    self.events = []
                    return
                bad = None              # find which event fails on its own
                for ev in self.events:
                    try:
                        ThreadCounterGroup(tid, [ev]).close()
                    except OSError:
                        bad = ev
                        break
                if bad is None:         # each alone works: the group does not fit, drop the last
                    bad = self.events[-1]
                self.events.remove(bad)
                self.dropped_events.append(bad[2])

    def info(self):
        return {'events': [e[2] for e in self.events], 'dropped': self.dropped_events, 'reason': self.reason,
                'scope': 'user space only (exclude_kernel, exclude_hv), per thread', 'max_fds': self.max_fds,
                'approx_llc_miss_bytes': 'cache_misses * 64, approximate DRAM traffic proxy'}

    def sample(self, pid_group):
        """pid_group: {pid: group}. Returns {group: deltas} since the previous call."""
        if not self.events:
            return None
        names = [e[2] for e in self.events]
        out = {}
        seen = {}

        def group_totals(group):
            return out.setdefault(group, dict.fromkeys(names, 0) | {'threads_attached': 0, 'threads_seen': 0,
                                                                     '_frac': [], 'processes': 0})

        def acc(group, delta, frac):
            g = group_totals(group)
            for k, v in zip(names, delta):
                g[k] += v
            g['_frac'].append(frac)         # (enabled, running) deltas

        for pid, group in pid_group.items():
            try:
                tids = [int(t) for t in os.listdir(f'/proc/{pid}/task')]
            except OSError:
                continue
            g = group_totals(group)
            g['processes'] += 1
            g['threads_seen'] += len(tids)
            for tid in tids:
                seen[tid] = group
                if tid not in self.threads and tid not in self.failed:
                    if self._fds() + len(self.events) > self.max_fds:
                        continue
                    try:
                        th = ThreadCounterGroup(tid, self.events)
                    except OSError:
                        self.failed.add(tid)
                        continue
                    self.threads[tid], self.owner[tid] = th, group
                    r = th.read()       # start from now, not from the thread's start
                    if r:
                        th.last, th.times = r
                if tid in self.threads:
                    g['threads_attached'] += 1
        for tid, th in list(self.threads.items()):
            r = th.read()
            group = seen.get(tid, self.owner.get(tid))
            if r is not None:
                vals, times = r
                acc(group, [max(0, v - l) for v, l in zip(vals, th.last)],
                    (times[0] - th.times[0], times[1] - th.times[1]))
                th.last, th.times = vals, times
            if tid not in seen:         # exited: final count taken above
                th.close()
                del self.threads[tid]
                self.owner.pop(tid, None)
        self.failed &= set(seen)
        for g in out.values():
            f = g.pop('_frac')
            en = sum(e for e, _ in f)
            g['running_frac'] = round(sum(r for _, r in f) / en, 3) if en else None   # PMU multiplexing
            if 'cycles' in g and 'instructions' in g and g['cycles']:
                g['ipc'] = round(g['instructions'] / g['cycles'], 3)
            if 'cache_misses' in g:
                g['approx_llc_miss_bytes'] = g['cache_misses'] * 64
        return out

    def _fds(self):
        return sum(len(t.fds) for t in self.threads.values())

    def close(self):
        for th in self.threads.values():
            th.close()
        self.threads.clear()
