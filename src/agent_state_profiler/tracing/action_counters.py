"""Hardware and OS counters of one action, read on the thread that runs it at its start and end.

The resource sampler (resources.py, hwcounters.py) reads every ASP_RES_PERIOD_S (1 s), which
cannot attribute anything to the many short actions (Mem0's qdrant ops 2-4 ms, embeddings
15-30 ms, searches ~40 ms). Here trace.observe takes a snapshot of the calling thread when an
action starts and the difference when it ends, so action_end carries that action's own
counts (inclusive of nested actions on the same thread, like its duration):

  thread_cpu_ns                       time.thread_time_ns delta (CPU time of this thread)
  rusage   utime_us stime_us minflt majflt nvcsw nivcsw   getrusage(RUSAGE_THREAD) deltas
           (utime / stime are tick-sampled: use thread_cpu_ns for short actions)
  hw       cycles instructions cache_misses (user space, perf_event_open on this thread,
           scaled for multiplexing), ipc, running_frac (time on the PMU / time enabled;
           below 1 when the sampler's counters on the same thread compete for the PMU)

Work the action hands to other threads or processes is not in these numbers (it is in
those threads' own actions, or in the sampler's per-process counters); an action that ends
on another thread than it started on gets no counters ('thread_moved').

ASP_ACTION_COUNTERS=0 turns it off; ASP_ACTION_HW=0 keeps rusage / CPU time and drops perf.
Cost: one getrusage, one thread_time and one 40-byte read() at each end (a few microseconds).
"""
import os
import resource
import threading
import time

ENABLED = os.environ.get('ASP_ACTION_COUNTERS', '1') == '1'
HW_ENABLED = ENABLED and os.environ.get('ASP_ACTION_HW', '1') == '1'
MAX_THREADS = int(os.environ.get('ASP_ACTION_HW_MAX_THREADS', '512'))
RUSAGE_THREAD = getattr(resource, 'RUSAGE_THREAD', 1)

_local = threading.local()
_lock = threading.Lock()
_open_threads = 0
_hw_error = None                     # why perf is off, once known


class _ThreadHW:
    """A 3-event perf group on the calling thread (tid 0), closed when the thread ends."""
    EVENTS = None

    def __init__(self):
        from agent_state_profiler.monitor import hwcounters as hc
        if _ThreadHW.EVENTS is None:
            _ThreadHW.EVENTS = [e for e in hc.EVENTS if e[2] in ('cycles', 'instructions', 'cache_misses')]
        self.t = hc.ThreadCounterGroup(0, _ThreadHW.EVENTS)
        self.names = [e[2] for e in _ThreadHW.EVENTS]

    def read(self):
        r = self.t.read()
        return None if r is None else (r[0], r[1])

    def __del__(self):               # threading.local drops it when the thread exits
        global _open_threads
        try:
            self.t.close()
            with _lock:
                _open_threads -= 1
        except Exception:
            pass


def _hw():
    global _open_threads, _hw_error, HW_ENABLED
    h = getattr(_local, 'hw', False)
    if h is not False:
        return h
    h = None
    with _lock:
        full = _open_threads >= MAX_THREADS
        if not full:
            _open_threads += 1
    if not full:
        try:
            h = _ThreadHW()
        except Exception as e:       # no perf on this node / architecture: rusage only
            with _lock:
                _open_threads -= 1
            _hw_error = f'{type(e).__name__}: {e}'
            HW_ENABLED = False
    _local.hw = h
    return h


def begin():
    """Snapshot of the calling thread, or None when off."""
    if not ENABLED:
        return None
    try:
        ru = resource.getrusage(RUSAGE_THREAD)
        h = _hw() if HW_ENABLED else None
        return (threading.get_ident(), time.thread_time_ns(), ru, h, h.read() if h else None)
    except Exception:
        return None


def end(snap):
    """Counts since begin(snap) on the same thread: a dict for action_end, or {}."""
    if snap is None:
        return {}
    tid, cpu0, ru0, h, hw0 = snap
    if threading.get_ident() != tid:
        return {'thread_moved': True}
    try:
        cpu1, ru1 = time.thread_time_ns(), resource.getrusage(RUSAGE_THREAD)
        out = {'thread_cpu_ns': cpu1 - cpu0,
               'rusage': {'utime_us': round((ru1.ru_utime - ru0.ru_utime) * 1e6),
                          'stime_us': round((ru1.ru_stime - ru0.ru_stime) * 1e6),
                          'minflt': ru1.ru_minflt - ru0.ru_minflt, 'majflt': ru1.ru_majflt - ru0.ru_majflt,
                          'nvcsw': ru1.ru_nvcsw - ru0.ru_nvcsw, 'nivcsw': ru1.ru_nivcsw - ru0.ru_nivcsw}}
        hw1 = h.read() if h and hw0 else None
        if hw1:
            d = {n: max(0, b - a) for n, a, b in zip(h.names, hw0[0], hw1[0])}
            en, run = hw1[1][0] - hw0[1][0], hw1[1][1] - hw0[1][1]
            d['running_frac'] = round(run / en, 3) if en else None
            if d.get('cycles'):
                d['ipc'] = round(d['instructions'] / d['cycles'], 3)
            out['hw'] = d
        return {'thread': out}
    except Exception:
        return {}


def info():
    return dict(enabled=ENABLED, hw=HW_ENABLED, hw_error=_hw_error, max_threads=MAX_THREADS)
