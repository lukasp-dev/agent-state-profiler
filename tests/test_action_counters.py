"""Per-action thread counters (action_counters.py) land on action_end."""
SCRIPT = r'''
import threading
from agent_state_profiler.tracing.trace import observe
class W:
    def cpu(self, n): return sum(i * i for i in range(n))
    def moved(self):
        out = []
        t = threading.Thread(target=lambda: out.append(1)); t.start(); t.join()
        return out
observe(W, 'cpu', 'w.cpu')
W().cpu(100000)
'''


def test_action_end_has_thread_counters(run_traced):
    events = run_traced(SCRIPT)
    thread = next(e['thread'] for e in events if e['kind'] == 'action_end')
    assert thread['thread_cpu_ns'] > 0
    assert set(thread['rusage']) == {'utime_us', 'stime_us', 'minflt', 'majflt', 'nvcsw', 'nivcsw'}
    if 'hw' in thread:                # perf available on this node
        assert thread['hw']['cycles'] > 0 and thread['hw']['instructions'] > 0
