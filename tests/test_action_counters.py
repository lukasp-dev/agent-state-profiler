"""Per-action thread counters (action_counters.py) land on action_end."""
import json
import os
import subprocess
import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[1] / 'src')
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


def test_action_end_has_thread_counters(tmp_path):
    env = dict(os.environ, ASP_OUT=str(tmp_path), PYTHONPATH=SRC)
    env.pop('ASP_ADAPTER_SOCKET', None)
    subprocess.run([sys.executable, '-c', SCRIPT], check=True, env=env, cwd=tmp_path)
    ends = [json.loads(l) for f in tmp_path.glob('trace-*.jsonl') for l in f.open()]
    th = next(e['thread'] for e in ends if e['kind'] == 'action_end')
    assert th['thread_cpu_ns'] > 0
    assert set(th['rusage']) == {'utime_us', 'stime_us', 'minflt', 'majflt', 'nvcsw', 'nivcsw'}
    if 'hw' in th:                    # perf available on this node
        assert th['hw']['cycles'] > 0 and th['hw']['instructions'] > 0
