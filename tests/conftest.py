"""Shared test helpers.

run_traced: run a Python snippet in a fresh process with tracing on (ASP_OUT=tmp_path, the
adapter socket off) and return its trace events in CLOCK_MONOTONIC order. A fresh process
because the tracing hooks are installed at import and write to ASP_OUT.

    def test_x(run_traced):
        events = run_traced(SCRIPT, ASP_SESSION_ID='s1')
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = str(Path(__file__).resolve().parents[1] / 'src')


def trace_events(out_dir):
    """Every record of out_dir/trace-*.jsonl, sorted by mono_ns."""
    records = [json.loads(line) for f in Path(out_dir).glob('trace-*.jsonl') for line in f.open()]
    return sorted(records, key=lambda r: r.get('mono_ns', 0))


@pytest.fixture
def run_traced(tmp_path):
    def run(script, **extra_env):
        env = dict(os.environ, ASP_OUT=str(tmp_path), PYTHONPATH=SRC, **extra_env)
        env.pop('ASP_ADAPTER_SOCKET', None)
        subprocess.run([sys.executable, '-c', script], check=True, env=env, cwd=tmp_path)
        return trace_events(tmp_path)
    return run
