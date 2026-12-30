"""Write trace events: one JSON line per event into $ASP_OUT/trace-<pid>.jsonl.

Runs inside every traced process (agent runner, memory server, env server, WebShop), which
imports it through trace.py. Every record has the same header fields, then the event's own:

    event('episode_start', step=1)
    -> {"kind": "episode_start", "time_ns": ..., "mono_ns": ..., "pid": 4242,
        "thread_id": ..., "session_id": "shopping-mem0", "step": 1}

  time_ns  wall clock (comparable across hosts)
  mono_ns  CLOCK_MONOTONIC, the clock nsys and the resource sampler use: compare intervals
           and align with other sources on this one

Each event is also handed to progress.log (monitor/progress.py) and to every listener
registered with add_listener (the live adapter, adapter/live.py).

The profiler's own writes are watched too: a trace write or a log record that blocks for
ASP_SLOW_WRITE_MS (50) or more becomes a trace_write_slow / log_write_slow event.
"""
import functools
import json
import logging
import os
import threading
import time

from agent_state_profiler.monitor import progress
from agent_state_profiler.paths import out_dir

OUT = out_dir()
SESSION = os.environ.get('ASP_SESSION_ID', 'session')
SLOW_WRITE_NS = int(float(os.environ.get('ASP_SLOW_WRITE_MS', '50')) * 1e6)

_write_lock = threading.Lock()
_listeners = []


def safe(value):
    """A JSON-serializable copy of value (pydantic models dumped, anything else repr'd)."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(item) for item in value]
    if hasattr(value, 'model_dump'):
        return safe(value.model_dump())
    return repr(value)


def add_listener(fn):
    """fn(record) is called for every event, after it is written (adapter/live.py)."""
    _listeners.append(fn)


def _header(kind):
    return {'kind': kind, 'time_ns': time.time_ns(), 'mono_ns': time.monotonic_ns(),
            'pid': os.getpid(), 'thread_id': threading.get_ident(), 'session_id': SESSION}


def _trace_path():
    return OUT / f'trace-{os.getpid()}.jsonl'


def event(kind, **data):
    """Append one event to this process's trace file and pass it on."""
    record = {**_header(kind), **safe(data)}
    line = json.dumps(record, ensure_ascii=False) + '\n'
    with _write_lock:
        started = time.monotonic_ns()
        with _trace_path().open('a') as f:
            f.write(line)
        took = time.monotonic_ns() - started
        if took >= SLOW_WRITE_NS:
            _record_slow_trace_write(started, took, len(line))
    progress.on_event(record)
    for listener in _listeners:
        try:
            listener(record)
        except Exception:
            pass


def _record_slow_trace_write(started, took, line_bytes):
    """The profiler's own write blocked this process (filesystem stall): record it."""
    slow = {**_header('trace_write_slow'), 'start_mono_ns': started, 'duration_ns': took,
            'bytes': line_bytes, 'path': str(OUT)}
    with _trace_path().open('a') as f:
        f.write(json.dumps(slow) + '\n')


def watch_log_writes():
    """Log records go to files the job redirects (memory-server.log, runner.log): a record
    whose write blocks for SLOW_WRITE_NS or more becomes a log_write_slow event."""
    original_emit = logging.StreamHandler.emit
    if getattr(original_emit, '_asp', False):
        return

    @functools.wraps(original_emit)
    def emit(self, record):
        started = time.monotonic_ns()
        try:
            return original_emit(self, record)
        finally:
            took = time.monotonic_ns() - started
            if took >= SLOW_WRITE_NS:
                stream_name = getattr(getattr(self, 'stream', None), 'name', None)
                try:
                    event('log_write_slow', start_mono_ns=started, duration_ns=took,
                          logger=record.name, stream=stream_name)
                except Exception:
                    pass
    emit._asp = True
    logging.StreamHandler.emit = emit
