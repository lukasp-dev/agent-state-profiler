"""The adapter as one process: receives every process's events live and keeps the OS informed.

    python -m agent_state_profiler.adapter.daemon --socket /tmp/asp-adapter.sock --out RUN_DIR \
        [--backend log|shm] [--layout full|pte3]

Processes forward their events with live.py (ASP_ADAPTER_SOCKET). Each event updates the
graph at once and any changed hint descriptor goes to the backend at once. On SIGTERM /
SIGINT it writes:
    adapter_graph.json     the graph as the adapter built it live (states with their hints)
    adapter_stats.json     events, requests, hint updates, adapter time per event, and the
                           lag from an event to its processing (real-time check)
    adapter_requests.jsonl (log backend) the request stream as it was sent

Run-time classes: kinds fixed by definition in configs/state_classes.json; other states are
Unknown until a run-time classifier exists (labels come offline today), so class-driven
hints fall back to kind rules.
"""
import argparse
import json
import os
import signal
import socket
import time
from pathlib import Path

from agent_state_profiler.adapter import hints as H
from agent_state_profiler.adapter.backend import LogBackend, ShmBackend
from agent_state_profiler.adapter.core import Adapter
from agent_state_profiler.adapter.live import apply

CLASSES = Path(__file__).resolve().parents[3] / 'configs' / 'state_classes.json'


def fixed_classes(path=CLASSES):
    d = json.loads(Path(path).read_text()) if Path(path).exists() else {}
    fixed = {o: c for o, c in d.get('objects', {}).items() if c not in ('by_content', 'composite')}
    return fixed, frozenset(d.get('external_objects', []))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--socket', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--backend', choices=['log', 'shm'], default='log')
    ap.add_argument('--layout', choices=list(H.LAYOUTS), default='full')
    ap.add_argument('--shm-root', default=None)
    a = ap.parse_args()
    layout = H.LAYOUTS[a.layout]
    a.out.mkdir(parents=True, exist_ok=True)
    backend = (LogBackend(a.out / 'adapter_requests.jsonl', layout) if a.backend == 'log'
               else ShmBackend(a.shm_root or f'/dev/shm/asp-states-{os.getpid()}', layout))
    fixed, external = fixed_classes()
    adapter = Adapter(backend, H.RulesPolicy(), layout,
                      classify=lambda h, kind: (fixed[kind], False) if kind in fixed else None)

    try:
        os.unlink(a.socket)
    except FileNotFoundError:
        pass
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
    sock.bind(a.socket)
    sock.settimeout(0.5)
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    print(f'adapter daemon: {a.socket} -> {a.backend} backend, {H.bits(layout)}-bit descriptors', flush=True)

    lag, n, bad, sessions = [], 0, 0, set()
    while not stop:
        try:
            data = sock.recv(1 << 20)
        except socket.timeout:
            continue
        except OSError:
            break
        try:
            m = json.loads(data)
        except ValueError:
            bad += 1
            continue
        n += 1
        if m.get('t'):
            lag.append(time.monotonic_ns() - m['t'])
        sessions.add(m.get('session'))
        try:
            apply(adapter, m, external)
        except Exception as e:           # never let one bad event stop the graph
            bad += 1
            if bad <= 5:
                print(f'adapter: event failed {m.get("kind")}: {e!r}', flush=True)
    sock.close()
    try:
        os.unlink(a.socket)
    except FileNotFoundError:
        pass
    stats = adapter.close()
    lag.sort()
    stats.update(received=n, failed=bad, sessions=sorted(map(str, sessions)),
                 lag_ms=dict(p50=lag[len(lag) // 2] / 1e6, p99=lag[int(len(lag) * .99)] / 1e6,
                             max=lag[-1] / 1e6) if lag else None)
    (a.out / 'adapter_graph.json').write_text(json.dumps(adapter.graph(), default=str))
    (a.out / 'adapter_stats.json').write_text(json.dumps(stats, indent=2, default=str))
    print('adapter daemon:', json.dumps(stats, default=str), flush=True)


if __name__ == '__main__':
    main()
