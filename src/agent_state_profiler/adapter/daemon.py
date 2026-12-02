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

Run-time taxonomy states: kinds fixed by definition in configs/taxonomy/kind_taxonomy_states.json get their taxonomy state at
creation. Kinds labeled by content (by_content) are labeled while the run goes by
taxonomy.runtime_labeler.RuntimeLabeler on its own LLM server (ASP_LABELER_BASE_URL / ASP_LABELER_MODEL;
lib.sh start_labeler puts one on a separate GPU). Processes send where each state's text
was written (live.send_text_ref); the labeler labels its segments in background threads and
the descriptor is updated when the label arrives (Adapter.set_taxonomy_state), unless the state is no
longer in use; containers (composite kinds) still to be used take the mix of what they
contain. Until then the state is Unknown. Without a labeler server, by_content states stay
Unknown. Writes adapter_labels.jsonl / adapter_taxonomy_states.jsonl (runtime_labeler.py) and, in
adapter_stats.json, the labeler's stats and label_timing: whether each label arrived before
the state's first use.
"""
import argparse
import json
import os
import signal
import socket
import time
from collections import Counter
from pathlib import Path

from agent_state_profiler.adapter import hints as H
from agent_state_profiler.adapter.backend import LogBackend, ShmBackend
from agent_state_profiler.adapter.core import Adapter
from agent_state_profiler.adapter.live import apply
from agent_state_profiler.paths import REPO_ROOT

TAXONOMY_STATES = REPO_ROOT / 'configs' / 'taxonomy' / 'kind_taxonomy_states.json'


def by_content_kinds(path=TAXONOMY_STATES):
    d = json.loads(Path(path).read_text()) if Path(path).exists() else {}
    return {o for o, c in d.get('objects', {}).items() if c == 'by_content'}


def composite_kinds(path=TAXONOMY_STATES):
    d = json.loads(Path(path).read_text()) if Path(path).exists() else {}
    return {o for o, c in d.get('objects', {}).items() if c == 'composite'}


def read_text_ref(m):
    """The text of a state_text message: its state_content record (file, offset, length)."""
    with open(m['file'], 'rb') as f:
        f.seek(m['off'])
        return json.loads(f.read(m['len'])).get('text') or ''


def fixed_taxonomy_states(path=TAXONOMY_STATES):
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
    ap.add_argument('--labeler', choices=['llm', 'off'], default=os.environ.get('ASP_LABELER', 'llm'))
    # The labeler needs its own server: on the agent's server its calls would share the GPU
    # and the vLLM queue with the agent and change what is being measured. Only with
    # ASP_LABELER_SHARED=1 does it fall back to the run's server (OPENAI_BASE_URL).
    ap.add_argument('--llm-url', default=os.environ.get('ASP_LABELER_BASE_URL') or (
        os.environ.get('OPENAI_BASE_URL') if os.environ.get('ASP_LABELER_SHARED') == '1' else None))
    ap.add_argument('--llm-model', default=os.environ.get('ASP_LABELER_MODEL') or (
        os.environ.get('ASP_LLM_NAME') if os.environ.get('ASP_LABELER_SHARED') == '1' else None))
    a = ap.parse_args()
    layout = H.LAYOUTS[a.layout]
    a.out.mkdir(parents=True, exist_ok=True)
    backend = (LogBackend(a.out / 'adapter_requests.jsonl', layout) if a.backend == 'log'
               else ShmBackend(a.shm_root or f'/dev/shm/asp-states-{os.getpid()}', layout))
    fixed, external = fixed_taxonomy_states()
    adapter = Adapter(backend, H.RulesPolicy(), layout, composite=composite_kinds(),
                      taxonomy_at_creation=lambda h, kind: (fixed[kind], False) if kind in fixed else None)
    labeler, by_content = None, by_content_kinds()
    if a.labeler == 'llm' and a.llm_url and a.llm_model:
        from agent_state_profiler.taxonomy.runtime_labeler import RuntimeLabeler
        oss = 'gpt-oss' in a.llm_model      # reasons first: same settings as the offline labeler (run_label.sh)
        labeler = RuntimeLabeler(a.llm_url, a.llm_model, out=a.out, reasoning_effort='low' if oss else None,
                            max_tokens=4000 if oss else 300)
        print(f'adapter daemon: run-time labeler {a.llm_model} at {a.llm_url}, prompt {labeler.sha}, '
              f'snapshot {labeler.snapshot} ({labeler.st["snapshot_labels"]} labels)', flush=True)
    elif a.labeler == 'llm':
        print('adapter daemon: no labeler server (ASP_LABELER_BASE_URL / ASP_LABELER_MODEL); '
              'by_content states stay Unknown', flush=True)

    def drain():
        if labeler is None:
            return
        for r in labeler.results():
            try:
                adapter.set_taxonomy_state(r['handle'], r['taxonomy_state'], r['volatile'], r['mixed'], t=r['t_label'],
                                  info=dict(delay_ms=round((r['t_label'] - r['t_submit']) / 1e6, 1),
                                            segments=r['segments'], unknown_bytes=r['unknown_bytes']))
            except Exception as e:      # noqa: BLE001
                adapter._depth = 0      # the failed call never reached its _tick
                print(f'adapter: set_taxonomy_state failed {r.get("handle")}: {e!r}', flush=True)

    try:
        os.unlink(a.socket)
    except FileNotFoundError:
        pass
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
    sock.bind(a.socket)
    sock.settimeout(0.05)              # also how often labeler results are picked up
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    print(f'adapter daemon: {a.socket} -> {a.backend} backend, {H.bits(layout)}-bit descriptors', flush=True)

    lag, n, bad, sessions, texts, text_bad = [], 0, 0, set(), 0, 0
    while not stop:
        drain()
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
        if m.get('kind') == 'state_text':
            texts += 1
            if labeler is not None and m.get('obj') in by_content:
                try:
                    labeler.submit(m['h'], m['obj'], read_text_ref(m), m.get('t'))
                except Exception as e:  # noqa: BLE001
                    text_bad += 1
                    if text_bad <= 5:
                        print(f'adapter: label submit failed: {e!r}', flush=True)
            continue
        n += 1
        if m.get('t'):
            lag.append(time.monotonic_ns() - m['t'])
        if m.get('session') not in (None, '', 'session'):
            sessions.add(m.get('session'))
        try:
            apply(adapter, m, external)
        except Exception as e:           # never let one bad event stop the graph
            adapter._depth = 0           # the failed call never reached its _tick
            bad += 1
            if bad <= 5:
                print(f'adapter: event failed {m.get("kind")}: {e!r}', flush=True)
    if labeler is not None:                 # labels still in flight: give them a moment
        deadline = time.monotonic() + float(os.environ.get('ASP_LABELER_DRAIN_S', '30'))
        while time.monotonic() < deadline and labeler.busy():
            drain()
            time.sleep(0.2)
        drain()
    sock.close()
    try:
        os.unlink(a.socket)
    except FileNotFoundError:
        pass
    stats = adapter.close()
    lag.sort()
    stats.update(received=n, failed=bad, texts=texts, texts_failed=text_bad, sessions=sorted(map(str, sessions)),
                 runtime_labeler=labeler.stats() if labeler else None,
                 label_timing=adapter.label_timing(by_content) if labeler else None,
                 taxonomy_states_at_end=dict(Counter(o.hints.taxonomy_state for o in adapter.states.values())),
                 lag_ms=dict(p50=lag[len(lag) // 2] / 1e6, p99=lag[int(len(lag) * .99)] / 1e6,
                             max=lag[-1] / 1e6) if lag else None)
    (a.out / 'adapter_graph.json').write_text(json.dumps(adapter.graph(), default=str))
    (a.out / 'adapter_stats.json').write_text(json.dumps(stats, indent=2, default=str))
    print('adapter daemon:', json.dumps(stats, default=str), flush=True)


if __name__ == '__main__':
    main()
