"""The adapter as one process: receives every process's events live and keeps the OS informed.

    python -m agent_state_profiler.adapter.daemon --socket /tmp/asp-adapter.sock --out RUN_DIR \
        [--backend log|shm] [--layout full|pte3]

lib.sh starts it for a run (start_adapter); processes forward their events with live.py
(ASP_ADAPTER_SOCKET). Each event updates the graph at once and any changed hint word goes to
the backend at once. On SIGTERM / SIGINT it writes:
    adapter_graph.json     the graph as the adapter built it live (states with their hints)
    adapter_stats.json     events, requests, hint updates, adapter time per event, and the
                           lag from an event to its processing (real-time check)
    adapter_requests.jsonl (log backend) the request stream as it was sent

Run-time taxonomy states: kinds fixed by definition in configs/taxonomy/kind_taxonomy_states.json
get their taxonomy state at creation. Kinds labeled by content (by_content) are labeled while
the run goes by taxonomy.runtime_labeler.RuntimeLabeler on its own LLM server
(ASP_LABELER_BASE_URL / ASP_LABELER_MODEL; lib.sh start_labeler puts one on a separate GPU).
Processes send where each state's text was written (live.send_text_ref); the labeler labels
its segments in background threads and the hint word is updated when the label arrives
(Adapter.set_taxonomy_state), unless the state is no longer in use; containers (composite
kinds) still to be used take the mix of what they contain. Until then the state is Unknown.
Without a labeler server, by_content states stay Unknown. Writes adapter_labels.jsonl /
adapter_taxonomy_states.jsonl (runtime_labeler.py) and, in adapter_stats.json, the labeler's
stats and label_timing: whether each label arrived before the state's first use.

Environment: ASP_LABELER (llm|off), ASP_LABELER_BASE_URL, ASP_LABELER_MODEL,
ASP_LABELER_SHARED=1 (fall back to OPENAI_BASE_URL / ASP_LLM_NAME), ASP_LABELER_DRAIN_S (30).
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
from agent_state_profiler.adapter.live import UNSET_SESSION, apply
from agent_state_profiler.paths import REPO_ROOT

# kind -> fixed taxonomy state, 'by_content' or 'composite'; and the external kinds
KIND_TAXONOMY_FILE = REPO_ROOT / 'configs' / 'taxonomy' / 'kind_taxonomy_states.json'
TAXONOMY_STATES = KIND_TAXONOMY_FILE            # older name of the same path
RECV_BUFFER_BYTES = 8 << 20
MAX_DATAGRAM_BYTES = 1 << 20
POLL_S = 0.05                     # socket timeout: also how often labeler results are picked up
DRAIN_POLL_S = 0.2
MAX_PRINTED_ERRORS = 5
NS_PER_MS = 1e6


# ---- configs/taxonomy/kind_taxonomy_states.json ------------------------------------------------
def _kind_config(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def by_content_kinds(path=KIND_TAXONOMY_FILE):
    """Kinds the run-time labeler labels by their text."""
    return {kind for kind, c in _kind_config(path).get('objects', {}).items() if c == 'by_content'}


def composite_kinds(path=KIND_TAXONOMY_FILE):
    """Kinds whose taxonomy state is the mix of the states they contain."""
    return {kind for kind, c in _kind_config(path).get('objects', {}).items() if c == 'composite'}


def fixed_taxonomy_states(path=KIND_TAXONOMY_FILE):
    """({kind: taxonomy state} for kinds fixed by definition, frozenset of external kinds)."""
    config = _kind_config(path)
    fixed = {kind: c for kind, c in config.get('objects', {}).items() if c not in ('by_content', 'composite')}
    return fixed, frozenset(config.get('external_objects', []))


def fixed_lookup(fixed):
    """Adapter.taxonomy_at_creation for kinds fixed by definition: (taxonomy state, not volatile)."""
    def taxonomy_at_creation(handle, kind):
        return (fixed[kind], False) if kind in fixed else None
    return taxonomy_at_creation


def read_text_ref(m):
    """The text of a state_text message: its state_content record (file, offset, length)."""
    with open(m['file'], 'rb') as f:
        f.seek(m['off'])
        return json.loads(f.read(m['len'])).get('text') or ''


# ---- setup ---------------------------------------------------------------------------------
def parse_args():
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
    shared = os.environ.get('ASP_LABELER_SHARED') == '1'
    ap.add_argument('--llm-url', default=os.environ.get('ASP_LABELER_BASE_URL') or (
        os.environ.get('OPENAI_BASE_URL') if shared else None))
    ap.add_argument('--llm-model', default=os.environ.get('ASP_LABELER_MODEL') or (
        os.environ.get('ASP_LLM_NAME') if shared else None))
    return ap.parse_args()


def make_backend(args, layout):
    if args.backend == 'log':
        return LogBackend(args.out / 'adapter_requests.jsonl', layout)
    return ShmBackend(args.shm_root or f'/dev/shm/asp-states-{os.getpid()}', layout)


def make_labeler(args):
    """The run-time labeler, or None (labeler off or no server configured)."""
    if args.labeler != 'llm':
        return None
    if not (args.llm_url and args.llm_model):
        print('adapter daemon: no labeler server (ASP_LABELER_BASE_URL / ASP_LABELER_MODEL); '
              'by_content states stay Unknown', flush=True)
        return None
    from agent_state_profiler.taxonomy.runtime_labeler import RuntimeLabeler
    oss = 'gpt-oss' in args.llm_model      # reasons first: same settings as the offline labeler (run/label.sh)
    labeler = RuntimeLabeler(args.llm_url, args.llm_model, out=args.out,
                             reasoning_effort='low' if oss else None, max_tokens=4000 if oss else 300)
    print(f'adapter daemon: run-time labeler {args.llm_model} at {args.llm_url}, prompt {labeler.sha}, '
          f'snapshot {labeler.snapshot} ({labeler.st["snapshot_labels"]} labels)', flush=True)
    return labeler


def open_socket(path):
    _unlink(path)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, RECV_BUFFER_BYTES)
    sock.bind(path)
    sock.settimeout(POLL_S)
    return sock


def _unlink(path):
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


# ---- the loop ------------------------------------------------------------------------------
def drain_labels(adapter, labeler):
    """Give the adapter every label the labeler finished since the last call."""
    if labeler is None:
        return
    for r in labeler.results():
        delay_ms = round((r['t_label'] - r['t_submit']) / NS_PER_MS, 1)
        info = dict(delay_ms=delay_ms, segments=r['segments'], unknown_bytes=r['unknown_bytes'])
        try:
            adapter.set_taxonomy_state(r['handle'], r['taxonomy_state'], r['volatile'], r['mixed'],
                                       t=r['t_label'], info=info)
        except Exception as e:      # noqa: BLE001
            adapter._depth = 0      # the failed call never reached its _tick
            print(f'adapter: set_taxonomy_state failed {r.get("handle")}: {e!r}', flush=True)


class Counts:
    """What the loop saw: events, failures, sessions, text references, event lag."""

    def __init__(self):
        self.received = 0
        self.failed = 0
        self.sessions = set()
        self.texts = 0
        self.texts_failed = 0
        self.lag_ns = []


def handle_text_ref(m, labeler, by_content, counts):
    """A state_text message: submit the state's text to the labeler if its kind is by_content."""
    counts.texts += 1
    if labeler is None or m.get('obj') not in by_content:
        return
    try:
        labeler.submit(m['h'], m['obj'], read_text_ref(m), m.get('t'))
    except Exception as e:  # noqa: BLE001
        counts.texts_failed += 1
        if counts.texts_failed <= MAX_PRINTED_ERRORS:
            print(f'adapter: label submit failed: {e!r}', flush=True)


def handle_event(m, adapter, external, counts):
    """A trace event: apply it to the adapter; never let one bad event stop the graph."""
    counts.received += 1
    if m.get('t'):
        counts.lag_ns.append(time.monotonic_ns() - m['t'])
    if m.get('session') not in (None, '', UNSET_SESSION):
        counts.sessions.add(m.get('session'))
    try:
        apply(adapter, m, external)
    except Exception as e:
        adapter._depth = 0           # the failed call never reached its _tick
        counts.failed += 1
        if counts.failed <= MAX_PRINTED_ERRORS:
            print(f'adapter: event failed {m.get("kind")}: {e!r}', flush=True)


def serve(sock, adapter, labeler, by_content, external, stop):
    """Receive until SIGTERM / SIGINT (stop becomes non-empty) or the socket fails."""
    counts = Counts()
    while not stop:
        drain_labels(adapter, labeler)
        try:
            data = sock.recv(MAX_DATAGRAM_BYTES)
        except socket.timeout:
            continue
        except OSError:
            break
        try:
            m = json.loads(data)
        except ValueError:
            counts.failed += 1
            continue
        if m.get('kind') == 'state_text':
            handle_text_ref(m, labeler, by_content, counts)
        else:
            handle_event(m, adapter, external, counts)
    return counts


def wait_for_labels(adapter, labeler):
    """Labels still in flight at the end: give them up to ASP_LABELER_DRAIN_S seconds."""
    if labeler is None:
        return
    deadline = time.monotonic() + float(os.environ.get('ASP_LABELER_DRAIN_S', '30'))
    while time.monotonic() < deadline and labeler.busy():
        drain_labels(adapter, labeler)
        time.sleep(DRAIN_POLL_S)
    drain_labels(adapter, labeler)


def lag_summary(lag_ns):
    if not lag_ns:
        return None
    lag = sorted(lag_ns)
    return dict(p50=lag[len(lag) // 2] / NS_PER_MS, p99=lag[int(len(lag) * .99)] / NS_PER_MS,
                max=lag[-1] / NS_PER_MS)


def main():
    args = parse_args()
    layout = H.LAYOUTS[args.layout]
    args.out.mkdir(parents=True, exist_ok=True)
    backend = make_backend(args, layout)
    fixed, external = fixed_taxonomy_states()
    adapter = Adapter(backend, H.RulesPolicy(), layout, composite=composite_kinds(),
                      taxonomy_at_creation=fixed_lookup(fixed))
    by_content = by_content_kinds()
    labeler = make_labeler(args)

    sock = open_socket(args.socket)
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    print(f'adapter daemon: {args.socket} -> {args.backend} backend, {H.bits(layout)}-bit hint words', flush=True)

    counts = serve(sock, adapter, labeler, by_content, external, stop)
    wait_for_labels(adapter, labeler)
    sock.close()
    _unlink(args.socket)

    stats = adapter.close()
    stats.update(received=counts.received, failed=counts.failed, texts=counts.texts,
                 texts_failed=counts.texts_failed, sessions=sorted(map(str, counts.sessions)),
                 runtime_labeler=labeler.stats() if labeler else None,
                 label_timing=adapter.label_timing(by_content) if labeler else None,
                 taxonomy_states_at_end=dict(Counter(o.hints.taxonomy_state for o in adapter.states.values())),
                 lag_ms=lag_summary(counts.lag_ns))
    (args.out / 'adapter_graph.json').write_text(json.dumps(adapter.graph(), default=str))
    (args.out / 'adapter_stats.json').write_text(json.dumps(stats, indent=2, default=str))
    print('adapter daemon:', json.dumps(stats, default=str), flush=True)


if __name__ == '__main__':
    main()
