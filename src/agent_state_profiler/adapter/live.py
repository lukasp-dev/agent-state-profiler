"""Feed the adapter in real time from a profiled run.

One adapter must see every process (runner, memory server, env server), or the graph splits
where a state crosses a process (a chunk the runner sends, the memories the server derives
from it, the memory context that comes back). So the adapter runs once, in daemon.py, and
each process forwards its events the moment they happen:

    trace.event(...) --listener--> unix datagram socket --> daemon: apply(adapter, record)

Enable with ASP_ADAPTER_SOCKET=<path> (lib.sh starts the daemon and sets it). Forwarding is
one sendto() per event, no reply awaited; if the daemon is gone or its buffer full, the event
is dropped and counted, and the agent never blocks. Events carry only ids, kinds, sizes and
times. For the daemon's run-time labeler a 'state_text' message says where a state's text
was written (state_content-<pid>.jsonl, byte offset and length); the text is read from there.

apply() is the single event -> Adapter mapping; replay.py uses it on a finished trace, so
replay and live run the same code.
"""
import json
import os
import socket
import threading

FORWARD = ('action_start', 'action_end', 'action_error', 'state_access', 'state_derive',
           'episode_end', 'episode_error', 'session_end')
_sock, _path, _dropped, _sent, _text_sent = None, None, 0, 0, 0
_lock = threading.Lock()


def _listener(rec):
    global _dropped, _sent
    if rec.get('kind') not in FORWARD:
        return
    msg = json.dumps(slim(rec), separators=(',', ':'), default=str).encode()
    try:
        _sock.sendto(msg, _path)
        _sent += 1
    except OSError:
        _dropped += 1


def slim(rec):
    """Only what the adapter uses (drops args, results, previews)."""
    k = rec['kind']
    out = dict(kind=k, t=rec.get('mono_ns'), pid=rec.get('pid'), session=rec.get('session_id'))
    if k == 'action_start':
        out.update(a=rec.get('action_id'), op=rec.get('operation'),
                   parent=rec.get('parent_action_id') or rec.get('remote_parent_action_id'),
                   task=(rec.get('context') or {}).get('episode_step'))
    elif k in ('action_end', 'action_error'):
        res = rec.get('result') if isinstance(rec.get('result'), dict) else {}
        usage = res.get('usage') if isinstance(res.get('usage'), dict) else {}
        out.update(a=rec.get('action_id'), tokens=usage.get('total_tokens'))
    elif k == 'state_access':
        out.update(a=rec.get('action_id'), h=rec.get('state_id'), acc=rec.get('access'),
                   obj=rec.get('object'), size=(rec.get('size') or {}).get('bytes'),
                   phase=rec.get('phase') or 'completed', pat=rec.get('pattern'))
    elif k == 'state_derive':
        out.update(h=rec.get('state_id'), src=rec.get('sources'), rel=rec.get('relation'))
    elif k in ('episode_end', 'episode_error'):
        out.update(task=rec.get('step'))
    return out


def send_text_ref(state_id, obj, path, offset, length):
    """Where a state's text is (its state_content record) for the daemon's run-time labeler.
    A small message on the same socket; the daemon reads the text from the file, so a large
    text never fills the socket buffer that carries the graph events."""
    global _dropped, _text_sent
    if _sock is None:
        return
    import time
    msg = json.dumps(dict(kind='state_text', t=time.monotonic_ns(), pid=os.getpid(), h=state_id, obj=obj,
                          file=path, off=offset, len=length), separators=(',', ':')).encode()
    try:
        _sock.sendto(msg, _path)
        _text_sent += 1
    except OSError:
        _dropped += 1


def install(path=None):
    """Forward this process's trace events to the adapter daemon."""
    global _sock, _path
    path = path or os.environ.get('ASP_ADAPTER_SOCKET')
    if not path or _sock is not None:
        return False
    from agent_state_profiler.tracing import trace
    _sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    _sock.setblocking(False)
    _path = path
    trace.add_listener(_listener)
    return True


def stats():
    return dict(sent=_sent, text_sent=_text_sent, dropped=_dropped)


# trace.SESSION when a process has no ASP_SESSION_ID (the memory and env servers serve many
# sessions): not a session, so the action takes its parent's (remote parent included)
UNSET_SESSION = 'session'


def apply(adapter, m, external=frozenset()):
    """One slimmed event -> Adapter calls."""
    k, t = m['kind'], m.get('t')
    if k == 'action_start':
        session = m.get('session')
        adapter.begin_action(m['a'], m.get('op') or 'unknown',
                             agent_id=None if session in (None, '', UNSET_SESSION) else session,
                             task_id=m.get('task'), parent=m.get('parent'), t=t)
    elif k in ('action_end', 'action_error'):
        adapter.end_action(m['a'], 'error' if k == 'action_error' else 'ok', t=t, tokens=m.get('tokens'))
    elif k == 'state_access':
        obj = m.get('obj')
        adapter.access(m['a'], m['h'], m['acc'], kind=obj, size=m.get('size'), t=t,
                       phase=m.get('phase') or 'completed', pattern=m.get('pat'),
                       location='external' if obj in external else 'internal')
    elif k == 'state_derive':
        adapter.derive(m['h'], m.get('src') or [], m.get('rel'), t=t)
    elif k in ('episode_end', 'episode_error'):
        adapter.end_task(m.get('task'), t=t)
