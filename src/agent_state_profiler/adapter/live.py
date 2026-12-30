"""Feed the adapter in real time from a profiled run.

One adapter must see every process (runner, memory server, env server), or the graph splits
where a state crosses a process (a chunk the runner sends, the memories the server derives
from it, the memory context that comes back). So the adapter runs once, in daemon.py, and
each process forwards its events the moment they happen:

    trace.event(...) --listener--> unix datagram socket --> daemon: apply(adapter, record)

Enable with ASP_ADAPTER_SOCKET=<path> (lib.sh starts the daemon and sets it; tracing/trace.py
calls install() at import). Forwarding is one sendto() per event, no reply awaited; if the
daemon is gone or its buffer full, the event is dropped and counted, and the agent never
blocks. Events carry only ids, kinds, sizes and times. For the daemon's run-time labeler a
'state_text' message says where a state's text was written (state_content-<pid>.jsonl, byte
offset and length; sent by tracing/state_access.py through send_text_ref); the text is read
from there.

apply() is the single event -> Adapter mapping; replay.py uses it on a finished trace, so
replay and live run the same code:

    for record in trace_records:
        if record['kind'] in FORWARD:
            apply(adapter, slim(record), external_kinds)
"""
import json
import os
import socket
import time

# trace event kinds the adapter uses
FORWARD = ('action_start', 'action_end', 'action_error', 'state_access', 'state_derive',
           'episode_end', 'episode_error', 'session_end')
# trace.SESSION when a process has no ASP_SESSION_ID (the memory and env servers serve many
# sessions): not a session, so the action takes its parent's (remote parent included)
UNSET_SESSION = 'session'
COMPACT = (',', ':')                   # JSON separators: no spaces on the wire

_sock, _path, _dropped, _sent, _text_sent = None, None, 0, 0, 0


def _send(msg):
    """One datagram to the daemon; False if it could not be sent (the caller counts it)."""
    try:
        _sock.sendto(msg, _path)
        return True
    except OSError:
        return False


def _listener(rec):
    """Trace listener: forward one event the adapter uses."""
    global _dropped, _sent
    if rec.get('kind') not in FORWARD:
        return
    msg = json.dumps(slim(rec), separators=COMPACT, default=str).encode()
    if _send(msg):
        _sent += 1
    else:
        _dropped += 1


def slim(rec):
    """Only what the adapter uses (drops args, results, previews)."""
    kind = rec['kind']
    out = dict(kind=kind, t=rec.get('mono_ns'), pid=rec.get('pid'), session=rec.get('session_id'))
    if kind == 'action_start':
        out.update(a=rec.get('action_id'), op=rec.get('operation'),
                   parent=rec.get('parent_action_id') or rec.get('remote_parent_action_id'),
                   task=(rec.get('context') or {}).get('episode_step'))
    elif kind in ('action_end', 'action_error'):
        out.update(a=rec.get('action_id'), tokens=_total_tokens(rec))
    elif kind == 'state_access':
        out.update(a=rec.get('action_id'), h=rec.get('state_id'), acc=rec.get('access'),
                   obj=rec.get('object'), size=(rec.get('size') or {}).get('bytes'),
                   phase=rec.get('phase') or 'completed', pat=rec.get('pattern'))
    elif kind == 'state_derive':
        out.update(h=rec.get('state_id'), src=rec.get('sources'), rel=rec.get('relation'))
    elif kind in ('episode_end', 'episode_error'):
        out.update(task=rec.get('step'))
    return out


def _total_tokens(rec):
    """result.usage.total_tokens of an action_end record, if it has one."""
    result = rec.get('result') if isinstance(rec.get('result'), dict) else {}
    usage = result.get('usage') if isinstance(result.get('usage'), dict) else {}
    return usage.get('total_tokens')


def send_text_ref(state_id, obj, path, offset, length):
    """Where a state's text is (its state_content record) for the daemon's run-time labeler.
    A small message on the same socket; the daemon reads the text from the file, so a large
    text never fills the socket buffer that carries the graph events."""
    global _dropped, _text_sent
    if _sock is None:
        return
    msg = json.dumps(dict(kind='state_text', t=time.monotonic_ns(), pid=os.getpid(), h=state_id, obj=obj,
                          file=path, off=offset, len=length), separators=COMPACT).encode()
    if _send(msg):
        _text_sent += 1
    else:
        _dropped += 1


def install(path=None):
    """Forward this process's trace events to the adapter daemon (path or ASP_ADAPTER_SOCKET)."""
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


def apply(adapter, m, external=frozenset()):
    """One slimmed event -> Adapter calls. external: kinds that are the environment's own
    state (location 'external')."""
    kind, t = m['kind'], m.get('t')
    if kind == 'action_start':
        session = m.get('session')
        agent_id = None if session in (None, '', UNSET_SESSION) else session
        adapter.begin_action(m['a'], m.get('op') or 'unknown', agent_id=agent_id,
                             task_id=m.get('task'), parent=m.get('parent'), t=t)
    elif kind in ('action_end', 'action_error'):
        status = 'error' if kind == 'action_error' else 'ok'
        adapter.end_action(m['a'], status, t=t, tokens=m.get('tokens'))
    elif kind == 'state_access':
        obj = m.get('obj')
        adapter.access(m['a'], m['h'], m['acc'], kind=obj, size=m.get('size'), t=t,
                       phase=m.get('phase') or 'completed', pattern=m.get('pat'),
                       location='external' if obj in external else 'internal')
    elif kind == 'state_derive':
        adapter.derive(m['h'], m.get('src') or [], m.get('rel'), t=t)
    elif kind in ('episode_end', 'episode_error'):
        adapter.end_task(m.get('task'), t=t)
