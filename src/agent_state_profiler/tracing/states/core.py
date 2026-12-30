"""Recording state accesses: the state_access / state_derive events and the content file.

Used by the `around` hooks in memory.py, runner.py and environment.py of this package (all
reached through tracing/state_access.py), inside the traced process where the access happens:

    emit('CREATE', 'mem0:memory:4f2c...', 'mem0.memory', 'mem0', 'qdrant + sqlite history',
         text_size(text), text=text)
    derive('mem0:memory:4f2c...', 'chunk:<md5>', 'EXTRACTED_FROM')

The full text given to emit(text=...) goes to state_content-<pid>.jsonl (once per state and
text version) for the taxonomy labelers, never into the trace.
"""
import contextvars
import hashlib
import json
import os
import threading

from agent_state_profiler.paths import out_dir
from agent_state_profiler.tracing.action_context import current_action
from agent_state_profiler.tracing.events import event
from agent_state_profiler.tracing.trace import chain_arounds

PREVIEW = 80                     # characters of a state's text kept in the trace as `preview`
CONTENT = os.environ.get('ASP_STATE_CONTENT', '1') == '1'

_content_lock = threading.Lock()
_content_seen = set()            # (state_id, text md5) already in the content file
_text_seen = set()               # md5 of prompt messages already in the content file

# The input piece the memory server is writing right now (set around add_chunk): the source
# of whatever a backend derives from it.
INPUT_PIECE = contextvars.ContextVar('asp_state_source', default=None)


def md5(text):
    return hashlib.md5(text.encode('utf-8', 'replace')).hexdigest()


def chunk_id(text):
    """State id of a memory chunk: by content, so it is the same in every process."""
    return f'chunk:{md5(text)}'


def text_size(text, tokens=None):
    size = {'bytes': len(text.encode('utf-8', 'replace')) if isinstance(text, str) else None}
    if tokens is not None:
        size['tokens'] = tokens
    return size


def message_text(message):
    """Text of one chat message (content parts joined), '' if it has none."""
    content = message.get('content') if isinstance(message, dict) else None
    if isinstance(content, list):     # content parts
        content = '\n'.join(part.get('text', '') for part in content if isinstance(part, dict))
    return content if isinstance(content, str) else ''


def emit(access, state_id, obj, backend, location, size=None, action_id=None, native_type=None,
         text=None, **meta):
    """One state_access event; text (if given, and not a DELETE) goes to the content file."""
    event('state_access', action_id=action_id or current_action(), access=access, state_id=state_id,
          object=obj, backend=backend, location=location, native_type=native_type, size=size or {}, **meta)
    if text is not None and access != 'DELETE':
        content(state_id, obj, text)


def derive(state_id, sources, relation, action_id=None):
    """One state_derive event: state_id was made from sources (one id or several)."""
    if not isinstance(sources, (list, tuple, set)):
        sources = [sources]
    sources = [source for source in sources if source]
    if sources:
        event('state_derive', state_id=state_id, sources=sorted(sources), relation=relation,
              action_id=action_id or current_action())


def _content_path():
    return out_dir() / f'state_content-{os.getpid()}.jsonl'


def _first_time(key):
    """True the first time key is seen (the caller holds _content_lock)."""
    if key in _content_seen:
        return False
    _content_seen.add(key)
    return True


def content(state_id, obj, text):
    """Full text for the labeler, once per (state, version), outside the trace. The live
    adapter gets a pointer to the record (file, byte offset, length), never the text itself."""
    if not CONTENT or not isinstance(text, str):
        return
    version = md5(text)
    with _content_lock:
        if not _first_time((state_id, version)):
            return
        path = _content_path()
        record = {'state_id': state_id, 'object': obj, 'version': version, 'text': text}
        line = (json.dumps(record, ensure_ascii=False) + '\n').encode()
        with path.open('ab') as f:
            offset = f.tell()
            f.write(line)
    try:        # the adapter daemon labels it while the run goes (taxonomy/runtime_labeler.py)
        from agent_state_profiler.adapter import live
        live.send_text_ref(state_id, obj, str(path), offset, len(line))
    except Exception:
        pass


def content_messages(state_id, obj, messages):
    """A prompt's text for the labeler: each distinct message once ({"text_md5", "text"}),
    and the prompt as its list of [role, text_md5] parts. A long-context prompt repeats the
    earlier turns, so storing it whole would grow quadratically."""
    if not CONTENT:
        return
    parts, texts = [], []
    for message in messages:
        text = message_text(message)
        text_md5 = md5(text)
        parts.append([message.get('role') if isinstance(message, dict) else None, text_md5])
        texts.append((text_md5, text))
    version = md5(json.dumps(parts))
    with _content_lock:
        if not _first_time((state_id, version)):
            return
        with _content_path().open('a') as f:
            for text_md5, text in texts:
                if text_md5 not in _text_seen:
                    _text_seen.add(text_md5)
                    f.write(json.dumps({'text_md5': text_md5, 'text': text}, ensure_ascii=False) + '\n')
            f.write(json.dumps({'state_id': state_id, 'object': obj, 'version': version, 'parts': parts}) + '\n')


def combine(*arounds):
    """Several around hooks on one method (errors of their finish go to state_trace_errors)."""
    return chain_arounds(arounds, error_key='state_trace_errors')


# States whose first sighting decides CREATE vs. UPDATE / READ (environment and MemoRAG
# states, which have no creation call of their own).
_seen_lock = threading.Lock()
_seen_states = set()


def first_seen(state_id):
    """True the first time state_id is passed here in this process."""
    with _seen_lock:
        new = state_id not in _seen_states
        _seen_states.add(state_id)
    return new
