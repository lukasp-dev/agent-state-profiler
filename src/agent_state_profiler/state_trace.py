"""State-access events: which logical state each action creates, reads, updates or deletes.

Emitted into the same trace-<pid>.jsonl as the action spans:

    {"kind": "state_access", "action_id": "A2_51", "access": "CREATE",
     "state_id": "letta:message:message-8f3a...", "object": "letta.in_context_message",
     "backend": "letta", "location": "letta db", "size": {"bytes": 1830, "tokens": 412}, ...}

  action_id  the innermost traced action (trace.current_action) when it happened
  access     CREATE | READ | UPDATE | DELETE. For a context window, DELETE means "evicted
             from the in-context set" (the record may still exist in recall storage).
  state_id   stable identity: the backend's own id where it has one (Mem0 memory id, Letta
             message / block / passage id), else a content hash (HippoRAG's own md5 ids,
             runner chunks).
  object     what kind of object it is; state_graph.py maps objects to the user's state
             classes (configs/state_classes.json). No class is assigned here.
  size       bytes of the text, and tokens where the backend counts them.
  location   where the state lives (process memory, SQLite, Qdrant, HippoRAG files, ...).
  native_type the backend's own category, kept as a signal only, never used as our class
             (Letta tier: in_context / core / archival; HippoRAG: chunk / entity / fact / graph;
             MIRIX: its memory table; Mem0: none).

`state_derive` events link a state to the states it was made from:

    {"kind": "state_derive", "state_id": "mem0:memory:...", "from": ["chunk:<md5>"],
     "relation": "EXTRACTED_FROM", "action_id": ...}

  relation   COPY_OF (same content, other store: HippoRAG chunk, Letta passage of a chunk),
             EXTRACTED_FROM (rewritten by an LLM or OpenIE: Mem0 facts, HippoRAG entities and
             facts), SUMMARY_OF (Letta summary of evicted messages), CONTAINS (a memory context
             or prompt built from other states; added by state_graph.py from the call tree).
  Chunks are identified by content (chunk:<md5>) in the runner and in the memory server, so a
  chunk the server passes on unsplit is one state across both processes; server-side pieces of
  a split chunk are linked to it by state_graph.py (SPLIT_OF).

Content for classification: with ASP_STATE_CONTENT=1 (default) the full text of every state
that needs a content label (chunks, Mem0 memories, Letta messages / blocks / passages,
HippoRAG entities / facts) goes to state_content-<pid>.jsonl, once per (state, text version);
the trace keeps only ids and sizes.

The agent's prompts (runner.llm_prompt) are stored as message parts (content_messages), each
distinct message once; completions as text.

Only identities and sizes are recorded, not contents, except a short `preview` (first 80
characters) to help classify objects whose kind alone is mixed (Mem0 records).

The around_* functions plug into trace.observe(..., around=...); memory_hooks.py and the
runners attach them. combine() chains several arounds on one method.
"""
import contextvars
import hashlib
import json
import os
import threading

from agent_state_profiler.paths import out_dir
from agent_state_profiler.trace import current_action, event

PREVIEW = 80
CONTENT = os.environ.get('ASP_STATE_CONTENT', '1') == '1'
_content_seen = set()
_content_lock = threading.Lock()
# input piece the memory server is currently writing (set around add_chunk)
_source = contextvars.ContextVar('asp_state_source', default=None)


def md5(text):
    return hashlib.md5(text.encode('utf-8', 'replace')).hexdigest()


def emit(access, state_id, obj, backend, location, size=None, action_id=None, native_type=None, text=None, **meta):
    event('state_access', action_id=action_id or current_action(), access=access, state_id=state_id,
          object=obj, backend=backend, location=location, native_type=native_type, size=size or {}, **meta)
    if text is not None and access != 'DELETE':
        content(state_id, obj, text)


def derive(state_id, sources, relation, action_id=None):
    sources = [x for x in (sources if isinstance(sources, (list, tuple, set)) else [sources]) if x]
    if sources:
        event('state_derive', state_id=state_id, sources=sorted(sources), relation=relation,
              action_id=action_id or current_action())


def content(state_id, obj, text):
    """Full text for the classifier, once per (state, version), outside the trace."""
    if not CONTENT or not isinstance(text, str):
        return
    key = (state_id, md5(text))
    with _content_lock:
        if key in _content_seen:
            return
        _content_seen.add(key)
        with (out_dir() / f'state_content-{os.getpid()}.jsonl').open('a') as f:
            f.write(json.dumps({'state_id': state_id, 'object': obj, 'version': key[1], 'text': text},
                               ensure_ascii=False) + '\n')


_text_seen = set()


def message_text(m):
    c = m.get('content') if isinstance(m, dict) else None
    if isinstance(c, list):     # content parts
        c = '\n'.join(x.get('text', '') for x in c if isinstance(x, dict))
    return c if isinstance(c, str) else ''


def content_messages(state_id, obj, msgs):
    """A prompt's text for the classifier: each distinct message once ({"text_md5", "text"}),
    and the prompt as its list of [role, text_md5] parts. A long-context prompt repeats the
    earlier turns, so storing it whole would grow quadratically."""
    if not CONTENT:
        return
    parts, new = [], []
    for m in msgs:
        t = message_text(m)
        h = md5(t)
        parts.append([m.get('role') if isinstance(m, dict) else None, h])
        new.append((h, t))
    key = (state_id, md5(json.dumps(parts)))
    with _content_lock:
        if key in _content_seen:
            return
        _content_seen.add(key)
        with (out_dir() / f'state_content-{os.getpid()}.jsonl').open('a') as f:
            for h, t in new:
                if h not in _text_seen:
                    _text_seen.add(h)
                    f.write(json.dumps({'text_md5': h, 'text': t}, ensure_ascii=False) + '\n')
            f.write(json.dumps({'state_id': state_id, 'object': obj, 'version': key[1], 'parts': parts}) + '\n')


def chunk_id(text):
    return f'chunk:{md5(text)}'


def text_size(text, tokens=None):
    s = {'bytes': len(text.encode('utf-8', 'replace')) if isinstance(text, str) else None}
    if tokens is not None:
        s['tokens'] = tokens
    return s


def combine(*arounds):
    arounds = [a for a in arounds if a]

    def around(self, args, kwargs):
        finishes = []
        for a in arounds:
            try:
                f = a(self, args, kwargs)
            except Exception:
                f = None
            if f:
                finishes.append(f)

        def finish(result):
            out = {}
            for f in finishes:
                try:
                    out.update(f(result) or {})
                except Exception as e:
                    out.setdefault('state_trace_errors', []).append(repr(e))
            return out
        return finish if finishes else None
    return around


# ------------------------------------------------------------- memory server, any backend
def around_add_chunk(self, args, kwargs):
    """The piece a backend is asked to store: read by the backend, source of what it derives."""
    piece = args[0] if args else kwargs.get('chunk', '')
    if not isinstance(piece, str):
        return None
    sid = chunk_id(piece)
    emit('READ', sid, 'memory.input_piece', type(self).__name__, 'memory server request', text_size(piece),
         text=piece)
    token = _source.set(sid)

    def finish(result):
        _source.reset(token)
        return {}
    return finish


# ------------------------------------------------------------------------- Mem0
MEM0_ACCESS = {'ADD': 'CREATE', 'UPDATE': 'UPDATE', 'DELETE': 'DELETE'}


def around_mem0_add(self, args, kwargs):
    aid = current_action()
    src = _source.get()

    def finish(result):
        for r in (result or {}).get('results', []) if isinstance(result, dict) else []:
            access = MEM0_ACCESS.get(r.get('event'))
            if not access or not r.get('id'):
                continue
            text = r.get('memory') or ''
            sid = f"mem0:memory:{r['id']}"
            emit(access, sid, 'mem0.memory', 'mem0', 'qdrant + sqlite history',
                 text_size(text), action_id=aid, preview=text[:PREVIEW], text=text,
                 previous_bytes=len(r.get('previous_memory') or '') if access == 'UPDATE' else None)
            if access in ('CREATE', 'UPDATE'):
                derive(sid, src, 'EXTRACTED_FROM', action_id=aid)
        return {}
    return finish


def around_mem0_search(self, args, kwargs):
    aid = current_action()

    def finish(result):
        rows = (result or {}).get('results', []) if isinstance(result, dict) else (result or [])
        for rank, r in enumerate(rows):
            if isinstance(r, dict) and r.get('id'):
                emit('READ', f"mem0:memory:{r['id']}", 'mem0.memory', 'mem0', 'qdrant',
                     text_size(r.get('memory') or ''), action_id=aid, rank=rank, score=r.get('score'))
        return {}
    return finish


# ------------------------------------------------------------------------ Letta
def _letta_msgs(agent):
    from letta.llm_api.helpers import get_token_counts_for_messages
    msgs = agent.agent_manager.get_in_context_messages(agent_id=agent.agent_state.id, actor=agent.user)
    counts = get_token_counts_for_messages(msgs)
    out = {}
    for i, (m, n) in enumerate(zip(msgs, counts)):
        d = m.to_openai_dict()
        content = d.get('content') if isinstance(d.get('content'), str) else json.dumps(d.get('content'))
        out[m.id] = dict(role=d.get('role'), tokens=n, bytes=len((content or '').encode()), position=i,
                         system=i == 0, text=content or '')
    return out


def _letta_blocks(agent):
    try:
        return {b.id: dict(label=b.label, value=b.value or '') for b in agent.agent_state.memory.blocks}
    except Exception:
        return {}


def _letta_context_diff(agent, before, after, blocks_before, aid, why):
    loc = 'letta db (in-context)'
    evicted = []
    for mid in before.keys() - after.keys():
        m = before[mid]
        evicted.append(f'letta:message:{mid}')
        emit('DELETE', f'letta:message:{mid}', 'letta.in_context_message', 'letta', loc,
             {'bytes': m['bytes'], 'tokens': m['tokens']}, action_id=aid, native_type='in_context',
             role=m['role'], reason=why)
    for mid in after.keys() - before.keys():
        m = after[mid]
        obj = 'letta.system_message' if m['system'] else 'letta.in_context_message'
        sid = f'letta:message:{mid}'
        emit('CREATE', sid, obj, 'letta', loc, {'bytes': m['bytes'], 'tokens': m['tokens']},
             action_id=aid, native_type='in_context', role=m['role'], text=m['text'])
        if why == 'summarized' and not m['system'] and evicted:
            derive(sid, evicted, 'SUMMARY_OF', action_id=aid)
    blocks_after = _letta_blocks(agent)
    for bid, b in blocks_after.items():
        old = blocks_before.get(bid)
        if old is None:
            emit('CREATE', f'letta:block:{bid}', f"letta.core_block.{b['label']}", 'letta', 'letta db (core memory)',
                 text_size(b['value']), action_id=aid, native_type='core', label=b['label'], text=b['value'])
        elif old['value'] != b['value']:
            emit('UPDATE', f'letta:block:{bid}', f"letta.core_block.{b['label']}", 'letta', 'letta db (core memory)',
                 text_size(b['value']), action_id=aid, native_type='core', label=b['label'],
                 previous_bytes=len(old['value'].encode()), text=b['value'])


def around_letta_step(self, args, kwargs):
    """One agent turn: the in-context messages and core blocks it reads, adds, evicts, edits."""
    aid = current_action()
    before, blocks = _letta_msgs(self), _letta_blocks(self)
    # every LLM round of the turn sends the whole in-context set and the core blocks
    for mid, m in before.items():
        obj = 'letta.system_message' if m['system'] else 'letta.in_context_message'
        emit('READ', f'letta:message:{mid}', obj, 'letta', 'letta db (in-context)',
             {'bytes': m['bytes'], 'tokens': m['tokens']}, action_id=aid, native_type='in_context',
             role=m['role'], text=m['text'])
    for bid, b in blocks.items():
        emit('READ', f'letta:block:{bid}', f"letta.core_block.{b['label']}", 'letta', 'letta db (core memory)',
             text_size(b['value']), action_id=aid, native_type='core', label=b['label'], text=b['value'])

    def finish(result):
        _letta_context_diff(self, before, _letta_msgs(self), blocks, aid, 'turn')
        return {}
    return finish


def around_letta_summarize(self, args, kwargs):
    """Summarization: evicted messages DELETE, summary message CREATE (inside this action)."""
    aid = current_action()
    before, blocks = _letta_msgs(self), _letta_blocks(self)

    def finish(result):
        _letta_context_diff(self, before, _letta_msgs(self), blocks, aid, 'summarized')
        return {}
    return finish


def around_letta_insert_passage(self, args, kwargs):
    aid = current_action()
    src = _source.get()

    def finish(result):
        for p in result or []:
            sid, text = f'letta:passage:{p.id}', p.text or ''
            emit('CREATE', sid, 'letta.archival_passage', 'letta', 'letta db (archival)',
                 text_size(text), action_id=aid, native_type='archival', preview=text[:PREVIEW])
            if src and chunk_id(text) == src:
                derive(sid, src, 'COPY_OF', action_id=aid)
            else:       # a part of the piece (Letta splits passages) or rewritten
                content(sid, 'letta.archival_passage', text)
                derive(sid, src, 'EXTRACTED_FROM', action_id=aid)
        return {}
    return finish


def around_letta_list_passages(self, args, kwargs):
    aid = current_action()

    def finish(result):
        for rank, p in enumerate(result or []):
            emit('READ', f'letta:passage:{p.id}', 'letta.archival_passage', 'letta', 'letta db (archival)',
                 text_size(getattr(p, 'text', '') or ''), action_id=aid, native_type='archival', rank=rank)
        return {}
    return finish


# --------------------------------------------------------------------- HippoRAG
HIPPO_STORES = (('chunk', 'hipporag.chunk'), ('entity', 'hipporag.entity'), ('fact', 'hipporag.fact'))


def _hippo_ids(h):
    out = {}
    for name, _ in HIPPO_STORES:
        store = getattr(h, f'{name}_embedding_store', None)
        try:
            out[name] = set(store.get_all_ids())
        except Exception:
            out[name] = set()
    return out


def around_hipporag_index(self, args, kwargs):
    """New chunks / entities / facts (with embeddings) and the graph growth of one index()."""
    aid = current_action()
    src = _source.get()
    before = _hippo_ids(self)
    g0 = (self.graph.vcount(), self.graph.ecount())

    def finish(result):
        after = _hippo_ids(self)
        for name, obj in HIPPO_STORES:
            store = getattr(self, f'{name}_embedding_store')
            dim = None
            try:
                dim = len(store.get_row(next(iter(after[name])))['embedding']) if after[name] else None
            except Exception:
                pass
            for hid in after[name] - before[name]:
                text = store.hash_id_to_text.get(hid, '') if hasattr(store, 'hash_id_to_text') else ''
                size = text_size(text)
                if dim:
                    size['embedding_dim'] = dim
                sid = f'hipporag:{hid}'
                emit('CREATE', sid, obj, 'hipporag', f'hipporag {name} store (parquet + memory)', size,
                     action_id=aid, native_type=name, preview=text[:PREVIEW] if name != 'chunk' else None,
                     text=text if name != 'chunk' else None)
                if name == 'chunk':
                    derive(sid, chunk_id(text), 'COPY_OF', action_id=aid)
                else:   # OpenIE output of this call's new chunks (one per add_chunk)
                    new_chunks = [f'hipporag:{c}' for c in after['chunk'] - before['chunk']]
                    derive(sid, new_chunks or src, 'EXTRACTED_FROM', action_id=aid)
        g1 = (self.graph.vcount(), self.graph.ecount())
        if g1 != g0:
            emit('UPDATE' if g0[0] else 'CREATE', 'hipporag:graph', 'hipporag.graph', 'hipporag', 'igraph (memory + pickle)',
                 {'nodes': g1[0], 'edges': g1[1]}, action_id=aid, native_type='graph',
                 nodes_added=g1[0] - g0[0], edges_added=g1[1] - g0[1])
        # the port re-indexes all chunks on every add_chunk: chunks given but already present are re-read
        docs = args[0] if args else kwargs.get('docs') or []
        known = before['chunk']
        if known:
            from hipporag.utils.misc_utils import compute_mdhash_id
            for d in docs:
                hid = compute_mdhash_id(d, prefix='chunk-')
                if hid in known:
                    emit('READ', f'hipporag:{hid}', 'hipporag.chunk', 'hipporag', 'hipporag chunk store', text_size(d),
                         action_id=aid, native_type='chunk', reason='re-index of existing chunk')
        return {}
    return finish


def around_hipporag_retrieve(self, args, kwargs):
    aid = current_action()

    def finish(result):
        sols = result[0] if isinstance(result, tuple) else result
        store = self.chunk_embedding_store
        for sol in sols or []:
            for rank, doc in enumerate(getattr(sol, 'docs', None) or []):
                hid = store.text_to_hash_id.get(doc) if hasattr(store, 'text_to_hash_id') else None
                emit('READ', f'hipporag:{hid or "chunk-" + md5(doc)}', 'hipporag.chunk', 'hipporag',
                     'hipporag chunk store', text_size(doc), action_id=aid, native_type='chunk', rank=rank)
        emit('READ', 'hipporag:graph', 'hipporag.graph', 'hipporag', 'igraph (memory + pickle)',
             {'nodes': self.graph.vcount(), 'edges': self.graph.ecount()}, action_id=aid, native_type='graph')
        return {}
    return finish


def around_hipporag_rerank(self, args, kwargs):
    aid = current_action()

    def finish(result):
        from hipporag.utils.misc_utils import compute_mdhash_id
        facts = result[1] if isinstance(result, tuple) and len(result) > 1 else []
        for rank, f in enumerate(facts or []):
            emit('READ', f"hipporag:{compute_mdhash_id(str(f), prefix='fact-')}", 'hipporag.fact', 'hipporag',
                 'hipporag fact store', text_size(str(f)), action_id=aid, native_type='fact', rank=rank,
                 stage='rerank kept')
        return {}
    return finish


# ----------------------------------------------------------------------- runner
_recent_contexts = {}       # memory contexts the runner received lately, to find them in prompts
_recent_completions = {}    # completions of earlier calls: the next prompts carry them as assistant messages


def around_runner_memory_post(self, args, kwargs):
    """Runner side of memory HTTP: chunks it writes, memory context it receives."""
    aid = current_action()
    path = args[0] if args else kwargs.get('path', '')
    payload = (args[1] if len(args) > 1 else kwargs.get('payload')) or {}

    if path.endswith('/add'):      # before the request: the server reads it while we wait
        text = payload.get('chunk') or payload.get('content') or json.dumps(payload.get('messages', ''))
        emit('CREATE', chunk_id(text), 'runner.memory_chunk', 'runner',
             'runner process -> memory server', text_size(text), action_id=aid, preview=text[:PREVIEW], text=text)

    def finish(result):
        if 'wrap_user_prompt' in path or 'search' in path:
            ctx = result.get('prompt') if isinstance(result, dict) else None
            if isinstance(ctx, str):
                sid = f'runner:memory_context:{md5(ctx)}'
                emit('CREATE', sid, 'runner.memory_context', 'runner',
                     'runner process (from memory server)', text_size(ctx, (result or {}).get('memory_context_tokens')),
                     action_id=aid)
                _recent_contexts[sid] = ctx
                while len(_recent_contexts) > 8:
                    _recent_contexts.pop(next(iter(_recent_contexts)))
        return {}
    return finish


def around_runner_llm(self, args, kwargs):
    """Prompt sent and completion received by the agent's LLM call."""
    aid = current_action()
    msgs = kwargs.get('messages') or []
    blob = json.dumps(msgs, default=str)

    def finish(result):
        u = getattr(result, 'usage', None)
        pid_ = f'runner:prompt:{md5(blob)}'
        emit('READ', pid_, 'runner.llm_prompt', 'runner', 'runner process -> LLM server',
             text_size(blob, getattr(u, 'prompt_tokens', None)), action_id=aid, messages=len(msgs))
        texts = ' '.join(m.get('content') if isinstance(m.get('content'), str) else '' for m in msgs if isinstance(m, dict))
        inside = [sid for sid, ctx in _recent_contexts.items() if ctx and ctx in texts]
        said = {message_text(m).strip() for m in msgs if isinstance(m, dict) and m.get('role') == 'assistant'}
        inside += [sid for sid, t in _recent_completions.items() if t and t.strip() in said]
        derive(pid_, inside, 'CONTAINS', action_id=aid)
        content_messages(pid_, 'runner.llm_prompt', msgs)
        try:
            text = result.choices[0].message.content or ''
        except Exception:
            text = ''
        cid = f'runner:completion:{getattr(result, "id", md5(text))}'
        _recent_completions[cid] = text
        while len(_recent_completions) > 64:
            _recent_completions.pop(next(iter(_recent_completions)))
        emit('CREATE', cid, 'runner.llm_completion', 'runner',
             'runner process (from LLM server)', text_size(text, getattr(u, 'completion_tokens', None)), action_id=aid,
             text=text)
        return {}
    return finish
