"""State accesses inside the memory server, for each memory backend.

Runs in the memory server process (`python -m agent_state_profiler.workloads.memoryarena.services
memory`); tracing/memory_hooks.py attaches these `around` hooks to the backends' methods:

    observe(Memory, 'search', 'mem0.search', around=around_mem0_search)

State ids are the backend's own ids where it has them (Mem0 memory id, Letta message / block /
passage id, HippoRAG's md5 ids), else a content hash. The backend's own category goes into
native_type as a signal only, never as our taxonomy state.
"""
import contextvars
import functools
import json
import os

from agent_state_profiler.tracing.action_context import current_action
from agent_state_profiler.tracing.states.core import (
    INPUT_PIECE, PREVIEW, chunk_id, content, derive, emit, first_seen, md5, text_size)


# ------------------------------------------------------------- any backend
def around_add_chunk(backend, args, kwargs):
    """The piece a backend is asked to store: read by the backend, source of what it derives."""
    piece = args[0] if args else kwargs.get('chunk', '')
    if not isinstance(piece, str):
        return None
    piece_id = chunk_id(piece)
    emit('READ', piece_id, 'memory.input_piece', type(backend).__name__, 'memory server request',
         text_size(piece), text=piece)
    token = INPUT_PIECE.set(piece_id)

    def finish(result):
        INPUT_PIECE.reset(token)
        return {}
    return finish


# -------------------------------------------------------------------- Mem0
MEM0_ACCESS = {'ADD': 'CREATE', 'UPDATE': 'UPDATE', 'DELETE': 'DELETE'}


def _mem0_results(result):
    return (result or {}).get('results', []) if isinstance(result, dict) else []


def around_mem0_add(memory, args, kwargs):
    """Memories Mem0 adds, updates or deletes; extracted from the input piece."""
    action_id = current_action()
    source = INPUT_PIECE.get()

    def finish(result):
        for row in _mem0_results(result):
            access = MEM0_ACCESS.get(row.get('event'))
            if not access or not row.get('id'):
                continue
            text = row.get('memory') or ''
            state_id = f"mem0:memory:{row['id']}"
            previous_bytes = len(row.get('previous_memory') or '') if access == 'UPDATE' else None
            emit(access, state_id, 'mem0.memory', 'mem0', 'qdrant + sqlite history',
                 text_size(text), action_id=action_id, preview=text[:PREVIEW], text=text,
                 previous_bytes=previous_bytes)
            if access in ('CREATE', 'UPDATE'):
                derive(state_id, source, 'EXTRACTED_FROM', action_id=action_id)
        return {}
    return finish


def around_mem0_search(memory, args, kwargs):
    """Memories a search returns, with rank and score."""
    action_id = current_action()

    def finish(result):
        rows = (result or {}).get('results', []) if isinstance(result, dict) else (result or [])
        for rank, row in enumerate(rows):
            if isinstance(row, dict) and row.get('id'):
                emit('READ', f"mem0:memory:{row['id']}", 'mem0.memory', 'mem0', 'qdrant',
                     text_size(row.get('memory') or ''), action_id=action_id, rank=rank,
                     score=row.get('score'))
        return {}
    return finish


# Mem0's add looks up, for each new fact, the existing memories closest to it
# (vector_store.search inside _add_to_vector_store) and gives them to the update LLM, which
# decides ADD / UPDATE / DELETE / NONE against them: a READ of each returned memory. Only
# searches inside _add_to_vector_store count here; Memory.search's own READs are above.
_in_mem0_update_lookup = contextvars.ContextVar('asp_mem0_update_lookup', default=False)


def mem0_mark_update_lookup(add_to_vector_store):
    """Wrap Memory._add_to_vector_store so vector searches inside it are known as lookups."""
    @functools.wraps(add_to_vector_store)
    def wrapped(*args, **kwargs):
        token = _in_mem0_update_lookup.set(True)
        try:
            return add_to_vector_store(*args, **kwargs)
        finally:
            _in_mem0_update_lookup.reset(token)
    return wrapped


def around_qdrant_search(qdrant, args, kwargs):
    """Memories the update lookup of Mem0's add returns (purpose='update_lookup')."""
    if not _in_mem0_update_lookup.get():
        return None
    action_id = current_action()

    def finish(result):
        for rank, row in enumerate(result or []):
            memory_id = getattr(row, 'id', None)
            if memory_id is None:
                continue
            text = (getattr(row, 'payload', None) or {}).get('data') or ''
            emit('READ', f"mem0:memory:{memory_id}", 'mem0.memory', 'mem0', 'qdrant',
                 text_size(text), action_id=action_id, rank=rank, score=getattr(row, 'score', None),
                 purpose='update_lookup')
        return {}
    return finish


# ------------------------------------------------------------------- Letta
LETTA_IN_CONTEXT = 'letta db (in-context)'
LETTA_CORE = 'letta db (core memory)'
LETTA_ARCHIVAL = 'letta db (archival)'


def _letta_messages(agent):
    """In-context messages of a Letta agent: {message id: role, tokens, bytes, position,
    system, text}."""
    from letta.llm_api.helpers import get_token_counts_for_messages
    messages = agent.agent_manager.get_in_context_messages(agent_id=agent.agent_state.id, actor=agent.user)
    token_counts = get_token_counts_for_messages(messages)
    out = {}
    for position, (message, tokens) in enumerate(zip(messages, token_counts)):
        as_dict = message.to_openai_dict()
        raw = as_dict.get('content')
        text = raw if isinstance(raw, str) else json.dumps(raw)
        out[message.id] = dict(role=as_dict.get('role'), tokens=tokens, bytes=len((text or '').encode()),
                               position=position, system=position == 0, text=text or '')
    return out


def _letta_blocks(agent):
    """Core memory blocks of a Letta agent: {block id: label, value}."""
    try:
        return {block.id: dict(label=block.label, value=block.value or '')
                for block in agent.agent_state.memory.blocks}
    except Exception:
        return {}


def _letta_message_object(message):
    return 'letta.system_message' if message['system'] else 'letta.in_context_message'


def _letta_message_size(message):
    return {'bytes': message['bytes'], 'tokens': message['tokens']}


def _letta_context_diff(agent, before, after, blocks_before, action_id, reason):
    """Messages evicted (DELETE) and added (CREATE), core blocks created or edited."""
    evicted = []
    for message_id in before.keys() - after.keys():
        message = before[message_id]
        evicted.append(f'letta:message:{message_id}')
        emit('DELETE', f'letta:message:{message_id}', 'letta.in_context_message', 'letta', LETTA_IN_CONTEXT,
             _letta_message_size(message), action_id=action_id, native_type='in_context',
             role=message['role'], reason=reason)
    for message_id in after.keys() - before.keys():
        message = after[message_id]
        state_id = f'letta:message:{message_id}'
        emit('CREATE', state_id, _letta_message_object(message), 'letta', LETTA_IN_CONTEXT,
             _letta_message_size(message), action_id=action_id, native_type='in_context',
             role=message['role'], text=message['text'])
        if reason == 'summarized' and not message['system'] and evicted:
            derive(state_id, evicted, 'SUMMARY_OF', action_id=action_id)
    for block_id, block in _letta_blocks(agent).items():
        old = blocks_before.get(block_id)
        block_object = f"letta.core_block.{block['label']}"
        if old is None:
            emit('CREATE', f'letta:block:{block_id}', block_object, 'letta', LETTA_CORE,
                 text_size(block['value']), action_id=action_id, native_type='core',
                 label=block['label'], text=block['value'])
        elif old['value'] != block['value']:
            emit('UPDATE', f'letta:block:{block_id}', block_object, 'letta', LETTA_CORE,
                 text_size(block['value']), action_id=action_id, native_type='core',
                 label=block['label'], previous_bytes=len(old['value'].encode()), text=block['value'])


def around_letta_step(agent, args, kwargs):
    """One agent turn: the in-context messages and core blocks it reads, adds, evicts, edits."""
    action_id = current_action()
    messages, blocks = _letta_messages(agent), _letta_blocks(agent)
    # every LLM round of the turn sends the whole in-context set and the core blocks
    for message_id, message in messages.items():
        emit('READ', f'letta:message:{message_id}', _letta_message_object(message), 'letta', LETTA_IN_CONTEXT,
             _letta_message_size(message), action_id=action_id, native_type='in_context',
             role=message['role'], text=message['text'])
    for block_id, block in blocks.items():
        emit('READ', f'letta:block:{block_id}', f"letta.core_block.{block['label']}", 'letta', LETTA_CORE,
             text_size(block['value']), action_id=action_id, native_type='core', label=block['label'],
             text=block['value'])

    def finish(result):
        _letta_context_diff(agent, messages, _letta_messages(agent), blocks, action_id, 'turn')
        return {}
    return finish


def around_letta_summarize(agent, args, kwargs):
    """Summarization: evicted messages DELETE, summary message CREATE (inside this action)."""
    action_id = current_action()
    messages, blocks = _letta_messages(agent), _letta_blocks(agent)

    def finish(result):
        _letta_context_diff(agent, messages, _letta_messages(agent), blocks, action_id, 'summarized')
        return {}
    return finish


def around_letta_insert_passage(passage_manager, args, kwargs):
    """Archival passages inserted: a copy of the input piece, or a part / rewrite of it."""
    action_id = current_action()
    source = INPUT_PIECE.get()

    def finish(result):
        for passage in result or []:
            state_id, text = f'letta:passage:{passage.id}', passage.text or ''
            emit('CREATE', state_id, 'letta.archival_passage', 'letta', LETTA_ARCHIVAL,
                 text_size(text), action_id=action_id, native_type='archival', preview=text[:PREVIEW])
            if source and chunk_id(text) == source:
                derive(state_id, source, 'COPY_OF', action_id=action_id)
            else:       # a part of the piece (Letta splits passages) or rewritten
                content(state_id, 'letta.archival_passage', text)
                derive(state_id, source, 'EXTRACTED_FROM', action_id=action_id)
        return {}
    return finish


def around_letta_list_passages(agent_manager, args, kwargs):
    """Archival passages a search / listing returns."""
    action_id = current_action()

    def finish(result):
        for rank, passage in enumerate(result or []):
            emit('READ', f'letta:passage:{passage.id}', 'letta.archival_passage', 'letta', LETTA_ARCHIVAL,
                 text_size(getattr(passage, 'text', '') or ''), action_id=action_id,
                 native_type='archival', rank=rank)
        return {}
    return finish


# ---------------------------------------------------------------- HippoRAG
HIPPO_STORES = (('chunk', 'hipporag.chunk'), ('entity', 'hipporag.entity'), ('fact', 'hipporag.fact'))
HIPPO_GRAPH_LOCATION = 'igraph (memory + pickle)'


def _hippo_ids(hipporag):
    """{store name: set of ids} of the chunk / entity / fact embedding stores."""
    ids = {}
    for name, _ in HIPPO_STORES:
        store = getattr(hipporag, f'{name}_embedding_store', None)
        try:
            ids[name] = set(store.get_all_ids())
        except Exception:
            ids[name] = set()
    return ids


def _graph_size(hipporag):
    return (hipporag.graph.vcount(), hipporag.graph.ecount())


def _embedding_dim(store, ids):
    try:
        return len(store.get_row(next(iter(ids)))['embedding']) if ids else None
    except Exception:
        return None


def _emit_new_hippo_records(hipporag, before, after, source, action_id):
    """CREATE for every new chunk / entity / fact; chunks copy runner chunks, entities and
    facts are extracted from this call's new chunks."""
    new_chunks = [f'hipporag:{chunk}' for chunk in after['chunk'] - before['chunk']]
    for name, obj in HIPPO_STORES:
        store = getattr(hipporag, f'{name}_embedding_store')
        dim = _embedding_dim(store, after[name])
        for hippo_id in after[name] - before[name]:
            text = store.hash_id_to_text.get(hippo_id, '') if hasattr(store, 'hash_id_to_text') else ''
            size = text_size(text)
            if dim:
                size['embedding_dim'] = dim
            state_id = f'hipporag:{hippo_id}'
            is_chunk = name == 'chunk'
            emit('CREATE', state_id, obj, 'hipporag', f'hipporag {name} store (parquet + memory)', size,
                 action_id=action_id, native_type=name, preview=None if is_chunk else text[:PREVIEW],
                 text=None if is_chunk else text)
            if is_chunk:
                derive(state_id, chunk_id(text), 'COPY_OF', action_id=action_id)
            else:   # OpenIE output of this call's new chunks (one per add_chunk)
                derive(state_id, new_chunks or source, 'EXTRACTED_FROM', action_id=action_id)


def around_hipporag_index(hipporag, args, kwargs):
    """New chunks / entities / facts (with embeddings) and the graph growth of one index()."""
    action_id = current_action()
    source = INPUT_PIECE.get()
    before = _hippo_ids(hipporag)
    graph_before = _graph_size(hipporag)

    def finish(result):
        after = _hippo_ids(hipporag)
        _emit_new_hippo_records(hipporag, before, after, source, action_id)
        graph_after = _graph_size(hipporag)
        if graph_after != graph_before:
            emit('UPDATE' if graph_before[0] else 'CREATE', 'hipporag:graph', 'hipporag.graph', 'hipporag',
                 HIPPO_GRAPH_LOCATION, {'nodes': graph_after[0], 'edges': graph_after[1]},
                 action_id=action_id, native_type='graph', nodes_added=graph_after[0] - graph_before[0],
                 edges_added=graph_after[1] - graph_before[1])
        # the port re-indexes all chunks on every add_chunk: chunks given but already present are re-read
        docs = args[0] if args else kwargs.get('docs') or []
        known_chunks = before['chunk']
        if known_chunks:
            from hipporag.utils.misc_utils import compute_mdhash_id
            for doc in docs:
                hippo_id = compute_mdhash_id(doc, prefix='chunk-')
                if hippo_id in known_chunks:
                    emit('READ', f'hipporag:{hippo_id}', 'hipporag.chunk', 'hipporag', 'hipporag chunk store',
                         text_size(doc), action_id=action_id, native_type='chunk',
                         reason='re-index of existing chunk')
        return {}
    return finish


def around_hipporag_retrieve(hipporag, args, kwargs):
    """Chunks a retrieval returns (ranked) and the graph it searched."""
    action_id = current_action()

    def finish(result):
        solutions = result[0] if isinstance(result, tuple) else result
        store = hipporag.chunk_embedding_store
        for solution in solutions or []:
            for rank, doc in enumerate(getattr(solution, 'docs', None) or []):
                hippo_id = store.text_to_hash_id.get(doc) if hasattr(store, 'text_to_hash_id') else None
                emit('READ', f'hipporag:{hippo_id or "chunk-" + md5(doc)}', 'hipporag.chunk', 'hipporag',
                     'hipporag chunk store', text_size(doc), action_id=action_id, native_type='chunk', rank=rank)
        emit('READ', 'hipporag:graph', 'hipporag.graph', 'hipporag', HIPPO_GRAPH_LOCATION,
             {'nodes': hipporag.graph.vcount(), 'edges': hipporag.graph.ecount()}, action_id=action_id,
             native_type='graph')
        return {}
    return finish


def around_hipporag_rerank(hipporag, args, kwargs):
    """Facts the reranker keeps."""
    action_id = current_action()

    def finish(result):
        from hipporag.utils.misc_utils import compute_mdhash_id
        facts = result[1] if isinstance(result, tuple) and len(result) > 1 else []
        for rank, fact in enumerate(facts or []):
            emit('READ', f"hipporag:{compute_mdhash_id(str(fact), prefix='fact-')}", 'hipporag.fact', 'hipporag',
                 'hipporag fact store', text_size(str(fact)), action_id=action_id, native_type='fact',
                 rank=rank, stage='rerank kept')
        return {}
    return finish


# ----------------------------------------------------------------- MemoRAG
MEMORAG_MEMORY_LOCATION = 'memorag global memory (process memory)'
MEMORAG_INDEX_LOCATION = 'memorag dense index (process memory)'


def _memorag_memory_text(memorag):
    memory = getattr(getattr(memorag, 'mem_model', None), 'memory', None)
    if isinstance(memory, str):
        return memory
    return json.dumps(memory, default=str) if memory is not None else ''


def around_memorag_memorize(memorag, args, kwargs):
    """MemoRAG.memorize rebuilds the global memory (UPDATE after the first time) and the
    retrieval chunks from everything added so far."""
    context = args[0] if args else kwargs.get('context', '')
    action_id = current_action()

    def finish(result):
        text = _memorag_memory_text(memorag)
        # the pid keeps two memory servers' objects apart: concurrent agents (beam.sh CONCURRENT=1)
        # each have one, and object addresses repeat across processes
        state_id = f'memorag:memory:{os.getpid()}:{id(memorag)}'
        emit('CREATE' if first_seen(state_id) else 'UPDATE', state_id, 'memorag.memory', 'memorag',
             MEMORAG_MEMORY_LOCATION, text_size(text), action_id=action_id, text=text,
             input_bytes=len(context.encode()))
        for chunk in getattr(memorag, 'retrieval_corpus', None) or []:
            emit('CREATE', f'memorag:chunk:{md5(chunk)}', 'memorag.chunk', 'memorag',
                 MEMORAG_INDEX_LOCATION, text_size(chunk), action_id=action_id, text=chunk)
        return {}
    return finish


def _hit_indices(hits):
    """Row indices out of a dense search result (a 2-D array or nested lists)."""
    rows = hits.tolist() if hasattr(hits, 'tolist') else hits
    return [int(index) for row in rows for index in (row if isinstance(row, (list, tuple)) else [row])]


def around_memorag_search(retriever, args, kwargs):
    """Chunks a DenseRetriever.search returns (ranked); action_end gets {'hits': n}."""
    action_id = current_action()

    def finish(result):
        hits = result[1] if isinstance(result, tuple) and len(result) > 1 else result
        docs = getattr(retriever, 'docs', []) or []
        try:
            indices = _hit_indices(hits)
        except Exception:
            indices = []
        for rank, index in enumerate(indices):
            if 0 <= index < len(docs):
                emit('READ', f'memorag:chunk:{md5(docs[index])}', 'memorag.chunk', 'memorag',
                     MEMORAG_INDEX_LOCATION, text_size(docs[index]), action_id=action_id, rank=rank)
        return {'hits': len(indices)}
    return finish
