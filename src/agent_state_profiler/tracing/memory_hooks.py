"""Trace hooks for MemoryArena's memory server, for every memory backend it serves.
The state accesses they record are in states/memory.py (through state_access.py).

Installed by `agent_state_profiler.workloads.memoryarena.services memory`. A backend is hooked when the server
first constructs it (server._construct_backend), so only backends in use are imported;
importing all of them from a shared filesystem took ~9 min. Backends named in
ASP_MEMORY_PREIMPORT (server names, e.g. "hipporag letta") are imported and hooked before
the port is bound, as server.py's own __main__ does for hipporag/letta/mirix: hipporag
starts a multiprocessing.Manager at import, which must not inherit the listen socket.
Operation names (critical_path.py groups them by prefix):

All backends (the server's common interface)
  memory.init.<backend>       backend construction (Letta agent, HippoRAG dirs, Mem0 stores)
  memory.update.<backend>     add_chunk: write a chunk into memory
  memory.retrieval.<backend>  wrap_user_prompt: retrieve and build the memory context
  memory.footprint.<backend>  footprint_bytes (size probe, called by the server)
  embedding.http              any OpenAI-SDK embeddings.create in the server process (the HTTP
                              request to the embedding server; 'embedding.openai' before 2026-12-21)
  LLM.chat.completions.create any OpenAI-SDK chat call (trace.install_llm_observer)

Mem0 (vendored)               mem0.add / mem0.search / mem0._add_to_vector_store,
                              qdrant.<op>, mem0.embed (was embedding.local), mem0.sqlite.add_history / get_history
Letta / MemGPT (vendored)     letta.agent.step (one send_message turn), letta.agent.inner_step
                              (one LLM round), letta.agent.llm (_get_ai_reply), letta.tool
                              (execute_tool_and_persist_state; args keep the tool name),
                              letta.summarize (context-window summarization), letta.passage.insert
                              (archival insert incl. embedding), letta.passage.list (archival
                              search / listing)
HippoRAG v2 (vendored)        hipporag.index, hipporag.openie (NER + triple extraction LLM calls),
                              hipporag.embed_store.insert, hipporag.graph.{augment,synonymy,save},
                              hipporag.retrieve, hipporag.retrieve.{prepare,query_embed,fact_scores,
                              rerank,graph_search,ppr,dense}
MemoRAG (MemoryArena's copy)  memorag.memorize (rebuild the global memory and the retrieval index
                              from everything added so far), memorag.mem_model.memorize (the LLM
                              pass that writes the global memory), memorag.retriever.add /
                              .search (dense index over 2048-token chunks), memorag.retrieve
                              (memory-guided retrieval: memorag.mem_model.recall / rewrite turn
                              the query into clues from the memory, then search), memorag.answer
                              States: memorag.memory (the global memory text, UPDATE on every
                              memorize), memorag.chunk (one retrieval chunk; READ when a search
                              returns it)
"""
import functools
import importlib
import os
import re

from agent_state_profiler.tracing import state_access as st
from agent_state_profiler.tracing.trace import event, observe

GENERIC = {'__init__': 'memory.init', 'add_chunk': 'memory.update',
           'wrap_user_prompt': 'memory.retrieval', 'footprint_bytes': 'memory.footprint'}
LABEL = {'long_context': 'longcontext', 'graph_rag': 'graphrag'}   # module -> label (default: module)


def _try(fn, done, name):
    try:
        fn()
        done.append(name)
    except Exception as e:      # optional backend not installed or changed upstream
        done.append(f'{name}: skipped ({type(e).__name__}: {str(e)[:120]})')


def _generic(module, cls_name):
    m = importlib.import_module(f'memory_systems.{module}')
    cls = getattr(m, cls_name)
    label = LABEL.get(module, module)
    for meth, op in GENERIC.items():
        if meth in vars(cls):
            observe(cls, meth, f'{op}.{label}', light=meth in ('__init__', 'footprint_bytes'),
                    around=st.around_add_chunk if meth == 'add_chunk' else None)


def _embeddings():
    from openai.resources.embeddings import Embeddings
    observe(Embeddings, 'create', 'embedding.http', light=True)


def step_query(q):
    """ASP_MEMORY_QUERY=step: search with only this step's part of a MemoryArena shopping
    instruction ("Product N:" up to the next separator: goal, preference, notes, options).
    The shared preamble and global rules are the same in every step, so with the whole
    instruction as the query the same memories rank first at every step. Text without a
    "Product N:" header is left unchanged. The agent's prompt is not affected."""
    m = re.search(r'(?im)^product \d+:', q)
    if not m:
        return q
    return re.sub(r'\n-{10,}.*\Z', '', q[m.start():], flags=re.S).strip()


def _mem0():
    from mem0.embeddings.openai import OpenAIEmbedding
    from mem0.memory.main import Memory
    from mem0.memory.storage import SQLiteManager
    from mem0.vector_stores.qdrant import Qdrant
    for method in ['insert', 'update', 'search', 'get', 'delete']:
        observe(Qdrant, method, 'qdrant.' + method,
                around=st.around_qdrant_search if method == 'search' else None)
    # Mem0's history table (SQLite in TMPDIR): one write per ADD / UPDATE / DELETE
    observe(SQLiteManager, 'add_history', 'mem0.sqlite.add_history', light=True)
    observe(SQLiteManager, 'get_history', 'mem0.sqlite.get_history', light=True)
    observe(OpenAIEmbedding, 'embed', 'mem0.embed')
    observe(Memory, 'add', 'mem0.add', around=st.combine(_mem0_add_around, st.around_mem0_add))
    observe(Memory, 'search', 'mem0.search', around=st.around_mem0_search)
    if os.environ.get('ASP_MEMORY_QUERY') == 'step':
        _search = Memory.search

        @functools.wraps(_search)
        def search(self, *args, **kwargs):
            if isinstance(kwargs.get('query'), str):
                kwargs['query'] = step_query(kwargs['query'])
            return _search(self, *args, **kwargs)
        Memory.search = search
    if not getattr(Memory._add_to_vector_store, '_asp_observed', False):
        Memory._add_to_vector_store = st.mem0_mark_update_lookup(Memory._add_to_vector_store)
    observe(Memory, '_add_to_vector_store', 'mem0._add_to_vector_store')


# ------------------------------------------------- state before/after notable events
# around(self, args, kwargs) -> finish(result) -> dict, merged into action_end (trace.observe).
# They answer "what did this event change": recorded as action_start 'state_before' is not
# possible (start is already written), so both sides go into action_end as before/after.

def _letta_context(agent):
    from letta.llm_api.helpers import get_token_counts_for_messages
    msgs = agent.agent_manager.get_in_context_messages(agent_id=agent.agent_state.id, actor=agent.user)
    counts = get_token_counts_for_messages(msgs)
    return {'messages': len(msgs), 'tokens': sum(counts), 'system_tokens': counts[0] if counts else 0}


def _letta_summarize_around(self, args, kwargs):
    before = _letta_context(self)
    window = self.agent_state.llm_config.context_window

    def finish(result):
        after = _letta_context(self)
        return {'state': {'context_window': window, 'before': before, 'after': after,
                          'tokens_removed': before['tokens'] - after['tokens'],
                          'messages_removed': before['messages'] - after['messages']}}
    return finish


def _letta_llm_around(self, args, kwargs):
    window = self.agent_state.llm_config.context_window

    def finish(result):
        u = getattr(result, 'usage', None)
        return {'state': {'context_window': window, 'prompt_tokens': getattr(u, 'prompt_tokens', None),
                          'completion_tokens': getattr(u, 'completion_tokens', None),
                          'total_tokens': getattr(u, 'total_tokens', None)}}
    return finish


def _hipporag_size(h):
    out = {'graph_nodes': h.graph.vcount(), 'graph_edges': h.graph.ecount()}
    for name in ('chunk', 'entity', 'fact'):
        store = getattr(h, f'{name}_embedding_store', None)
        try:
            out[f'{name}_embeddings'] = len(store.get_all_ids())
        except Exception:
            pass
    return out


def _hipporag_index_around(self, args, kwargs):
    before = _hipporag_size(self)
    docs = args[0] if args else kwargs.get('docs')

    def finish(result):
        after = _hipporag_size(self)
        return {'state': {'docs_given': len(docs) if docs is not None else None, 'before': before, 'after': after}}
    return finish


def _mem0_add_around(self, args, kwargs):
    def finish(result):
        events = {}
        for r in (result or {}).get('results', []) if isinstance(result, dict) else []:
            ev = r.get('event', '?') if isinstance(r, dict) else '?'
            events[ev] = events.get(ev, 0) + 1
        return {'state': {'memory_events': events}}
    return finish


def _letta():
    importlib.import_module('memory_systems.letta')      # puts the vendored letta on sys.path
    from letta.agent import Agent
    from letta.services.agent_manager import AgentManager
    from letta.services.passage_manager import PassageManager
    for meth, op, around in (('step', 'letta.agent.step', st.around_letta_step),
                             ('inner_step', 'letta.agent.inner_step', None),
                             ('_get_ai_reply', 'letta.agent.llm', _letta_llm_around),
                             ('execute_tool_and_persist_state', 'letta.tool', None),
                             ('summarize_messages_inplace', 'letta.summarize',
                              st.combine(_letta_summarize_around, st.around_letta_summarize))):
        observe(Agent, meth, op, light=True, around=around)
    observe(PassageManager, 'insert_passage', 'letta.passage.insert', light=True, around=st.around_letta_insert_passage)
    observe(AgentManager, 'list_passages', 'letta.passage.list', light=True, around=st.around_letta_list_passages)


def _hipporag_entities_as_strings(openie_cls):
    """HippoRAG's NER parser falls back to ast.literal_eval, which reads a model's `"A", "B", ...`
    as the Python Ellipsis; triple_extraction then json.dumps the entity list and the whole
    memory add fails (TypeError, job 17854494). Keep only the string entities, and record what
    was dropped. A plain wrapper, as for MemoRAG: port.patch, which owns this parser, stays as
    the paper ships it."""
    if getattr(openie_cls.ner, '_asp_str_entities', False):
        return
    original = openie_cls.ner

    @functools.wraps(original)
    def ner(self, chunk_key, passage, *args, **kwargs):
        out = original(self, chunk_key, passage, *args, **kwargs)
        entities = getattr(out, 'unique_entities', None)
        if entities and not all(isinstance(e, str) for e in entities):
            kept = [e for e in entities if isinstance(e, str)]
            event('hipporag_ner_dropped', chunk=chunk_key,
                  dropped=[repr(e) for e in entities if not isinstance(e, str)])
            out.unique_entities = kept
        return out
    ner._asp_str_entities = True
    openie_cls.ner = ner


def _hipporag():
    importlib.import_module('memory_systems.hipporag')
    from hipporag.HippoRAG import HippoRAG
    from hipporag.embedding_store import EmbeddingStore
    from hipporag.information_extraction.openie_openai import OpenIE
    _hipporag_entities_as_strings(OpenIE)
    observe(HippoRAG, 'index', 'hipporag.index', light=True,
            around=st.combine(_hipporag_index_around, st.around_hipporag_index))
    for meth, op in (('augment_graph', 'hipporag.graph.augment'),
                     ('add_synonymy_edges', 'hipporag.graph.synonymy'), ('save_igraph', 'hipporag.graph.save'),
                     ('prepare_retrieval_objects', 'hipporag.retrieve.prepare'),
                     ('get_query_embeddings', 'hipporag.retrieve.query_embed'),
                     ('get_fact_scores', 'hipporag.retrieve.fact_scores'),
                     ('graph_search_with_fact_entities', 'hipporag.retrieve.graph_search'),
                     ('run_ppr', 'hipporag.retrieve.ppr'), ('dense_passage_retrieval', 'hipporag.retrieve.dense')):
        observe(HippoRAG, meth, op, light=True)
    observe(HippoRAG, 'retrieve', 'hipporag.retrieve', light=True, around=st.around_hipporag_retrieve)
    observe(HippoRAG, 'rerank_facts', 'hipporag.retrieve.rerank', light=True, around=st.around_hipporag_rerank)
    observe(OpenIE, 'batch_openie', 'hipporag.openie', light=True)
    observe(EmbeddingStore, 'insert_strings', 'hipporag.embed_store.insert', light=True)


def _memorag_embeddings_to_embed_server(ret_mod):
    """MemoRAG gets one OpenAI client for its LLM and its embeddings, but the run serves them on
    two ports: every DenseRetriever built after this points at the embedding server
    (ASP_EMBED_PORT). A plain wrapper, not observe(): the server's generic hook already wraps
    MemoRAGMemorySystem.__init__, and observe() wraps a method only once."""
    cls = ret_mod.DenseRetriever
    if getattr(cls.__init__, '_asp_embed_port', False):
        return
    original_init = cls.__init__

    @functools.wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        port = os.environ.get('ASP_EMBED_PORT')
        if port:
            from openai import OpenAI
            endpoint = f'http://127.0.0.1:{port}/v1'
            self.api_client = OpenAI(base_url=endpoint, api_key=os.environ.get('OPENAI_API_KEY') or 'local-placeholder')
            event('memorag_embedding_endpoint', endpoint=endpoint, model=getattr(self, 'name', None))
    init._asp_embed_port = True
    cls.__init__ = init


def _memorag_context_budget():
    """Tokens of memory MemoRAG may put in one prompt: the server's context length minus the
    answer (ASP_MEMORY_MAX_TOKENS, the floor every memory-server call gets) and 4096 for the
    instruction and query. ASP_MEMORAG_MAX_CONTEXT_TOKENS overrides; 0 or no ASP_MAX_MODEL_LEN
    means no limit."""
    explicit = os.environ.get('ASP_MEMORAG_MAX_CONTEXT_TOKENS')
    if explicit is not None:
        return int(explicit)
    model_len = int(os.environ.get('ASP_MAX_MODEL_LEN') or 0)
    if not model_len:
        return 0
    answer = max(int(os.environ.get('ASP_MEMORY_MAX_TOKENS') or 0), 256)
    return max(model_len - answer - 4096, 1024)


def _memorag_keep_recent_memory(core_mod):
    """MemoRAG (MemoryArena's API port) puts its whole memory, every stored chunk, in each
    recall/rewrite prompt; the original compresses it with a long-context memory model, the port
    has none. Once the memory outgrows the server (AMA-Bench serves 32000 tokens: 23809-token
    prompt + 8192 answer, HTTP 400, job 17854492) every question fails. Keep the most recent
    tokens that fit, as BEAM's prune_from_tail does, and record each cut as an event.
    Installed before observe() wraps Memory.memorize, so the trace still sees the call."""
    cls = core_mod.Memory
    if getattr(cls.memorize, '_asp_keep_recent', False):
        return
    budget = _memorag_context_budget()
    if not budget:
        return
    original = cls.memorize
    tokenizer = None
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(os.environ['ASP_LLM_MODEL'])
    except Exception:  # no tokenizer: 3 characters per token, on the safe side for English
        pass

    @functools.wraps(original)
    def memorize(self, context, *args, **kwargs):
        if isinstance(context, str) and context:
            if tokenizer is not None:
                ids = tokenizer(context, add_special_tokens=False)['input_ids']
                if len(ids) > budget:
                    kept = tokenizer.decode(ids[-budget:])
                    event('memorag_memory_truncated', tokens=len(ids), kept_tokens=budget)
                    context = kept
            elif len(context) > 3 * budget:
                event('memorag_memory_truncated', chars=len(context), kept_chars=3 * budget)
                context = context[-3 * budget:]
        return original(self, context, *args, **kwargs)
    memorize._asp_keep_recent = True
    cls.memorize = memorize
    event('memorag_memory_budget', tokens=budget, tokenizer=tokenizer is not None)


def _memorag():
    importlib.import_module('memory_systems.memorag')
    core_mod = importlib.import_module('memory_systems.MemoRAG.memorag.memorag')
    ret_mod = importlib.import_module('memory_systems.MemoRAG.memorag.retrieval')
    _memorag_embeddings_to_embed_server(ret_mod)
    _memorag_keep_recent_memory(core_mod)
    observe(core_mod.MemoRAG, 'memorize', 'memorag.memorize', light=True, around=st.around_memorag_memorize)
    for cls_name, meth, op in (('Memory', 'memorize', 'memorag.mem_model.memorize'),
                               ('Memory', 'recall', 'memorag.mem_model.recall'),
                               ('Memory', 'rewrite', 'memorag.mem_model.rewrite'),
                               ('MemoRAG', 'retrieve', 'memorag.retrieve'),
                               ('MemoRAG', '__call__', 'memorag.answer')):
        cls = getattr(core_mod, cls_name, None)
        if cls is not None and meth in vars(cls):
            observe(cls, meth, op, light=True)
    observe(ret_mod.DenseRetriever, 'add', 'memorag.retriever.add', light=True)
    observe(ret_mod.DenseRetriever, 'search', 'memorag.retriever.search', light=True,
            around=st.around_memorag_search)


INTERNALS = {'letta': _letta, 'hipporag': _hipporag, 'memorag': _memorag}
_hooked = set()


def hook_backend(spec):
    """Generic + internal hooks for one server backend spec ({'module', 'cls'}); idempotent."""
    key = (spec['module'], spec['cls'])
    if key in _hooked:
        return
    _hooked.add(key)
    done = []
    _try(lambda: _generic(*key), done, f"{spec['module']}.{spec['cls']}")
    if spec['module'] in INTERNALS:
        _try(INTERNALS[spec['module']], done, f"{spec['module']}-internals")
    event('hooks_installed', where='memory server', backend=spec['module'], hooks=done)


def install(server):
    """Call after `import server`, before uvicorn.run."""
    done = []
    for name, fn in (('embeddings', _embeddings), ('mem0-internals', _mem0)):
        _try(fn, done, name)
    event('hooks_installed', where='memory server', hooks=done)
    original = server._construct_backend

    def construct(name, *args, **kwargs):
        spec = server._BACKENDS.get(name)
        if spec:
            hook_backend(spec)
        return original(name, *args, **kwargs)

    server._construct_backend = construct
    for name in os.environ.get('ASP_MEMORY_PREIMPORT', '').replace(',', ' ').split():
        if name in server._BACKENDS:
            hook_backend(server._BACKENDS[name])
    return done
