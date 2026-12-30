"""Hint vocabulary, online hint policies, and the bit encoding of the hint word.

The hint word is the integer the adapter sends to the OS about one state (called hint word,
not descriptor, to keep it apart from file descriptors). The Adapter (core.py) asks a policy
for a state's hints whenever an event concerns that state, packs them with pack(), and tells
the backend when the word changed.

Online means: computed from what the adapter has seen so far (object kind, taxonomy state,
derivations, the current task, accesses up to now), never from the future. replay.py scores
these hints against the observed values in state_graph.json.

Policies
  RulesPolicy    hand-written rules per object kind and taxonomy state (below)
  HistoryPolicy  per (kind, taxonomy state, volatile): the most common observed value in other
                 runs (state_graph.json of training runs); falls back to RulesPolicy

Encoding (pack / unpack). The OS gets the hint word as an integer:
  FULL  16 bits, one uint16 per state object (an object table entry): 32 entries per 64 B
        cache line, 2,048 per 4 KiB page, one aligned store. Low byte: what it is and when it
        comes back (taxonomy, volatile, reuse, discardable); high byte: how to treat it
        (reconstructability, cost, priority, sharing). Until 2026-12-23 it had a location bit
        (17 bits); the OS side never needed it: external state is already discardable=no with
        its own reconstructability, and the adapter keeps location in its own table.
  PTE3  3 bits, what fits in x86-64 PTE software-available bits 9-11 if hints were stored
        per page: [high priority][reused in task][discardable]

    word = pack(state.hints)            # FULL layout
    unpack(word)['reuse']               # index into REUSE
"""
from agent_state_profiler.adapter.model import Hints

# ---- vocabulary: the index of a value is its code in the hint word ---------------------------
TAXONOMY_STATES = ('Unknown', 'Semantic', 'Episodic', 'Procedural', 'Execution', 'Persona')
REUSE = ('unknown', 'next_turn', 'in_task', 'later_task', 'none')
RECON = ('unknown', 'exact', 'inexact', 'impossible')
PRIORITY = ('low', 'medium', 'high')
COST_BOUNDS = (0.01, 1.0, 10.0)        # seconds: bucket 0 < 10 ms <= 1 < 1 s <= 2 < 10 s <= 3
SHARE_BOUNDS = (2, 4, 8)               # actions: bucket 0 = 0-1, 1 = 2-3, 2 = 4-7, 3 = 8+
DEFAULT_PRIORITY_CODE = 1              # 'medium', for a priority outside PRIORITY

# ---- relation types --------------------------------------------------------------------------
EXACT_DERIVED = ('COPY_OF', 'SPLIT_OF')
LLM_DERIVED = ('EXTRACTED_FROM', 'SUMMARY_OF')

# ---- object kinds the rules know -------------------------------------------------------------
FULLY_COMPOSED = {'runner.memory_context'}
# a memory context CONTAINS the states the memory server READ while serving the request that
# created it (the same rule as state_graph.py, applied when that request ends); input pieces
# are the request's own text, not memory
CONTAINS_READS = FULLY_COMPOSED
CONTAINS_EXCLUDE = {'memory.input_piece'}
SEARCH_OPS = ('mem0.search', 'memory.retrieval', 'hipporag.retrieve', 'letta.passage.list')
PROMPT_KINDS = {'runner.llm_prompt'}
MEMORY_RECORD_KINDS = {'mem0.memory', 'letta.archival_passage', 'hipporag.chunk', 'hipporag.entity',
                       'hipporag.fact'}
# parts of the agent's prompt (state_access.prompt_parts): an observation and an earlier reply
# stay in the conversation until the task ends; a fixed prompt message (system prompt, task
# rules) is resent every turn of every task
CONVERSATION_KINDS = {'runner.llm_completion', 'env.observation'}
FIXED_PROMPT_KINDS = {'runner.prompt_message'}
# the record of an environment that has moved on: its text cannot be produced again
SNAPSHOT_KINDS = {'runner.llm_completion', 'env.observation'}
# everything that goes into the agent's prompt is needed right now
PROMPT_PART_KINDS = PROMPT_KINDS | FULLY_COMPOSED | CONVERSATION_KINDS | FIXED_PROMPT_KINDS
MEMORY_CHUNK_KIND = 'runner.memory_chunk'
# memory records: reuse / priority at creation by taxonomy state (before any access says more)
TAXONOMY_REUSE = {'Execution': 'in_task', 'Procedural': 'in_task', 'Semantic': 'later_task',
                  'Episodic': 'later_task', 'Persona': 'later_task'}
TAXONOMY_PRIORITY = {'Execution': 'high', 'Procedural': 'high', 'Persona': 'high',
                     'Semantic': 'medium', 'Episodic': 'low'}


def bucket(x, bounds):
    """Index of the first bound above x (len(bounds) if none); 0 for None."""
    if x is None:
        return 0
    for i, bound in enumerate(bounds):
        if x < bound:
            return i
    return len(bounds)


def access_pattern(op, access):
    """Edge access pattern by rule (same as state_graph._pattern)."""
    if access == 'READ' and (op or '').startswith(SEARCH_OPS):
        return 'non-sequential'
    if access in ('CREATE', 'UPDATE', 'READ'):
        return 'sequential'
    return 'unknown'


class RulesPolicy:
    """Hand-written rules. Each method takes the state and the Adapter (for its queries:
    task_ended, sources_of, alive) and returns one hint value."""
    name = 'rules'

    def reuse(self, state, adapter):
        if state.released_ns is not None:
            return 'none'
        kind = state.kind
        if kind in PROMPT_KINDS:                    # one call reads it, the next prompt is new
            return 'none' if 'read' in state.flags else 'next_turn'
        if kind in CONVERSATION_KINDS:              # the next prompts of this task carry it
            return 'none' if adapter.task_ended(state.task_id) else 'in_task'
        if kind in FIXED_PROMPT_KINDS:              # every prompt of every task
            return 'later_task'
        if kind == MEMORY_CHUNK_KIND:               # the memory backend reads it right away
            return 'none' if 'read' in state.flags else 'next_turn'
        if kind in FULLY_COMPOSED:                  # goes into the next prompt
            return 'none' if 'included' in state.flags else 'next_turn'
        reuse = TAXONOMY_REUSE.get(state.hints.taxonomy_state, 'unknown')
        if reuse == 'in_task' and adapter.task_ended(state.task_id):
            return 'none'
        return reuse

    def priority(self, state, adapter):
        if state.kind in PROMPT_PART_KINDS:
            return 'high'
        if 'retrieved' in state.flags or 'included' in state.flags:
            return 'high'
        if state.kind == MEMORY_CHUNK_KIND:
            return 'medium'
        return TAXONOMY_PRIORITY.get(state.hints.taxonomy_state, 'medium')

    def discardable(self, state, adapter):
        # the environment's own state (external) is the world, not the agent's to drop
        if state.hints.location == 'external':
            return False
        # a record in a memory store stays retrievable by any later search or update lookup
        # (113 later READs of "Execution" Mem0 memories in one shopping bundle): the store's
        # DELETE ends it (released), not the end of the task that wrote it
        if state.kind in MEMORY_RECORD_KINDS:
            return False
        relations = adapter.sources_of(state.state_handle)
        if relations and all(r == 'COPY_OF' for r in relations.values()) and adapter.alive(relations):
            return True
        return _finished_execution_state(state, adapter)

    def reconstructability(self, state, adapter):
        relations = adapter.sources_of(state.state_handle)
        relation_types = set(relations.values())
        sources_alive = adapter.alive(relations)
        if relation_types and relation_types <= set(EXACT_DERIVED) and sources_alive:
            return 'exact'
        if state.kind in FULLY_COMPOSED and sources_alive:
            return 'exact'
        if state.kind in SNAPSHOT_KINDS:
            return 'impossible'
        if relation_types & set(LLM_DERIVED) and sources_alive:
            return 'inexact'
        if relation_types:
            return 'unknown'
        return 'impossible' if state.hints.volatile else 'unknown'

    def hints(self, state, adapter):
        """Recompute every policy field of state.hints in place and return it."""
        h = state.hints
        h.expected_reuse = self.reuse(state, adapter)
        h.priority = self.priority(state, adapter)
        h.discardable = self.discardable(state, adapter)
        h.reconstructability = self.reconstructability(state, adapter)
        reconstructable = h.reconstructability in ('exact', 'inexact')
        h.reconstruction_cost_s = state.write_cost_s if reconstructable else None
        h.sharing = len(state.users)
        return h


def _finished_execution_state(state, adapter):
    """An Execution state (single taxonomy state, not mixed) whose task has ended and that no
    other task used: nothing will need it again."""
    return (state.hints.taxonomy_state == 'Execution'
            and 'mixed' not in state.flags
            and state.task_id is not None
            and adapter.task_ended(state.task_id)
            and not (state.tasks - {state.task_id}))


class HistoryPolicy(RulesPolicy):
    """Reuse and priority at creation from other runs: table[(kind, taxonomy_state, volatile)] ->
    most common observed value. Later events (read, included, task end) still apply the rules,
    since they are facts, not guesses."""
    name = 'history'

    def __init__(self, table):
        self.table = table

    def _learned(self, state):
        """The training-table entry for this state; volatile=None is the entry over both."""
        key = (state.kind, state.hints.taxonomy_state)
        return self.table.get(key + (state.hints.volatile,)) or self.table.get(key + (None,))

    def reuse(self, state, adapter):
        by_rule = super().reuse(state, adapter)
        if by_rule == 'none':
            return by_rule
        learned = self._learned(state)
        return learned['reuse'] if learned and 'reuse' in learned else by_rule

    def priority(self, state, adapter):
        if 'retrieved' in state.flags or 'included' in state.flags:
            return 'high'
        learned = self._learned(state)
        return learned['priority'] if learned and 'priority' in learned else super().priority(state, adapter)


# ---- encoding ------------------------------------------------------------------------------
def _code(value, vocabulary, default=0):
    return vocabulary.index(value) if value in vocabulary else default


def _fields(h: Hints):
    """Every field any layout can encode, as small integers."""
    return dict(
        taxonomy_state=_code(h.taxonomy_state, TAXONOMY_STATES),
        volatile=int(bool(h.volatile)),
        reuse=_code(h.expected_reuse, REUSE),
        discardable=int(bool(h.discardable)),
        recon=_code(h.reconstructability, RECON),
        cost=bucket(h.reconstruction_cost_s, COST_BOUNDS),
        priority=_code(h.priority, PRIORITY, DEFAULT_PRIORITY_CODE),
        sharing=bucket(h.sharing, SHARE_BOUNDS),
        # PTE3 derived bits
        hi=int(h.priority == 'high'),
        soon=int(h.expected_reuse in ('next_turn', 'in_task')),
    )


# (field, bits) from the least significant bit up
FULL = (('taxonomy_state', 3), ('volatile', 1), ('reuse', 3), ('discardable', 1),
        ('recon', 2), ('cost', 2), ('priority', 2), ('sharing', 2))
PTE3 = (('hi', 1), ('soon', 1), ('discardable', 1))
LAYOUTS = {'full': FULL, 'pte3': PTE3}


def bits(layout):
    """Width of a layout's hint word in bits."""
    return sum(width for _, width in layout)


def pack(h: Hints, layout=FULL) -> int:
    """Hints -> hint word."""
    fields = _fields(h)
    word, shift = 0, 0
    for name, width in layout:
        value = fields[name]
        assert 0 <= value < (1 << width), (name, value)
        word |= value << shift
        shift += width
    return word


def unpack(word: int, layout=FULL) -> dict:
    """Hint word -> {field: integer code}."""
    out, shift = {}, 0
    for name, width in layout:
        out[name] = (word >> shift) & ((1 << width) - 1)
        shift += width
    return out
