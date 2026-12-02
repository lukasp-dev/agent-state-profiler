"""Hint vocabulary, online hint policies, and the bit encoding of a descriptor.

Online means: computed from what the adapter has seen so far (object kind, class, its
derivations, the current task, accesses up to now), never from the future. replay.py scores
these against the observed values in state_graph.json.

Policies
  RulesPolicy    hand-written rules per object kind and class (below)
  HistoryPolicy  per (kind, class, volatile): the most common observed value in other runs
                 (state_graph.json of training runs); falls back to RulesPolicy

Encoding (pack / unpack). The OS gets the descriptor as an integer:
  FULL  17 bits, one 32-bit word per state object (object table / descriptor)
  PTE3  3 bits, what fits in x86-64 PTE software-available bits 9-11 if hints were stored
        per page: [high priority][reused in task][discardable]
"""
from agent_state_profiler.adapter.model import Hints

CLASSES = ('Unknown', 'Semantic', 'Episodic', 'Procedural', 'Execution', 'Persona')
REUSE = ('unknown', 'next_turn', 'in_task', 'later_task', 'none')
RECON = ('unknown', 'exact', 'inexact', 'impossible')
PRIORITY = ('low', 'medium', 'high')
COST_BOUNDS = (0.01, 1.0, 10.0)        # seconds: bucket 0 < 10 ms <= 1 < 1 s <= 2 < 10 s <= 3
SHARE_BOUNDS = (2, 4, 8)               # actions: bucket 0 = 0-1, 1 = 2-3, 2 = 4-7, 3 = 8+

EXACT_DERIVED = ('COPY_OF', 'SPLIT_OF')
LLM_DERIVED = ('EXTRACTED_FROM', 'SUMMARY_OF')
FULLY_COMPOSED = {'runner.memory_context'}
SEARCH_OPS = ('mem0.search', 'memory.retrieval', 'hipporag.retrieve', 'letta.passage.list')
PROMPT_KINDS = {'runner.llm_prompt'}
# memory records: reuse / priority at creation by class (before any access says more)
CLASS_REUSE = {'Execution': 'in_task', 'Procedural': 'in_task', 'Semantic': 'later_task',
               'Episodic': 'later_task', 'Persona': 'later_task'}
CLASS_PRIORITY = {'Execution': 'high', 'Procedural': 'high', 'Persona': 'high',
                  'Semantic': 'medium', 'Episodic': 'low'}


def bucket(x, bounds):
    if x is None:
        return 0
    for i, b in enumerate(bounds):
        if x < b:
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
    name = 'rules'

    def reuse(self, o, a):
        if o.released_ns is not None:
            return 'none'
        task_over = a.task_ended(o.task_id)
        if o.kind in PROMPT_KINDS:                      # one call reads it, the next prompt is new
            return 'none' if 'read' in o.flags else 'next_turn'
        if o.kind == 'runner.llm_completion':           # the next prompts of this task carry it
            return 'none' if task_over else 'in_task'
        if o.kind == 'runner.memory_chunk':             # the memory backend reads it right away
            return 'none' if 'read' in o.flags else 'next_turn'
        if o.kind in FULLY_COMPOSED:                    # goes into the next prompt
            return 'none' if 'included' in o.flags else 'next_turn'
        r = CLASS_REUSE.get(o.hints.cls, 'unknown')
        if r == 'in_task' and task_over:
            return 'none'
        return r

    def priority(self, o, a):
        if o.kind in PROMPT_KINDS or o.kind in FULLY_COMPOSED or o.kind == 'runner.llm_completion':
            return 'high'
        if 'retrieved' in o.flags or 'included' in o.flags:
            return 'high'
        if o.kind == 'runner.memory_chunk':
            return 'medium'
        return CLASS_PRIORITY.get(o.hints.cls, 'medium')

    def discardable(self, o, a):
        rels = a.sources_of(o.state_handle)
        if rels and all(r == 'COPY_OF' for r in rels.values()) and a.alive(rels):
            return True
        return o.hints.cls == 'Execution' and 'mixed' not in o.flags and o.task_id is not None \
            and a.task_ended(o.task_id) and not (o.tasks - {o.task_id})

    def reconstructability(self, o, a):
        rels = a.sources_of(o.state_handle)
        kinds = set(rels.values())
        if kinds and kinds <= set(EXACT_DERIVED) and a.alive(rels):
            return 'exact'
        if o.kind in FULLY_COMPOSED and a.alive(rels):
            return 'exact'
        if kinds & set(LLM_DERIVED) and a.alive(rels):
            return 'inexact'
        if o.kind == 'runner.llm_completion':
            return 'impossible'
        if kinds:
            return 'unknown'
        return 'impossible' if o.hints.volatile else 'unknown'

    def hints(self, o, a):
        h = o.hints
        h.expected_reuse = self.reuse(o, a)
        h.priority = self.priority(o, a)
        h.discardable = self.discardable(o, a)
        h.reconstructability = self.reconstructability(o, a)
        h.reconstruction_cost_s = o.write_cost_s if h.reconstructability in ('exact', 'inexact') else None
        h.sharing = len(o.users)
        return h


class HistoryPolicy(RulesPolicy):
    """Reuse and priority at creation from other runs: table[(kind, cls, volatile)] ->
    most common observed value. Later events (read, included, task end) still apply the rules,
    since they are facts, not guesses."""
    name = 'history'

    def __init__(self, table):
        self.table = table

    def reuse(self, o, a):
        r = super().reuse(o, a)
        if r == 'none':
            return r
        t = self.table.get((o.kind, o.hints.cls, o.hints.volatile)) or self.table.get((o.kind, o.hints.cls, None))
        return t['reuse'] if t and 'reuse' in t else r

    def priority(self, o, a):
        if 'retrieved' in o.flags or 'included' in o.flags:
            return 'high'
        t = self.table.get((o.kind, o.hints.cls, o.hints.volatile)) or self.table.get((o.kind, o.hints.cls, None))
        return t['priority'] if t and 'priority' in t else super().priority(o, a)


# ---- encoding -----------------------------------------------------------------------------
def _fields(h: Hints):
    return dict(
        cls=CLASSES.index(h.cls) if h.cls in CLASSES else 0,
        location=1 if h.location == 'external' else 0,
        volatile=int(bool(h.volatile)),
        reuse=REUSE.index(h.expected_reuse) if h.expected_reuse in REUSE else 0,
        discardable=int(bool(h.discardable)),
        recon=RECON.index(h.reconstructability) if h.reconstructability in RECON else 0,
        cost=bucket(h.reconstruction_cost_s, COST_BOUNDS),
        priority=PRIORITY.index(h.priority) if h.priority in PRIORITY else 1,
        sharing=bucket(h.sharing, SHARE_BOUNDS),
        # PTE3 derived bits
        hi=int(h.priority == 'high'),
        soon=int(h.expected_reuse in ('next_turn', 'in_task')),
    )


FULL = (('cls', 3), ('location', 1), ('volatile', 1), ('reuse', 3), ('discardable', 1),
        ('recon', 2), ('cost', 2), ('priority', 2), ('sharing', 2))
PTE3 = (('hi', 1), ('soon', 1), ('discardable', 1))
LAYOUTS = {'full': FULL, 'pte3': PTE3}


def bits(layout):
    return sum(b for _, b in layout)


def pack(h: Hints, layout=FULL) -> int:
    f, word, shift = _fields(h), 0, 0
    for name, b in layout:
        v = f[name]
        assert 0 <= v < (1 << b), (name, v)
        word |= v << shift
        shift += b
    return word


def unpack(word: int, layout=FULL) -> dict:
    out, shift = {}, 0
    for name, b in layout:
        out[name] = (word >> shift) & ((1 << b) - 1)
        shift += b
    return out
