"""The adapter: builds the Action-State graph event by event and keeps the OS informed.

Every call updates the graph in place and recomputes the hints of only the states the event
concerns; when a state's encoded descriptor changes, the backend gets create/update at once.
Nothing looks ahead, so the same code runs live (live.py / daemon.py) and in replay.py.

    a = Adapter(LogBackend('requests.jsonl'))
    a.begin_action('A1', 'mem0.search', agent_id='s1', task_id=3)
    a.access('A1', 'mem0:memory:42', 'READ', kind='mem0.memory', size=120)
    a.plan('A2', 'runner:prompt:x', 'READ')         # a use announced before it happens
    a.derive('runner:memory_context:c', ['mem0:memory:42'], 'CONTAINS')
    a.end_action('A1')
    a.end_task(3)
    a.release('mem0:memory:42')
    a.close()

Cost per event: O(states the event touches) plus, at a task end, O(states of that task).
"""
import time
from collections import defaultdict

from agent_state_profiler.adapter import hints as H
from agent_state_profiler.adapter.backend import Backend
from agent_state_profiler.adapter.model import Action, Edge, Relation, StateObject


class Adapter:
    def __init__(self, backend=None, policy=None, layout=H.FULL, taxonomy_at_creation=None, composite=()):
        """taxonomy_at_creation(handle, kind) -> (taxonomy_state, volatile[, mixed]) or None: the
        taxonomy state known when a state is created (kinds fixed by definition, an oracle in replay,
        a framework's own typing). Default: Unknown until the run-time labeler's label arrives."""
        self.backend = backend or Backend(layout)
        self.policy = policy or H.RulesPolicy()
        self.layout = layout
        self.taxonomy_at_creation = taxonomy_at_creation
        self.composite = frozenset(composite)    # kinds whose taxonomy state is the mix of what they contain
        self.late_labels = 0                      # labels that arrived when the state was no longer used
        self.actions, self.states = {}, {}
        self.edges, self.relations = [], []
        self.sources = defaultdict(dict)         # target -> {source: relation}
        self.targets = defaultdict(set)          # source -> targets
        self.by_task = defaultdict(set)          # task -> handles created in it
        self.ended_tasks = set()
        self.last_task = {}                      # agent -> task it last ran
        self.done_count = 0                      # tasks ended without ids from the framework
        self.written = defaultdict(set)          # action -> handles it created / updated
        self.children = defaultdict(set)         # action -> child actions (local and remote parent)
        self.reads_by = defaultdict(set)         # action -> handles it READ
        self._depth = 0                          # nesting of timed calls (_enter / _tick)
        self.event_ns = []                       # processing time per event (adapter overhead)
        self.history = []                        # (t, handle, word) per descriptor sent

    # ---- queries used by the policy
    def task_ended(self, task):
        return task is not None and task in self.ended_tasks

    def sources_of(self, handle):
        return self.sources.get(handle, {})

    def alive(self, handles):
        return all(h in self.states and self.states[h].released_ns is None for h in handles)

    # ---- actions
    def begin_action(self, action_id, op, agent_id=None, task_id=None, parent=None, t=None):
        t0 = self._enter()
        if task_id is None and parent in self.actions:
            task_id = self.actions[parent].task_id
        if agent_id is None and parent in self.actions:
            agent_id = self.actions[parent].agent_id
        if task_id is None and parent not in self.actions:
            task_id = self.done_count + 1        # runners that only mark task ends (episode_end)
        a = self.actions.get(action_id)
        if a is None:
            a = self.actions[action_id] = Action(action_id, op, agent_id, task_id, parent, start_ns=t)
        else:                                   # created earlier by a plan() or an access
            a.op, a.agent_id, a.task_id, a.parent = op, agent_id or a.agent_id, task_id if task_id is not None else a.task_id, parent
            a.start_ns = a.start_ns or t
        if parent is not None:
            self.children[parent].add(action_id)
        self._task_switch(a, t)
        self._tick(t0)
        return a

    def _task_switch(self, a, t):
        if a.task_id is None or a.agent_id is None:
            return
        prev = self.last_task.get(a.agent_id)
        if prev is not None and prev != a.task_id and prev not in self.ended_tasks:
            self.end_task(prev, t)
        self.last_task[a.agent_id] = a.task_id

    def end_action(self, action_id, status='ok', t=None, tokens=None):
        a = self.actions.get(action_id)
        if a is None:
            return
        t0 = self._enter()
        a.status, a.end_ns = status, t
        out = self.written.get(action_id, ())
        self._contains_reads(action_id, out, t)
        if out and a.start_ns is not None and t is not None:
            share = (t - a.start_ns) / 1e9 / len(out)
            for h in out:
                o = self.states.get(h)
                if o is not None:
                    o.write_cost_s = share
                    o.write_tokens = round(tokens / len(out)) if tokens else None
                    self._refresh(o, t)
        self._tick(t0)

    def _descendants(self, action_id):
        out, stack = set(), [action_id]
        while stack:
            for c in self.children.get(stack.pop(), ()):
                if c not in out:
                    out.add(c)
                    stack.append(c)
        return out

    def _contains_reads(self, action_id, written, t):
        """A state of a kind in H.CONTAINS_READS (memory context) that this action created
        CONTAINS what its descendant actions (the memory server's, across processes) READ."""
        targets = [h for h in written if h in self.states and self.states[h].kind in H.CONTAINS_READS]
        if not targets:
            return
        srcs = set()
        for d in self._descendants(action_id):
            srcs |= self.reads_by.get(d, set())
        srcs = sorted(s for s in srcs if s in self.states and self.states[s].kind not in H.CONTAINS_EXCLUDE)
        for h in targets:
            if srcs:
                self.derive(h, [s for s in srcs if s != h], 'CONTAINS', t=t)

    # ---- states
    def _state(self, handle, kind, size, t, action):
        o = self.states.get(handle)
        if o is None:
            o = self.states[handle] = StateObject(handle, kind or 'unknown', size or 0, created_ns=t,
                                                  task_id=action.task_id if action else None)
            self._fixed_taxonomy_state(o)
            if o.task_id is not None:
                self.by_task[o.task_id].add(handle)
        return o

    def access(self, action_id, handle, access, kind=None, size=None, scope='whole', pattern=None,
               phase='completed', t=None, ranges=None, location=None):
        t0 = self._enter()
        a = self.actions.get(action_id)
        if a is None:
            a = self.begin_action(action_id, 'unknown', t=t)
        o = self._state(handle, kind, size, t, a)
        if kind and o.kind == 'unknown':         # first seen as a derive target, kind now known
            o.kind = kind
            self._fixed_taxonomy_state(o)
            if kind in self.composite:
                self._mix(o, t, refresh=False)
        if location:
            o.hints.location = location
        if size:
            o.size = size
        planned = phase == 'planned'
        if not planned:
            o.last_ns = t
            o.users[action_id] = 'used'
            if a.agent_id is not None:
                o.agents.add(a.agent_id)
            if a.task_id is not None:
                o.tasks.add(a.task_id)
            if access == 'READ':
                self.reads_by[action_id].add(handle)
                if o.first_use_ns is None:
                    o.first_use_ns = t
                o.reads += 1
                o.flags.add('read')
                if (a.op or '').startswith(H.SEARCH_OPS):
                    o.flags.add('retrieved')
            elif access in ('CREATE', 'UPDATE'):
                self.written[action_id].add(handle)
        else:
            o.users.setdefault(action_id, 'planned')
        e = Edge(f'E{len(self.edges)}', action_id, handle, access, scope=scope, phase=phase,
                 access_pattern=pattern or H.access_pattern(a.op, access), t_ns=t, ranges=ranges)
        self.edges.append(e)
        self.backend.access(o, e)
        if access == 'DELETE' and not planned:
            self.release(handle, t)
        else:
            self._refresh(o, t)
        self._tick(t0)
        return e

    def plan(self, action_id, handle, access, **kw):
        """A use the framework knows is coming (phase 'planned'): the OS can prefetch or keep."""
        return self.access(action_id, handle, access, phase='planned', **kw)

    def derive(self, target, sources, relation, t=None, kind=None):
        t0 = self._enter()
        sources = [s for s in ([sources] if isinstance(sources, str) else sources) if s]
        o = self.states.get(target)
        if o is None:
            o = self._state(target, kind, 0, t, None)
        for s in sources:
            if s in self.sources[target]:
                continue
            self.sources[target][s] = relation
            self.targets[s].add(target)
            self.relations.append(Relation(f'R{len(self.relations)}', s, target, relation))
            src = self.states.get(s)
            if src is not None and relation == 'CONTAINS':
                src.flags.add('included')
                if src.first_use_ns is None:
                    src.first_use_ns = t
                self._refresh(src, t)
        if relation == 'CONTAINS' and o.kind in self.composite:
            self._mix(o, t, refresh=False)
        self._refresh(o, t)
        self._tick(t0)

    # ---- taxonomy states: one writer, priority fixed > label > mix
    # fixed: by definition of the kind (configs/taxonomy/kind_taxonomy_states.json); label: the run-time
    # labeler (runtime_labeler.py, arrives after the state); mix: a container's taxonomy state from what it
    # CONTAINS (kinds in self.composite, from the same config). A lower source never overwrites
    # a higher one.
    TAXONOMY_SOURCES = {None: 0, 'mix': 1, 'label': 2, 'fixed': 3}

    def _write_taxonomy_state(self, o, taxonomy_state, volatile, mixed, source, t, refresh=True):
        if self.TAXONOMY_SOURCES[source] < self.TAXONOMY_SOURCES[o.taxonomy_src]:
            return False
        o.hints.taxonomy_state, o.hints.volatile = taxonomy_state or 'Unknown', bool(volatile)
        (o.flags.add if mixed else o.flags.discard)('mixed')      # mixed: no rules that assume one taxonomy state
        o.taxonomy_src, o.taxonomy_ns = source, t
        if refresh and o.word is not None:
            if o.released_ns is not None or o.hints.expected_reuse == 'none':
                self.late_labels += 1          # no longer used: keep it in the graph, tell no one
            else:
                self._refresh(o, t)
        return True

    def _fixed_taxonomy_state(self, o):
        c = self.taxonomy_at_creation(o.state_handle, o.kind) if self.taxonomy_at_creation else None
        if c:
            self._write_taxonomy_state(o, c[0], c[1], len(c) > 2 and c[2], 'fixed', o.created_ns, refresh=False)

    def set_taxonomy_state(self, handle, taxonomy_state, volatile=False, mixed=False, t=None, info=None):
        """The labeler labeled this state: update its descriptor, then the containers that
        are still to be used (a prompt already sent gains nothing from a taxonomy state)."""
        t0 = self._enter()
        o = self.states.get(handle)
        if o is None:
            o = self._state(handle, None, 0, t, None)
        if self._write_taxonomy_state(o, taxonomy_state, volatile, mixed, 'label', t):
            o.label_ns = t
            if info:
                o.taxonomy_info = info
        for tgt in list(self.targets.get(handle, ())):
            x = self.states.get(tgt)
            if x is not None and x.kind in self.composite and self.sources[tgt].get(handle) == 'CONTAINS' \
                    and x.first_use_ns is None and x.reads == 0:
                self._mix(x, t)
        self._tick(t0)

    def _mix(self, x, t, refresh=True):
        """Taxonomy state of a container = byte-weighted majority of the taxonomy states of what it contains."""
        votes, vol = {}, False
        for src, rel in self.sources[x.state_handle].items():
            s = self.states.get(src)
            if rel != 'CONTAINS' or s is None or s.hints.taxonomy_state == 'Unknown':
                continue
            votes[s.hints.taxonomy_state] = votes.get(s.hints.taxonomy_state, 0) + max(s.size or 0, 1)
            vol = vol or s.hints.volatile
        if votes:
            self._write_taxonomy_state(x, max(votes.items(), key=lambda kv: kv[1])[0], vol, len(votes) > 1, 'mix', t,
                              refresh=refresh)

    def label_timing(self, kinds=None):
        """Did the labeler's label arrive before the state's first use (first READ, or
        inclusion into a container)? That is when a taxonomy state can change a hint.

        kinds: the kinds the labeler labels (by_content). Their states that never got a label
        (queue still full at the end, every call failed) count as 'unlabeled' and stay in the
        denominator: a labeler that falls behind must not look better for it.
        frac_before_first_use = labeled before first use / used states (labeled or not);
        frac_before_first_use_of_labeled = the same over labeled states only."""
        keys = ('labeled', 'before_first_use', 'after_first_use', 'never_used', 'unlabeled_used', 'unlabeled_unused')
        out = {}
        for o in self.states.values():
            if o.label_ns is None and not (kinds and o.kind in kinds):
                continue
            d = out.setdefault(o.kind, dict.fromkeys(keys, 0))
            if o.label_ns is None:
                d['unlabeled_used' if o.first_use_ns is not None else 'unlabeled_unused'] += 1
                continue
            d['labeled'] += 1
            if o.first_use_ns is None:
                d['never_used'] += 1
            elif o.label_ns <= o.first_use_ns:
                d['before_first_use'] += 1
            else:
                d['after_first_use'] += 1
        tot = {k: sum(d[k] for d in out.values()) for k in keys}
        lab_used = tot['before_first_use'] + tot['after_first_use']
        used = lab_used + tot['unlabeled_used']
        tot['frac_before_first_use'] = round(tot['before_first_use'] / used, 3) if used else None
        tot['frac_before_first_use_of_labeled'] = round(tot['before_first_use'] / lab_used, 3) if lab_used else None
        tot['late_labels_not_sent'] = self.late_labels
        return dict(total=tot, by_kind=out)

    def end_task(self, task, t=None):
        if task is None or task in self.ended_tasks:
            return
        if isinstance(task, int):
            self.done_count = max(self.done_count, task)
        t0 = self._enter()
        self.ended_tasks.add(task)
        for h in list(self.by_task.get(task, ())):
            o = self.states.get(h)
            if o is not None and o.released_ns is None:
                self._refresh(o, t)
        self._tick(t0)

    def release(self, handle, t=None):
        o = self.states.get(handle)
        if o is None or o.released_ns is not None:
            return
        o.released_ns = t
        self.backend.release(o)
        for tgt in self.targets.get(handle, ()):       # their reconstructability may change
            x = self.states.get(tgt)
            if x is not None and x.released_ns is None:
                self._refresh(x, t)

    # ---- hints -> OS
    def _refresh(self, o, t):
        if o.released_ns is not None:
            return
        self.policy.hints(o, self)
        word = H.pack(o.hints, self.layout)
        if word == o.word:
            return
        first = o.word is None
        o.word = word
        o.hint_updates += 1
        self.history.append((t, o.state_handle, word))
        (self.backend.create if first else self.backend.update)(o, word)

    # processing time per event: only the outermost call is timed, so an event whose handling
    # calls another public method (access -> begin_action, end_action -> derive) counts once
    def _enter(self):
        self._depth += 1
        return time.perf_counter_ns()

    def _tick(self, t0):
        self._depth -= 1
        if self._depth == 0:
            self.event_ns.append(time.perf_counter_ns() - t0)

    # ---- output
    def graph(self):
        """The current graph, same schema as state_graph.json's graph section."""
        from dataclasses import asdict
        return dict(actions=[asdict(a) for a in self.actions.values()],
                    states=[o.to_dict() for o in self.states.values()],
                    edges=[asdict(e) for e in self.edges],
                    relations=[asdict(r) for r in self.relations])

    def close(self):
        out = self.backend.close()
        ev = sorted(self.event_ns)
        out.update(events=len(ev), states=len(self.states), edges=len(self.edges),
                   hint_updates=sum(o.hint_updates for o in self.states.values()),
                   adapter_us=dict(p50=ev[len(ev) // 2] / 1e3, p99=ev[int(len(ev) * .99)] / 1e3,
                                   total_ms=sum(ev) / 1e6) if ev else None)
        return out
