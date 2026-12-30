"""The Adapter: builds the Action-State graph event by event and keeps the OS informed.

The Action-State graph has actions (LLM calls, memory operations, environment steps) and
states (units of data at API boundaries), joined by CREATE / READ / UPDATE / DELETE edges and
by derivation relations between states. Every Adapter call updates the graph in place and
recomputes the hints of only the states the event concerns; when a state's hint word (the
integer sent to the OS about that state, see hints.py) changes, the backend gets a create or
update at once. Nothing looks ahead, so the same code runs live (live.py / daemon.py) and in
replay.py.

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
from dataclasses import asdict

from agent_state_profiler.adapter import hints as H
from agent_state_profiler.adapter.backend import Backend
from agent_state_profiler.adapter.model import Action, Edge, Relation, StateObject

NS_PER_S = 1e9
NS_PER_US = 1e3
NS_PER_MS = 1e6


class Adapter:
    def __init__(self, backend=None, policy=None, layout=H.FULL, taxonomy_at_creation=None, composite=()):
        """taxonomy_at_creation(handle, kind) -> (taxonomy_state, volatile[, mixed]) or None: the
        taxonomy state known when a state is created (kinds fixed by definition, an oracle in
        replay, a framework's own typing). Default: Unknown until the run-time labeler's label
        arrives. composite: kinds whose taxonomy state is the mix of what they CONTAIN."""
        self.backend = backend or Backend(layout)
        self.policy = policy or H.RulesPolicy()
        self.layout = layout
        self.taxonomy_at_creation = taxonomy_at_creation
        self.composite = frozenset(composite)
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
        self.history = []                        # (t, handle, word) per hint word sent

    # ---- queries used by the policy ------------------------------------------------------
    def task_ended(self, task):
        return task is not None and task in self.ended_tasks

    def sources_of(self, handle):
        return self.sources.get(handle, {})

    def alive(self, handles):
        """True if every handle is a known state that has not been released."""
        return all(h in self.states and self.states[h].released_ns is None for h in handles)

    # ---- actions -------------------------------------------------------------------------
    def begin_action(self, action_id, op, agent_id=None, task_id=None, parent=None, t=None):
        t0 = self._enter()
        parent_action = self.actions.get(parent)
        if parent_action is not None:            # inherit what the caller did not say
            if task_id is None:
                task_id = parent_action.task_id
            if agent_id is None:
                agent_id = parent_action.agent_id
        elif task_id is None:
            task_id = self.done_count + 1        # runners that only mark task ends (episode_end)
        action = self.actions.get(action_id)
        if action is None:
            action = self.actions[action_id] = Action(action_id, op, agent_id, task_id, parent, start_ns=t)
        else:                                    # created earlier by a plan() or an access
            action.op = op
            action.agent_id = agent_id or action.agent_id
            if task_id is not None:
                action.task_id = task_id
            action.parent = parent
            action.start_ns = action.start_ns or t
        if parent is not None:
            self.children[parent].add(action_id)
        self._task_switch(action, t)
        self._tick(t0)
        return action

    def _task_switch(self, action, t):
        """An agent that starts an action of a new task has ended its previous task."""
        if action.task_id is None or action.agent_id is None:
            return
        previous = self.last_task.get(action.agent_id)
        if previous is not None and previous != action.task_id and previous not in self.ended_tasks:
            self.end_task(previous, t)
        self.last_task[action.agent_id] = action.task_id

    def end_action(self, action_id, status='ok', t=None, tokens=None):
        action = self.actions.get(action_id)
        if action is None:
            return
        t0 = self._enter()
        action.status, action.end_ns = status, t
        written = self.written.get(action_id, ())
        self._contains_reads(action_id, written, t)
        if written and action.start_ns is not None and t is not None:
            self._charge_write_cost(action, written, t, tokens)
        self._tick(t0)

    def _charge_write_cost(self, action, written, t, tokens):
        """Split the action's time and tokens evenly over the states it wrote."""
        share_s = (t - action.start_ns) / NS_PER_S / len(written)
        for handle in written:
            state = self.states.get(handle)
            if state is not None:
                state.write_cost_s = share_s
                state.write_tokens = round(tokens / len(written)) if tokens else None
                self._refresh(state, t)

    def _descendants(self, action_id):
        out, stack = set(), [action_id]
        while stack:
            for child in self.children.get(stack.pop(), ()):
                if child not in out:
                    out.add(child)
                    stack.append(child)
        return out

    def _contains_reads(self, action_id, written, t):
        """A state of a kind in H.CONTAINS_READS (memory context) that this action created
        CONTAINS what its descendant actions (the memory server's, across processes) READ."""
        containers = [h for h in written if h in self.states and self.states[h].kind in H.CONTAINS_READS]
        if not containers:
            return
        read = set()
        for descendant in self._descendants(action_id):
            read |= self.reads_by.get(descendant, set())
        contained = sorted(h for h in read
                           if h in self.states and self.states[h].kind not in H.CONTAINS_EXCLUDE)
        if not contained:
            return
        for container in containers:
            self.derive(container, [h for h in contained if h != container], 'CONTAINS', t=t)

    # ---- states --------------------------------------------------------------------------
    def _state(self, handle, kind, size, t, action):
        """The state for handle, created (with its fixed taxonomy state) if new."""
        state = self.states.get(handle)
        if state is None:
            state = self.states[handle] = StateObject(handle, kind or 'unknown', size or 0, created_ns=t,
                                                      task_id=action.task_id if action else None)
            self._fixed_taxonomy_state(state)
            if state.task_id is not None:
                self.by_task[state.task_id].add(handle)
        return state

    def access(self, action_id, handle, access, kind=None, size=None, scope='whole', pattern=None,
               phase='completed', t=None, ranges=None, location=None):
        t0 = self._enter()
        action = self.actions.get(action_id)
        if action is None:
            action = self.begin_action(action_id, 'unknown', t=t)
        state = self._state(handle, kind, size, t, action)
        if kind and state.kind == 'unknown':     # first seen as a derive target, kind now known
            state.kind = kind
            self._fixed_taxonomy_state(state)
            if kind in self.composite:
                self._mix(state, t, refresh=False)
        if location:
            state.hints.location = location
        if size:
            state.size = size
        planned = phase == 'planned'
        if planned:
            state.users.setdefault(action_id, 'planned')
        else:
            self._record_use(action, state, access, t)
        edge = Edge(f'E{len(self.edges)}', action_id, handle, access, scope=scope, phase=phase,
                    access_pattern=pattern or H.access_pattern(action.op, access), t_ns=t, ranges=ranges)
        self.edges.append(edge)
        self.backend.access(state, edge)
        if access == 'DELETE' and not planned:
            self.release(handle, t)
        else:
            self._refresh(state, t)
        self._tick(t0)
        return edge

    def _record_use(self, action, state, access, t):
        """A completed (not planned) access: who used the state, and the READ / write flags."""
        state.last_ns = t
        state.users[action.action_id] = 'used'
        if action.agent_id is not None:
            state.agents.add(action.agent_id)
        if action.task_id is not None:
            state.tasks.add(action.task_id)
        if access == 'READ':
            self.reads_by[action.action_id].add(state.state_handle)
            if state.first_use_ns is None:
                state.first_use_ns = t
            state.reads += 1
            state.flags.add('read')
            if (action.op or '').startswith(H.SEARCH_OPS):
                state.flags.add('retrieved')
        elif access in ('CREATE', 'UPDATE'):
            self.written[action.action_id].add(state.state_handle)

    def plan(self, action_id, handle, access, **kw):
        """A use the framework knows is coming (phase 'planned'): the OS can prefetch or keep."""
        return self.access(action_id, handle, access, phase='planned', **kw)

    def derive(self, target, sources, relation, t=None, kind=None):
        t0 = self._enter()
        if isinstance(sources, str):
            sources = [sources]
        sources = [s for s in sources if s]
        target_state = self.states.get(target)
        if target_state is None:
            target_state = self._state(target, kind, 0, t, None)
        for source in sources:
            if source in self.sources[target]:
                continue
            self.sources[target][source] = relation
            self.targets[source].add(target)
            self.relations.append(Relation(f'R{len(self.relations)}', source, target, relation))
            source_state = self.states.get(source)
            if source_state is not None and relation == 'CONTAINS':
                source_state.flags.add('included')
                if source_state.first_use_ns is None:
                    source_state.first_use_ns = t
                self._refresh(source_state, t)
        if relation == 'CONTAINS' and target_state.kind in self.composite:
            self._mix(target_state, t, refresh=False)
        self._refresh(target_state, t)
        self._tick(t0)

    # ---- taxonomy states: one writer, priority fixed > label > mix --------------------------
    # fixed: by definition of the kind (configs/taxonomy/kind_taxonomy_states.json); label: the
    # run-time labeler (runtime_labeler.py, arrives after the state); mix: a container's
    # taxonomy state from what it CONTAINS (kinds in self.composite, from the same config).
    # A lower source never overwrites a higher one.
    TAXONOMY_SOURCES = {None: 0, 'mix': 1, 'label': 2, 'fixed': 3}

    def _write_taxonomy_state(self, state, taxonomy_state, volatile, mixed, source, t, refresh=True):
        """Set the taxonomy state unless a higher-priority source already set it; True if set."""
        if self.TAXONOMY_SOURCES[source] < self.TAXONOMY_SOURCES[state.taxonomy_src]:
            return False
        state.hints.taxonomy_state = taxonomy_state or 'Unknown'
        state.hints.volatile = bool(volatile)
        if mixed:                                # mixed: no rules that assume one taxonomy state
            state.flags.add('mixed')
        else:
            state.flags.discard('mixed')
        state.taxonomy_src, state.taxonomy_ns = source, t
        if refresh and state.word is not None:
            if state.released_ns is not None or state.hints.expected_reuse == 'none':
                self.late_labels += 1            # no longer used: keep it in the graph, tell no one
            else:
                self._refresh(state, t)
        return True

    def _fixed_taxonomy_state(self, state):
        if not self.taxonomy_at_creation:
            return
        known = self.taxonomy_at_creation(state.state_handle, state.kind)
        if known:
            mixed = len(known) > 2 and known[2]
            self._write_taxonomy_state(state, known[0], known[1], mixed, 'fixed', state.created_ns,
                                       refresh=False)

    def set_taxonomy_state(self, handle, taxonomy_state, volatile=False, mixed=False, t=None, info=None):
        """The labeler labeled this state: update its hint word, then the containers that
        are still to be used (a prompt already sent gains nothing from a taxonomy state)."""
        t0 = self._enter()
        state = self.states.get(handle)
        if state is None:
            state = self._state(handle, None, 0, t, None)
        if self._write_taxonomy_state(state, taxonomy_state, volatile, mixed, 'label', t):
            state.label_ns = t
            if info:
                state.taxonomy_info = info
        for target in list(self.targets.get(handle, ())):
            container = self.states.get(target)
            if container is not None and self._unused_container_of(container, handle):
                self._mix(container, t)
        self._tick(t0)

    def _unused_container_of(self, container, handle):
        return (container.kind in self.composite
                and self.sources[container.state_handle].get(handle) == 'CONTAINS'
                and container.first_use_ns is None
                and container.reads == 0)

    def _mix(self, container, t, refresh=True):
        """Taxonomy state of a container = byte-weighted majority of the taxonomy states of what
        it contains; volatile if any part is."""
        votes, volatile = {}, False
        for source, relation in self.sources[container.state_handle].items():
            part = self.states.get(source)
            if relation != 'CONTAINS' or part is None or part.hints.taxonomy_state == 'Unknown':
                continue
            part_state = part.hints.taxonomy_state
            votes[part_state] = votes.get(part_state, 0) + max(part.size or 0, 1)
            volatile = volatile or part.hints.volatile
        if votes:
            majority = _first_max(votes)
            self._write_taxonomy_state(container, majority, volatile, len(votes) > 1, 'mix', t,
                                       refresh=refresh)

    def label_timing(self, kinds=None):
        """Did the labeler's label arrive before the state's first use (first READ, or
        inclusion into a container)? That is when a taxonomy state can change a hint.

        kinds: the kinds the labeler labels (by_content). Their states that never got a label
        (queue still full at the end, every call failed) count as 'unlabeled' and stay in the
        denominator: a labeler that falls behind must not look better for it.
        frac_before_first_use = labeled before first use / used states (labeled or not);
        frac_before_first_use_of_labeled = the same over labeled states only."""
        keys = ('labeled', 'before_first_use', 'after_first_use', 'never_used', 'unlabeled_used',
                'unlabeled_unused')
        by_kind = {}
        for state in self.states.values():
            if state.label_ns is None and not (kinds and state.kind in kinds):
                continue
            counts = by_kind.setdefault(state.kind, dict.fromkeys(keys, 0))
            counts[_label_timing_bucket(state)] += 1
            if state.label_ns is not None:
                counts['labeled'] += 1
        total = {k: sum(counts[k] for counts in by_kind.values()) for k in keys}
        labeled_used = total['before_first_use'] + total['after_first_use']
        used = labeled_used + total['unlabeled_used']
        total['frac_before_first_use'] = round(total['before_first_use'] / used, 3) if used else None
        total['frac_before_first_use_of_labeled'] = (round(total['before_first_use'] / labeled_used, 3)
                                                     if labeled_used else None)
        total['late_labels_not_sent'] = self.late_labels
        return dict(total=total, by_kind=by_kind)

    def end_task(self, task, t=None):
        if task is None or task in self.ended_tasks:
            return
        if isinstance(task, int):
            self.done_count = max(self.done_count, task)
        t0 = self._enter()
        self.ended_tasks.add(task)
        for handle in list(self.by_task.get(task, ())):
            state = self.states.get(handle)
            if state is not None and state.released_ns is None:
                self._refresh(state, t)
        self._tick(t0)

    def release(self, handle, t=None):
        state = self.states.get(handle)
        if state is None or state.released_ns is not None:
            return
        state.released_ns = t
        self.backend.release(state)
        for target in self.targets.get(handle, ()):     # their reconstructability may change
            derived = self.states.get(target)
            if derived is not None and derived.released_ns is None:
                self._refresh(derived, t)

    # ---- hints -> OS -----------------------------------------------------------------------
    def _refresh(self, state, t):
        """Recompute the state's hints; send create (first word) or update if the word changed."""
        if state.released_ns is not None:
            return
        self.policy.hints(state, self)
        word = H.pack(state.hints, self.layout)
        if word == state.word:
            return
        first = state.word is None
        state.word = word
        state.hint_updates += 1
        self.history.append((t, state.state_handle, word))
        if first:
            self.backend.create(state, word)
        else:
            self.backend.update(state, word)

    # processing time per event: only the outermost call is timed, so an event whose handling
    # calls another public method (access -> begin_action, end_action -> derive) counts once
    def _enter(self):
        self._depth += 1
        return time.perf_counter_ns()

    def _tick(self, t0):
        self._depth -= 1
        if self._depth == 0:
            self.event_ns.append(time.perf_counter_ns() - t0)

    # ---- output ----------------------------------------------------------------------------
    def graph(self):
        """The current graph, same schema as state_graph.json's graph section."""
        return dict(actions=[asdict(a) for a in self.actions.values()],
                    states=[o.to_dict() for o in self.states.values()],
                    edges=[asdict(e) for e in self.edges],
                    relations=[asdict(r) for r in self.relations])

    def close(self):
        """Close the backend; its stats plus graph size and adapter time per event."""
        out = self.backend.close()
        out.update(events=len(self.event_ns), states=len(self.states), edges=len(self.edges),
                   hint_updates=sum(o.hint_updates for o in self.states.values()),
                   adapter_us=_event_time_summary(self.event_ns))
        return out


def _first_max(votes):
    """The key with the largest value; the first inserted wins a tie."""
    return max(votes.items(), key=lambda item: item[1])[0]


def _label_timing_bucket(state):
    if state.label_ns is None:
        return 'unlabeled_used' if state.first_use_ns is not None else 'unlabeled_unused'
    if state.first_use_ns is None:
        return 'never_used'
    return 'before_first_use' if state.label_ns <= state.first_use_ns else 'after_first_use'


def _event_time_summary(event_ns):
    """p50 / p99 per event in microseconds and the total in milliseconds; None without events."""
    if not event_ns:
        return None
    ordered = sorted(event_ns)
    return dict(p50=ordered[len(ordered) // 2] / NS_PER_US,
                p99=ordered[int(len(ordered) * .99)] / NS_PER_US,
                total_ms=sum(ordered) / NS_PER_MS)
