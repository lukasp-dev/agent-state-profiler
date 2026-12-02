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
    def __init__(self, backend=None, policy=None, layout=H.FULL, classify=None):
        """classify(handle, kind) -> (cls, volatile[, mixed]) or None: the run-time classifier (fixed
        classes per kind, a label cache, a framework's own typing). Default: Unknown."""
        self.backend = backend or Backend(layout)
        self.policy = policy or H.RulesPolicy()
        self.layout = layout
        self.classify = classify
        self.actions, self.states = {}, {}
        self.edges, self.relations = [], []
        self.sources = defaultdict(dict)         # target -> {source: relation}
        self.targets = defaultdict(set)          # source -> targets
        self.by_task = defaultdict(set)          # task -> handles created in it
        self.ended_tasks = set()
        self.last_task = {}                      # agent -> task it last ran
        self.done_count = 0                      # tasks ended without ids from the framework
        self.written = defaultdict(set)          # action -> handles it created / updated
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
        t0 = time.perf_counter_ns()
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
        t0 = time.perf_counter_ns()
        a = self.actions.get(action_id)
        if a is None:
            return
        a.status, a.end_ns = status, t
        out = self.written.get(action_id, ())
        if out and a.start_ns is not None and t is not None:
            share = (t - a.start_ns) / 1e9 / len(out)
            for h in out:
                o = self.states.get(h)
                if o is not None:
                    o.write_cost_s = share
                    o.write_tokens = round(tokens / len(out)) if tokens else None
                    self._refresh(o, t)
        self._tick(t0)

    # ---- states
    def _state(self, handle, kind, size, t, action):
        o = self.states.get(handle)
        if o is None:
            o = self.states[handle] = StateObject(handle, kind or 'unknown', size or 0, created_ns=t,
                                                  task_id=action.task_id if action else None)
            if self.classify:
                c = self.classify(handle, o.kind)
                if c:
                    o.hints.cls, o.hints.volatile = c[0] or 'Unknown', bool(c[1])
                    if len(c) > 2 and c[2]:
                        o.flags.add('mixed')       # several classes: no single-class rules
            if o.task_id is not None:
                self.by_task[o.task_id].add(handle)
        return o

    def access(self, action_id, handle, access, kind=None, size=None, scope='whole', pattern=None,
               phase='completed', t=None, ranges=None, location=None):
        t0 = time.perf_counter_ns()
        a = self.actions.get(action_id)
        if a is None:
            a = self.begin_action(action_id, 'unknown', t=t)
        o = self._state(handle, kind, size, t, a)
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
        t0 = time.perf_counter_ns()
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
                self._refresh(src, t)
        self._refresh(o, t)
        self._tick(t0)

    def end_task(self, task, t=None):
        if task is None or task in self.ended_tasks:
            return
        if isinstance(task, int):
            self.done_count = max(self.done_count, task)
        t0 = time.perf_counter_ns()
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

    def _tick(self, t0):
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
