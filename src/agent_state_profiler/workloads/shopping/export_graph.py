"""Action–State graph of one shopping run from its retained Python objects and memory ids.

Runs after the shopping runner finishes (workloads/shopping/run.py starts it, then report.py),
or by hand on a finished run directory:

    ASP_OUT=<run dir> python -m agent_state_profiler.workloads.shopping.export_graph

It maps only what the trace observed (the runner's retained objects, WebShop sessions, Mem0
records in Qdrant, serialized memory chunks, task and result files) and never fabricates
steps. Writes into the run directory:

  trace.jsonl        every trace-*.jsonl event, ordered by wall-clock start
  graph.json         actions, states (with versions), action->state edges, state->state
                     relations, runtime bindings
  state_snapshots/   each version of each state's value (S<n>-v<k>.json)
  actions.csv        one row per action: states read, states created / updated
  graph.mmd          the whole graph as a Mermaid flowchart
  graph_views/       the same graph per product episode (setup.mmd, product-<n>.mmd)

State ids (S1, S2, ...) are display ids of this export, numbered in order of first sighting.
Concurrent actions are ordered by start timestamp, not by asserted causal order.
"""
import csv
import functools
import hashlib
import json
from pathlib import Path

from agent_state_profiler.paths import arena, out_dir

NOT_INSTRUMENTED = 'preexisting / first observed; creator not instrumented'
RETENTION_NOTE = 'last observation is a lower bound; no deletion inferred from action end'
SESSION_DEFINITION = 'one official bundled shopping task, all internal product episodes'
MERMAID_LABEL_CHARS = 65
VIEW_LABEL_CHARS = 55

# What each object of run_episode's frame (trace.episode_locals) is.
EPISODE_OBJECT_ROLES = {
    'conversation': 'retained conversation representation; each replacement list is distinct',
    'input_messages': 'cloned message dictionaries + current prompt; retained in turn_record.input_messages',
    'observation': 'agent-side JSON-decoded observation; distinct from environment authority',
    'turns': 'append-only runner turn records, including observation and input_messages',
}
# conversation and prompt lists are replaced / copied (a new state per length), turns is appended.
REPLACED_LISTS = {'conversation', 'input_messages'}
UPSTREAM_SESSION_ROLE = ('authoritative local shopping environment: page, selected ASIN, options, goal, done, '
                         'action counters')


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def load_events(out):
    events = []
    for path in out.glob('trace-*.jsonl'):
        for line in path.read_text().splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    events.sort(key=lambda e: e['time_ns'])
    return events


def _context(e):
    return e.get('context') or {}


def _upstream_location(snapshot):
    return f'SimServer.user_sessions[{snapshot["upstream_session"]}] / env_idx={snapshot["env_idx"]}'


@functools.lru_cache(maxsize=None)
def _runner_source_lines():
    return (arena() / 'run_shopping.py').read_text().splitlines()


class GraphExport:
    """Builds the graph while walking the events in order."""

    def __init__(self, out, events):
        self.out, self.events = out, events
        self.session = next((e['session_id'] for e in events), None)
        self.actions = {}            # action id -> action record
        self.states = {}             # S<n> -> state record
        self.edges = []              # {'action_id', 'state_id', 'access'}
        self.relations = []          # {'source', 'target', 'type', 'evidence'}
        self.state_keys = {}         # identity key -> S<n>
        self.starts = {}             # action id -> its action_start event
        self.last_chunk = {}         # action id -> chunk state it read
        self.chunks_by_digest = {}   # sha256 of a chunk -> first state holding it
        self.last_retention = {}     # (pid, episode) -> action that last replaced the conversation
        self.history_lengths = {}    # (pid, episode) -> length of runner turns at the last snapshot
        self.seen_checkpoints = set()
        self.task_state = None

    # ------------------------------------------------------------ graph primitives
    def state(self, key, location, role, value, event, action=None, access='CREATE', python_id=None):
        """The state for identity `key` (created at first sighting); a new version and snapshot
        file when its value changed; an edge from `action` when given."""
        if key not in self.state_keys:
            state_id = 'S' + str(len(self.state_keys) + 1)
            self.state_keys[key] = state_id
            self.states[state_id] = {
                'state_id': state_id, 'storage': location, 'role': role,
                'created_or_first_observed_ns': event['time_ns'], 'creation': action or NOT_INSTRUMENTED,
                'python_id': python_id, 'last_observed_ns': event['time_ns'], 'retention': RETENTION_NOTE,
                'versions': []}
        state_id = self.state_keys[key]
        record = self.states[state_id]
        record['last_observed_ns'] = event['time_ns']
        digest = sha256(json.dumps(value, sort_keys=True, ensure_ascii=False))
        if not record['versions'] or record['versions'][-1]['sha256'] != digest:
            self._add_version(record, value, digest, event)
        if action:
            self.edge(action, state_id, access)
        return state_id

    def _add_version(self, record, value, digest, event):
        snapshot = self.out / 'state_snapshots' / f'{record["state_id"]}-v{len(record["versions"]) + 1}.json'
        snapshot.parent.mkdir(exist_ok=True)
        snapshot.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
        record['versions'].append({'time_ns': event['time_ns'], 'sha256': digest,
                                   'snapshot': str(snapshot.relative_to(self.out))})

    def edge(self, action_id, state_id, access):
        if access == 'CREATE' and state_id in self.states:
            self.states[state_id]['creation'] = action_id
        edge = {'action_id': action_id, 'state_id': state_id, 'access': access}
        if edge not in self.edges:
            self.edges.append(edge)

    def relation(self, source, target, kind, evidence):
        if source == target:
            return
        if not any(r['source'] == source and r['target'] == target and r['type'] == kind for r in self.relations):
            self.relations.append({'source': source, 'target': target, 'type': kind, 'evidence': evidence})

    def action(self, e, action_id, operation):
        context = _context(e)
        self.actions[action_id] = {
            'action_id': action_id, 'session_id': self.session, 'operation': operation, 'start_ns': e['time_ns'],
            'pid': e['pid'], 'thread_id': e.get('thread_id'), 'episode_step': context.get('episode_step'),
            'turn_idx': context.get('turn_idx'), 'parent_action_id': e.get('parent_action_id'), 'status': 'started'}
        return self.actions[action_id]

    def observed_action(self, e, action_id, operation):
        """An action reconstructed from a checkpoint event (complete when observed)."""
        self.action(e, action_id, operation)['status'] = 'observed_complete'

    # ------------------------------------------------------- the runner's objects
    def context_states(self, e):
        """States of the runner objects in an event's episode context: {object name: S<n>}."""
        context = _context(e)
        episode = context.get('episode_step')
        result = {}
        for name, item in (context.get('objects') or {}).items():
            ident, value = item['python_id'], item['value']
            if name == 'observation':
                key = (e['pid'], episode, 'observation', ident)
            else:
                key = (e['pid'], episode, name, ident, len(value) if name in REPLACED_LISTS else None)
            if value == {} and name == 'observation':
                continue
            result[name] = self.state(key, f'run_episode(step={episode}).{name}; Python object {ident}',
                                      EPISODE_OBJECT_ROLES[name], value, e, python_id=ident)
        if 'turns' in result:
            self._attribute_turn_append(e, episode, result['turns'], len(context['objects']['turns']['value']))
        item = context.get('agent_turns')
        if item:
            result['agent_turns'] = self.state(
                (e['pid'], episode, 'agent_turns', item['python_id']),
                f'WebShopAgent.turns(step={episode}); Python object {item["python_id"]}',
                'separate outer turn list from run_episode.turns; nested observations can be shared',
                item['value'], e, python_id=item['python_id'])
        return result

    def _attribute_turn_append(self, e, episode, turns_state, size):
        """Runner turns grew since the last snapshot: the append belongs to the action that
        last replaced the conversation (the append itself is not observed)."""
        identity = (e['pid'], episode)
        if size > self.history_lengths.get(identity, 0) and identity in self.last_retention:
            retain = self.last_retention[identity]
            self.edge(retain, turns_state, 'UPDATE')
            self.actions[retain]['end_observed_bound_ns'] = e['time_ns']
            self.actions[retain]['note'] = ('conversation replacement + subsequent turns.append; history delta '
                                            'confirmed at next context snapshot, exact append timestamp not captured')
        self.history_lengths[identity] = size

    def chunk_state(self, e, action_id, chunk, location, role, evidence):
        """A serialized memory chunk, READ by action_id; same bytes in another process are
        COPIED_FROM the first state that held them."""
        digest = sha256(chunk)
        state_id = self.state(('chunk', e['pid'], digest), location, role, chunk, e)
        self.edge(action_id, state_id, 'READ')
        self.last_chunk[action_id] = state_id
        if digest in self.chunks_by_digest and self.chunks_by_digest[digest] != state_id:
            self.relation(state_id, self.chunks_by_digest[digest], 'COPIED_FROM', evidence)
        self.chunks_by_digest.setdefault(digest, state_id)

    # ------------------------------------------------------------------ events
    def add_task(self):
        source = self.out / 'task.json'
        if source.exists() and self.events:
            self.task_state = self.state(('task',), str(source),
                                         'official reconstructed task specification; preexisting before session',
                                         json.loads(source.read_text()), self.events[0])

    def walk(self):
        for index, e in enumerate(self.events):
            kind, action_id = e['kind'], e.get('action_id')
            if kind == 'action_start':
                self.on_action_start(e, action_id)
            elif kind == 'episode_initialized':
                self.on_episode_initialized(e, index)
            elif kind == 'prompt_assembled':
                self.on_prompt_assembled(e, index)
            elif kind == 'retained_state_checkpoint':
                self.on_checkpoint(e, index)
            elif kind in {'action_end', 'action_error'} and action_id in self.actions:
                self.on_action_finished(e, kind, action_id)

    def on_action_start(self, e, action_id):
        self.starts[action_id] = e
        operation = e['operation']
        self.action(e, action_id, operation)
        context = self.context_states(e)
        if operation in {'agent.generate_action', 'LLM.chat.completions.create'} and context.get('input_messages'):
            self.edge(action_id, context['input_messages'], 'READ')
        for snapshot in e.get('external_before', []):
            state_id = self.state(('external', e['pid'], snapshot['env_idx'], snapshot['upstream_session']),
                                  _upstream_location(snapshot), UPSTREAM_SESSION_ROLE, snapshot['value'], e,
                                  python_id=snapshot['python_id'])
            self.edge(action_id, state_id, 'READ')
        if operation == 'agent.retain_turn':
            for name in ['observation', 'input_messages']:
                if name in context:
                    self.edge(action_id, context[name], 'READ')
        if operation == 'memory.http':
            self._memory_add_request(e, action_id)
        if operation == 'mem0._add_to_vector_store':
            self._mem0_messages(e, action_id)

    def _memory_add_request(self, e, action_id):
        args = e.get('args', [])
        path = args[0] if args else ''
        payload = args[1] if len(args) > 1 else {}
        if path == '/memory/add':
            self.chunk_state(
                e, action_id, payload.get('chunk', ''),
                'run_episode.memory_entries / MemoryClient.add(chunk) / serialized HTTP body',
                'separately serialized action-observation entry; not shared Python storage across processes',
                'same serialized chunk transferred through observed MemoryClient HTTP request; distinct process storage')

    def _mem0_messages(self, e, action_id):
        messages = e.get('args', [[]])[0]
        for message in messages if isinstance(messages, list) else []:
            if isinstance(message, dict) and isinstance(message.get('content'), str):
                self.chunk_state(
                    e, action_id, message['content'],
                    'serialized raw entry retained in runner.memory_entries and transmitted to Mem0',
                    'raw entry read by local Mem0 extraction pipeline',
                    'HTTP-decoded message content in Mem0 worker; same bytes, separate process storage')

    def on_episode_initialized(self, e, index):
        action_id = f'I{e["pid"]}_{index}'
        self.observed_action(e, action_id, 'initialize episode retained objects')
        context = self.context_states(e)
        for name in ['conversation', 'turns', 'agent_turns']:
            if name in context:
                self.edge(action_id, context[name], 'CREATE')

    def on_prompt_assembled(self, e, index):
        action_id = f'P{e["pid"]}_{index}'
        self.observed_action(e, action_id, 'prompt assembly: clone conversation and append current prompt')
        context = self.context_states(e)
        for name in ['conversation', 'observation']:
            if name in context:
                self.edge(action_id, context[name], 'READ')
        if 'input_messages' in context:
            self.edge(action_id, context['input_messages'], 'CREATE')
            for name in ['conversation', 'observation']:
                if name in context:
                    self.relation(context['input_messages'], context[name], 'DERIVED_FROM',
                                  'run_shopping._clone_api_messages + _normalize_api_message; '
                                  'prompt_assembled checkpoint')

    def on_checkpoint(self, e, index):
        """retained_state_checkpoint: the runner just replaced its conversation or appended a
        turn record (shopping/run.py fires it on the line after those statements)."""
        episode = _context(e).get('episode_step')
        checkpoint_key = (e['pid'], episode, _context(e).get('turn_idx'), e['line'])
        if checkpoint_key in self.seen_checkpoints:
            self.context_states(e)
            return
        self.seen_checkpoints.add(checkpoint_key)
        action_id = f'R{e["pid"]}_{index}'
        self.observed_action(e, action_id, f'retain runner state at source line {e["line"]}')
        context = self.context_states(e)
        # Two checkpoints: replacement conversation and append to runner turns.
        if 'input_messages' in context:
            self.edge(action_id, context['input_messages'], 'READ')
        if 'observation' in context:
            self.edge(action_id, context['observation'], 'READ')
        # Evidence in the checkpoint itself and the source assignment determine the mode.
        previous_statement = _runner_source_lines()[e['line'] - 2].strip()
        slot = e.get('retained_slot')
        if (slot == 'conversation' or previous_statement.startswith('conversation =')) and 'conversation' in context:
            self.last_retention[(e['pid'], episode)] = action_id
            self.edge(action_id, context['conversation'], 'CREATE')
            if 'input_messages' in context:
                self.relation(context['conversation'], context['input_messages'], 'DERIVED_FROM',
                              'new list = input_messages + assistant/observation messages; separate outer list, '
                              'existing dictionaries shared')
        elif (slot == 'turns' or previous_statement == 'turns.append(turn_record)') and 'turns' in context:
            self.edge(action_id, context['turns'], 'UPDATE')

    def on_action_finished(self, e, kind, action_id):
        record = self.actions[action_id]
        record['end_ns'] = e['time_ns']
        record['status'] = 'error' if kind == 'action_error' else 'returned'
        record['error'] = e.get('error')
        start = self.starts[action_id]
        operation = start['operation']
        context = self.context_states(e)
        args, kwargs = start.get('args', []), start.get('kwargs', {})
        returned = kind == 'action_end'
        if operation == 'agent.retain_turn' and 'agent_turns' in context:
            self.edge(action_id, context['agent_turns'], 'UPDATE')
        if operation == 'environment.http' and returned:
            self._environment_response(e, action_id, args)
        for snapshot in e.get('external_after', []):
            key = ('external', e['pid'], snapshot['env_idx'], snapshot['upstream_session'])
            access = 'UPDATE' if key in self.state_keys else 'CREATE'
            self.state(key, _upstream_location(snapshot), UPSTREAM_SESSION_ROLE, snapshot['value'], e, action_id,
                       access, snapshot['python_id'])
        if 'retained' in e and e['retained']:
            owner = e['retained_owner_python_id']
            self.state(('env_tracking', e['pid'], owner),
                       f'WebshopPlusEnvClient instance {owner}: completed_steps, purchased_asins/prices, total '
                       f'expense, agent_outputs',
                       'external benchmark purchase/progress tracker; authoritative upstream page state is not '
                       'instrumented', e['retained'], e, action_id, 'UPDATE', owner)
        if operation == 'qdrant.insert' and returned:
            self._qdrant_insert(e, action_id, start, args, kwargs)
        if operation == 'qdrant.update' and returned:
            ident = kwargs.get('vector_id', args[0] if args else None)
            if ident:
                self.state(('mem0_record', str(ident)), f'local Qdrant record {ident}', 'persistent Mem0 record',
                           kwargs.get('payload', {}), e, action_id, 'UPDATE')
        if operation in {'qdrant.search', 'qdrant.get'} and returned:
            self._qdrant_read(e, action_id)
        if operation in ('mem0.embed', 'embedding.local') and returned:
            # Embedding output is transient here; its stored representation is part
            # of a Qdrant record only when an actual insert/update is observed.
            record['note'] = 'embedding return value is not promoted to an independent retained state'

    def _environment_response(self, e, action_id, args):
        result = e.get('result') or {}
        path = args[0] if args else ''
        if isinstance(result, dict) and isinstance(result.get('observation'), dict) and 'observation_python_id' in e:
            episode = _context(e).get('episode_step')
            self.state((e['pid'], episode, 'observation', e['observation_python_id']),
                       f'run_episode(step={episode}).observation; decoded response from {path}',
                       'agent-side observation copy; not the authoritative WebShop state', result['observation'],
                       e, action_id, python_id=e['observation_python_id'])
        if path == '/env/initialize' and len(args) > 1:
            task_path = Path(args[1].get('env_config', {}).get('task_file', ''))
            if task_path.is_file():
                state_id = self.state(('task_file', str(task_path)), str(task_path),
                                      'actual per-product task file read by environment initialization',
                                      json.loads(task_path.read_text()), e)
                self.edge(action_id, state_id, 'READ')
                if self.task_state:
                    self.relation(state_id, self.task_state, 'DERIVED_FROM',
                                  'executed process_task_file_split -> build_single_step_task -> write_temp_task_file')

    def _qdrant_insert(self, e, action_id, start, args, kwargs):
        ids = kwargs.get('ids', args[2] if len(args) > 2 else [])
        payloads = kwargs.get('payloads', args[1] if len(args) > 1 else [])
        for index, ident in enumerate(ids):
            value = payloads[index] if index < len(payloads) else {}
            state_id = self.state(('mem0_record', str(ident)), f'local Qdrant record UUID {ident}',
                                  'persistent Mem0 record and stored embedding representation', value, e, action_id)
            # the chunk the nearest observed ancestor call read
            parent = start.get('parent_action_id')
            while parent:
                if parent in self.last_chunk:
                    self.relation(state_id, self.last_chunk[parent], 'DERIVED_FROM',
                                  'instrumented Mem0 extraction worker -> vector insert within the same observed '
                                  'parent call')
                    break
                parent = self.actions.get(parent, {}).get('parent_action_id')

    def _qdrant_read(self, e, action_id):
        result = e.get('result') or []
        records = result if isinstance(result, list) else [result]
        for record in records:
            if isinstance(record, dict) and 'id' in record:
                state_id = self.state(('mem0_record', str(record['id'])), f'local Qdrant record {record["id"]}',
                                      'persistent Mem0 record accessed by search/get', record.get('payload', record), e)
                self.edge(action_id, state_id, 'READ')

    def add_result_files(self):
        """Files are separate retained copies, never treated as shared in-memory objects."""
        results = self.out / 'results'
        for path in sorted(results.rglob('*.json')) if results.exists() else []:
            try:
                value = json.loads(path.read_text())
            except (ValueError, OSError):
                continue
            if self.events:
                kind = 'task_file' if ('task_file', str(path)) in self.state_keys else 'artifact'
                self.state((kind, str(path)), str(path), 'persisted benchmark artifact; separate serialized copy',
                           value, self.events[-1])

    # ------------------------------------------------------------------- output
    def ordered_actions(self):
        return sorted(self.actions.values(), key=lambda a: a['start_ns'])

    def graph(self, ordered):
        observed = any(a['operation'] == 'agent.generate_action' for a in ordered)
        return {'status': 'observed_execution' if observed else 'no_observed_agent_action',
                'session_id': self.session, 'session_definition': SESSION_DEFINITION, 'actions': ordered,
                'states': list(self.states.values()), 'action_state_edges': self.edges,
                'state_state_relations': self.relations,
                'runtime_bindings': [{'action_id': a['action_id'], 'pid': a['pid'], 'thread_id': a['thread_id'],
                                      'host_file': 'gpu-host.txt'} for a in ordered]}

    def write_actions_csv(self, ordered):
        with (self.out / 'actions.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['order', 'session_id', 'action_id', 'operation', 'read_states',
                             'created_or_updated_states', 'status', 'pid'])
            for number, action in enumerate(ordered, 1):
                edges = [x for x in self.edges if x['action_id'] == action['action_id']]
                reads = ','.join(x['state_id'] for x in edges if x['access'] == 'READ')
                writes = ','.join(x['state_id'] + ':' + x['access'] for x in edges if x['access'] != 'READ')
                writer.writerow([number, self.session, action['action_id'], action['operation'], reads, writes,
                                 action['status'], action['pid']])


# ------------------------------------------------------------------------ Mermaid
def _action_node(action, chars):
    return f'  {action["action_id"]}["{action["action_id"]}: {action["operation"][:chars]}"]'


def _state_node(state, chars):
    return f'  {state["state_id"]}[("{state["state_id"]}: {state["role"][:chars]}")]'


def _edge_line(edge):
    return f'  {edge["action_id"]} -->|{edge["access"]}| {edge["state_id"]}'


def _relation_line(relation):
    return f'  {relation["source"]} -. {relation["type"]} .-> {relation["target"]}'


def whole_graph_mermaid(export, ordered):
    lines = ['flowchart LR']
    linked_actions = {x['action_id'] for x in export.edges}
    lines += [_action_node(a, MERMAID_LABEL_CHARS) for a in ordered if a['action_id'] in linked_actions]
    lines += [_state_node(s, MERMAID_LABEL_CHARS) for s in export.states.values()]
    lines += [_edge_line(e) for e in export.edges]
    lines += [_relation_line(r) for r in export.relations]
    if not export.states:
        lines.append('  blocked["No retained state was observed"]')
    return '\n'.join(lines) + '\n'


def _episode_windows(events):
    """[{'step', 'start', 'end'}] of the product episodes (end inf while open)."""
    episodes = []
    for e in events:
        if e['kind'] == 'episode_start':
            episodes.append({'step': e.get('step'), 'start': e['time_ns'], 'end': float('inf')})
        elif e['kind'] == 'episode_end':
            for episode in reversed(episodes):
                if episode['step'] == e.get('step') and episode['end'] == float('inf'):
                    episode['end'] = e['time_ns']
                    break
    return episodes


def _panels(ordered, episodes):
    """('setup', actions outside every episode), then ('product-<step>', its actions)."""
    def inside(action, episode):
        return episode['start'] <= action['start_ns'] <= episode['end']
    panels = [('setup', [a for a in ordered if not any(inside(a, p) for p in episodes)])]
    for episode in episodes:
        panels.append((f'product-{episode["step"]}', [a for a in ordered if inside(a, episode)]))
    return panels


def panel_mermaid(export, name, panel_actions):
    action_ids = {a['action_id'] for a in panel_actions}
    panel_edges = [e for e in export.edges if e['action_id'] in action_ids]
    state_ids = {e['state_id'] for e in panel_edges}
    panel_relations = [r for r in export.relations if r['source'] in state_ids and r['target'] in state_ids]
    if name == 'setup':         # states no action touched are shown with the setup
        state_ids |= {sid for sid in export.states if not any(e['state_id'] == sid for e in export.edges)}
    lines = ['flowchart LR']
    lines += [_action_node(a, VIEW_LABEL_CHARS) for a in panel_actions
              if any(e['action_id'] == a['action_id'] for e in panel_edges)]
    lines += [_state_node(export.states[sid], VIEW_LABEL_CHARS) for sid in sorted(state_ids, key=lambda v: int(v[1:]))]
    lines += [_edge_line(e) for e in panel_edges]
    lines += [_relation_line(r) for r in panel_relations]
    return '\n'.join(lines) + '\n'


def write_views(export, ordered):
    views = export.out / 'graph_views'
    views.mkdir(exist_ok=True)
    for name, panel_actions in _panels(ordered, _episode_windows(export.events)):
        (views / (name + '.mmd')).write_text(panel_mermaid(export, name, panel_actions))


def main():
    out = out_dir()
    events = load_events(out)
    (out / 'trace.jsonl').write_text(''.join(json.dumps(e, ensure_ascii=False) + '\n' for e in events))
    export = GraphExport(out, events)
    export.add_task()
    export.walk()
    ordered = export.ordered_actions()
    export.add_result_files()
    graph = export.graph(ordered)
    (out / 'graph.json').write_text(json.dumps(graph, ensure_ascii=False, indent=2) + '\n')
    export.write_actions_csv(ordered)
    (out / 'graph.mmd').write_text(whole_graph_mermaid(export, ordered))
    print(json.dumps({'events': len(events), 'actions': len(export.actions), 'states': len(export.states),
                      'edges': len(export.edges), 'status': graph['status']}))
    write_views(export, ordered)


if __name__ == '__main__':
    main()
