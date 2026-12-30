"""Interactive view of a run's Action-State graph, in the style of Obsidian's graph view: one
self-contained HTML file (no network), force layout, pan / zoom / drag, hover to light up a
node's neighbours, click for its details.

    python -m agent_state_profiler.views.graph_view <run dir> [--out FILE] [--no-actions]

Used by the run website: views/site.py --build makes it for every run that has
state_graph.json but no state_graph_view.html (scripts/slurm/update_site.sh runs that after a job).

Reads, from the run directory:
  adapter_graph.json   the live adapter's graph: run-time taxonomy state (LLM labeler) and the
                       online hint words it sent while the run went
  state_graph.json     the offline graph (python -m agent_state_profiler.analysis.state_graph): observed
                       lifetime, reuse, sharing, reconstructability, criticality, sizes
  state_content-*.jsonl  state text (a snippet goes into the details panel)
Either graph alone is enough; with both, each state shows run-time hint words next to the
observed values. Output: <run dir>/state_graph_view.html (page template: graph_view.html).

Nodes: states (colour = taxonomy state, size = bytes, hollow = external / environment state) and,
unless --no-actions, the actions that touched them (small grey dots). Links: access edges
(action -> state, CREATE / READ / UPDATE / DELETE) and state relations (CONTAINS,
EXTRACTED_FROM, SPLIT_OF, COPY_OF, ...).
"""
import argparse
import glob
import json
from pathlib import Path

TEMPLATE = Path(__file__).with_name('graph_view.html')
SNIPPET = 600                   # characters of state text in the details panel
LABEL_MAX = 34                  # longer state ids are shortened: head … tail
LABEL_HEAD, LABEL_TAIL = 22, 8
NS_PER_S = 1e9


def _load(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def _texts(run):
    """{state id: the first SNIPPET characters of its text}; a prompt is its messages in order."""
    out, by_md5 = {}, {}
    for f in sorted(glob.glob(str(run / 'state_content-*.jsonl'))):
        for line in open(f, encoding='utf-8', errors='replace'):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if 'text_md5' in r:
                by_md5[r['text_md5']] = r.get('text', '')
            elif 'text' in r and r.get('state_id'):
                out[r['state_id']] = r['text']             # last version wins
            elif 'parts' in r and r.get('state_id'):        # a prompt: its messages in order
                out.setdefault(r['state_id'], list(r['parts']))
    for sid, v in list(out.items()):
        if isinstance(v, list):
            out[sid] = '\n\n'.join(f"[{role}] {by_md5.get(h, '')}" for role, h in v)
    return {k: v[:SNIPPET] for k, v in out.items()}


def _short(sid):
    return sid if len(sid) <= LABEL_MAX else sid[:LABEL_HEAD] + '…' + sid[-LABEL_TAIL:]


def _offline_taxonomy_state(offline):
    # 'class' is the key of graphs written before the taxonomy-state rename
    return offline.get('taxonomy_state', offline.get('class'))


def _state_info(live, offline):
    """The details-panel rows of one state: run-time hint words next to observed values."""
    hints = live.get('hints') or {}
    taxonomy_state = hints.get('taxonomy_state') or _offline_taxonomy_state(offline)
    reuse = offline.get('reuse') or {}
    mix = sorted((offline.get('taxonomy_mix') or {}).items(), key=lambda kv: -kv[1])
    if hints.get('taxonomy_state'):
        source = 'run-time'
    else:
        source = 'offline' if _offline_taxonomy_state(offline) else None
    return {
        'kind': live.get('kind') or offline.get('object'),
        'taxonomy state': taxonomy_state or 'unlabeled',
        'taxonomy state source': source,
        'taxonomy state mix (bytes)': ', '.join(f'{k} {v:.0%}' for k, v in mix if k != 'volatile_frac') or None,
        'location': hints.get('location') or offline.get('location'),
        'bytes': offline.get('bytes') if offline.get('bytes') is not None else live.get('size'),
        'accesses': offline.get('accesses'),
        'lifetime s': None if offline.get('lifetime_s') is None else round(offline['lifetime_s'], 3),
        'reads same task / later tasks': (f"{reuse.get('reads_same_task')} / {reuse.get('reads_later_tasks')}"
                                          if reuse else None),
        'sharing (actions)': (offline.get('sharing') or {}).get('actions', hints.get('sharing')),
        'volatile': hints.get('volatile'),
        'observed: discardable': offline.get('discardable'),
        'observed: reconstructability': offline.get('reconstructability'),
        'observed: criticality': (offline.get('criticality') or {}).get('level'),
        'hint: expected reuse': hints.get('expected_reuse'),
        'hint: priority': hints.get('priority'),
        'hint: discardable': hints.get('discardable'),
        'hint: reconstructability': hints.get('reconstructability'),
        'write cost s': (offline.get('write_cost') or {}).get('seconds'),
        'derived from': offline.get('derived_from'),
    }


def _state_node(sid, live, offline, texts):
    info = _state_info(live, offline)
    return dict(id=sid, t='s', label=_short(sid), taxonomy_state=info['taxonomy state'],
                ext=info['location'] == 'external', bytes=info['bytes'] or 0,
                kind=info['kind'], info={k: v for k, v in info.items() if v not in (None, {}, '')},
                text=texts.get(sid) or offline.get('preview') or '')


def _action_node(aid, a):
    dur = a.get('dur_s')
    if dur is None and a.get('end_ns') and a.get('start_ns'):
        dur = (a['end_ns'] - a['start_ns']) / NS_PER_S
    info = {'op': a.get('op'), 'agent': a.get('agent_id'), 'task': a.get('task_id'), 'status': a.get('status'),
            'duration s': None if dur is None else round(dur, 4), 'pid': a.get('pid')}
    return dict(id=aid, t='a', label=a.get('op') or aid, taxonomy_state='action', ext=False, bytes=0,
                kind=a.get('op'), text='', info={k: v for k, v in info.items() if v is not None})


def build(run, actions=True):
    """{'run', 'nodes', 'links'} for the page; the live graph wins where both have a value."""
    run = Path(run)
    live = _load(run / 'adapter_graph.json') or {}
    off = (_load(run / 'state_graph.json') or {}).get('graph') or {}
    if not live and not off:
        raise SystemExit(f'{run}: neither adapter_graph.json nor state_graph.json')
    texts = _texts(run)
    nodes, links = {}, []

    off_states = {s['id']: s for s in off.get('states', [])}
    live_states = {s['state_handle']: s for s in live.get('states', [])}
    for sid in dict.fromkeys(list(live_states) + list(off_states)):
        nodes[sid] = _state_node(sid, live_states.get(sid, {}), off_states.get(sid, {}), texts)

    acts = {a['action_id']: a for a in live.get('actions', [])}
    for a in off.get('actions', []):
        acts.setdefault(a['action_id'], a)
    if actions:
        for e in live.get('edges') or off.get('edges') or []:
            aid, sid = e['action_id'], e['state_handle']
            if sid not in nodes:
                continue
            if aid not in nodes:
                nodes[aid] = _action_node(aid, acts.get(aid, {}))
            links.append(dict(s=aid, t=sid, k=e['access'], g='access', p=e.get('access_pattern')))
    for r in live.get('relations') or off.get('relations') or []:
        if r['source_state'] in nodes and r['target_state'] in nodes:
            links.append(dict(s=r['source_state'], t=r['target_state'], k=r['relation_type'], g='relation'))
    return dict(run=run.name, nodes=list(nodes.values()), links=links)


def render(data):
    """The HTML page with the graph embedded as JSON ('</' escaped so it cannot end the script)."""
    html = TEMPLATE.read_text(encoding='utf-8')
    return html.replace('/*DATA*/null', json.dumps(data, ensure_ascii=False).replace('</', '<\\/')) \
               .replace('{{RUN}}', data['run'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--no-actions', action='store_true')
    a = ap.parse_args()
    data = build(a.run, actions=not a.no_actions)
    out = a.out or a.run / 'state_graph_view.html'
    out.write_text(render(data), encoding='utf-8')
    n_states = sum(n['t'] == 's' for n in data['nodes'])
    print(f'{n_states} states, {len(data["nodes"]) - n_states} actions, {len(data["links"])} links -> {out}')


if __name__ == '__main__':
    main()
