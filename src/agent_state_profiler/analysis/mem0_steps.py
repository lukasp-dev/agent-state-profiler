"""What happened inside one Mem0 operation, from the traced actions (turn_table.load() format).

Used by mem0_ops.py for each mem0.add / mem0.search:

    children_by_parent(acts)        {parent id: [child actions]}
    descendants(children, root)     every action under root, any depth
    self_times(acts)                each action's own time (minus its children)
    action_table(...)               per operation and process group: count, total / own time, percentiles
    tree(children, op, groups)      the operation's sub-actions with depth, times and details
    detail(action)                  what a step was given and what it produced
    llm_parts(action, base)         vLLM queue / prefill / decode and the output's items inside one LLM call
"""
import json

LLM_OP = 'LLM.chat.completions.create'
CLIP = 600                     # default text length kept per field
NS_PER_S = 1e9
MIN_QUEUE_S = 0.001            # a vLLM queue time below this gets no bar
ITEM_MATCH_CHARS = 40          # characters of an item's JSON text used to find it in the output


def clip(x, n=CLIP):
    """x as text (JSON for non-strings), cut to n characters with a note of the full length."""
    x = x if isinstance(x, str) else json.dumps(x, default=str, ensure_ascii=False)
    return x if len(x) <= n else x[:n] + f'... [{len(x)} chars]'


# ---------------------------------------------------------------- one step's input and output

def _llm_detail(kw, res):
    msgs = kw.get('messages') or []
    system = next((m.get('content') for m in msgs if m.get('role') == 'system'), '') or ''
    user = '\n\n'.join(str(m.get('content') or '') for m in msgs if m.get('role') != 'system')
    return dict(instruction=clip(system.split('\n\n')[0], 300), input=clip(user, 1500),
                output=clip((res or {}).get('content') if isinstance(res, dict) else res, 3000))


def _qdrant_search_detail(kw, res):
    hits = [dict(id=h.get('id'), score=round(h.get('score') or 0, 3), text=clip((h.get('payload') or {}).get('data'), 300))
            for h in (res or []) if isinstance(h, dict)]
    return dict(input=clip(kw.get('query') or '', 300), hits=hits[:5])


def _qdrant_write_detail(args, kw):
    payload = kw.get('payloads') or kw.get('payload') or (args[2] if len(args) > 2 else None)
    if isinstance(payload, list):
        payload = [p.get('data') if isinstance(p, dict) else p for p in payload]
    elif isinstance(payload, dict):
        payload = payload.get('data')
    ids = kw.get('ids') or kw.get('vector_id') or (args[0] if args else None)
    return dict(ids=clip(ids, 200), input=clip(payload, 600))


def detail(k):
    """What a Mem0 step was given and what it produced, from the traced arguments and result."""
    start, res = k.get('start_ev') or {}, k['end'].get('result')
    args, kw = start.get('args') or [], start.get('kwargs') or {}
    op = k['op']
    if op == LLM_OP:
        return _llm_detail(kw, res)
    if op == 'mem0.embed':
        return dict(input=clip(args[0] if args else kw, 300))
    if op == 'qdrant.search':
        return _qdrant_search_detail(kw, res)
    if op in ('qdrant.insert', 'qdrant.update'):
        return _qdrant_write_detail(args, kw)
    if op in ('qdrant.get', 'qdrant.delete'):
        return dict(ids=clip(kw.get('vector_id') or (args[0] if args else None), 200))
    if op.startswith('mem0.sqlite.'):
        return dict(input=clip(args or kw, 600))
    return {}


# ---------------------------------------------------------------- the action tree

def children_by_parent(acts):
    children = {}
    for a in acts.values():
        children.setdefault(a['parent'], []).append(a)
    return children


def descendants(children, root):
    """Every action under root (any depth), depth-first from the last child."""
    out, todo = [], [root['id']]
    while todo:
        for k in children.get(todo.pop(), []):
            out.append(k)
            todo.append(k['id'])
    return out


def _covered_ns(intervals):
    """Length of the union of sorted (start, end) intervals."""
    covered, cur0, cur1 = 0, None, None
    for x0, x1 in intervals:
        if x1 <= x0:
            continue
        if cur1 is None or x0 > cur1:
            if cur1 is not None:
                covered += cur1 - cur0
            cur0, cur1 = x0, x1
        else:
            cur1 = max(cur1, x1)
    if cur1 is not None:
        covered += cur1 - cur0
    return covered


def self_times(acts):
    """Each action's own time: its duration minus the union of its children's intervals."""
    children = children_by_parent(acts)
    out = {}
    for aid, a in acts.items():
        clipped = sorted((max(k['t0'], a['t0']), min(k['t1'], a['t1'])) for k in children.get(aid, ()))
        out[aid] = max(0.0, (a['t1'] - a['t0'] - _covered_ns(clipped)) / NS_PER_S)
    return out


def _pid(a):
    return str((a.get('start_ev') or {}).get('pid', ''))


def action_table(acts, selft, groups, lo, hi):
    """Every traced action (any process) starting inside [lo, hi): per operation and process,
    count, total / own time and duration percentiles - the Resources tab's 'Actions in range'."""
    rows = {}
    for a in acts.values():
        if not (lo <= a['t0'] < hi):
            continue
        pid = _pid(a)
        key = (a['op'], groups.get(pid, pid or '?'))
        rows.setdefault(key, []).append((a['dur'], selft.get(a['id'], 0.0)))
    out = []
    for (op, group), v in rows.items():
        d = sorted(x for x, _ in v)

        def pct(q):
            return round(d[min(len(d) - 1, int(q * len(d)))], 4)
        out.append(dict(op=op, group=group, n=len(d), total_s=round(sum(d), 4), self_s=round(sum(y for _, y in v), 4),
                        p50_s=pct(.5), p90_s=pct(.9), max_s=round(d[-1], 4)))
    return sorted(out, key=lambda r: -r['total_s'])


def tree(children, a, groups):
    """Every action inside operation a (its sub-actions, any depth, depth-first in start order),
    with depth, times relative to a's start and details."""
    out, todo = [], [(a, 0)]
    while todo:
        x, depth = todo.pop()
        pid = _pid(x)
        node = dict(id=x['id'], op=x['op'], group=groups.get(pid, pid), depth=depth,
                    start=round((x['t0'] - a['t0']) / NS_PER_S, 4), end=round((x['t1'] - a['t0']) / NS_PER_S, 4))
        try:
            node.update(detail(x))
        except Exception:
            pass
        if x['op'] == LLM_OP:
            node['parts'] = llm_parts(x, a['t0'])
        out.append(node)
        for k in sorted(children.get(x['id'], ()), key=lambda y: y['t0'], reverse=True):
            todo.append((k, depth + 1))
    return out


# ---------------------------------------------------------------- inside one LLM call

def _output_items(out):
    """(items, key) of an LLM answer that is a JSON object with a 'memory' or 'facts' list."""
    try:
        j = json.loads(out)
    except ValueError:
        return [], None
    if isinstance(j, dict) and isinstance(j.get('memory'), list):
        return j['memory'], 'memory'
    if isinstance(j, dict) and isinstance(j.get('facts'), list):
        return j['facts'], 'facts'
    return [], None


def _item_bars(items, out, d0, dec):
    """One estimated bar per item, placed in decode by where its text sits in the output."""
    bars = []
    pos, n = 0, len(out)
    for it in items:
        text = it.get('text') if isinstance(it, dict) else str(it)
        if not text:
            continue
        frag = json.dumps(text, ensure_ascii=False)[1:-1][:ITEM_MATCH_CHARS]
        i = out.find(frag, pos)
        if i < 0:
            continue
        j_end = out.find('}', i) if isinstance(it, dict) else i + len(json.dumps(text, ensure_ascii=False)) - 2
        j_end = (j_end + 1) if j_end >= 0 else i + len(text)
        event = it.get('event') if isinstance(it, dict) else 'fact'
        old = clip(it.get('old_memory'), 400) if isinstance(it, dict) and it.get('old_memory') else None
        bars.append(dict(name=f'{event}: {clip(text, 120)}', kind=f'item_{str(event).lower()}', est=True,
                         start=round(d0 + dec * i / n, 4), end=round(d0 + dec * min(n, j_end) / n, 4),
                         text=clip(text, 400), event=event, old=old))
        pos = i + len(frag)
    return bars


def llm_parts(k, base):
    """Bars inside one LLM call, relative to the operation start: vLLM queue / prefill / decode
    (from the server's own per-request timings, placed so decode ends when the call returns),
    and, inside decode, the parts of the output - each extracted fact, or each memory item of
    an update decision with its event - placed by their share of the output text. The part
    times are estimates (est=True): decode runs at a near-constant rate, but the exact time of
    each token is not recorded."""
    v = k['end'].get('vllm') or {}
    res = k['end'].get('result')
    out = (res.get('content') if isinstance(res, dict) else None) or ''
    start = (k['t0'] - base) / NS_PER_S
    end = (k['t1'] - base) / NS_PER_S
    dec = v.get('request_decode_time_seconds_sum') or 0.0
    pre = v.get('request_prefill_time_seconds_sum') or 0.0
    q = v.get('request_queue_time_seconds_sum') or 0.0
    bars = []
    d0 = max(start, end - dec)
    p0 = max(start, d0 - pre)
    if q > MIN_QUEUE_S:
        bars.append(dict(name='queue', kind='queue', start=round(max(start, p0 - q), 4), end=round(p0, 4)))
    if pre:
        bars.append(dict(name='prefill', kind='prefill', start=round(p0, 4), end=round(d0, 4)))
    if dec:
        bars.append(dict(name='decode', kind='decode', start=round(d0, 4), end=round(end, 4)))
    items, _ = _output_items(out)
    if items and dec and out:
        bars += _item_bars(items, out, d0, dec)
    return bars
