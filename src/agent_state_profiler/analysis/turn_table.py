"""Per-turn breakdown of a run: one row per agent turn (episode step, turn), with where its time
went across processes.

    python -m agent_state_profiler.analysis.turn_table <run dir> [--csv FILE] [--md FILE] [--json FILE]

Writes <run dir>/turn_table.json (the run website's Turns view; views/site.py --build runs this)
and prints the table as Markdown. mem0_ops.py reuses load() for the traced actions.

A turn is the interval from one agent.generate_action start to the next one (the last turn
of a step runs until the next step's first turn, so it includes the step's memory update).
Every traced action of every process (runner, memory server, env server) is assigned to the
turn whose interval contains its start; all processes share CLOCK_MONOTONIC on one node.

Columns (seconds unless noted)
  wall, +t           wall clock at the turn's start, time since the first turn
  plus_end, wall_end when the turn ended (the next turn's start)
  turn_s             length of the turn interval
  agent_s            agent.generate_action (the agent's LLM call(s) and its own work)
  agent LLM          calls, prompt / completion tokens, vLLM queue / prefill / decode time,
                     time to first token, decode tok/s (completion tokens / decode time),
                     prefix-cache hit % (cached prompt tokens / prompt tokens)
  forced             ThinkBudget closed the thinking (think_budget_forced events)
  env_s              environment calls (webshop.step / reset) and their search-engine part
  retr_s             memory retrieval (mem0.search) and its embedding / vector-search parts
  mem0_s             memory update (mem0.add), split into
                       mem_llm_s, mem_llm_calls, mem_llm_ptok / ctok  Mem0's own LLM calls
                         (fact extraction, update decision) with their decode time
                       embed_s / embed_n   embedding calls
                       qdrant_s            vector store search / insert / update / get
                       sqlite_s            history writes
                       add / update / delete / none   what Mem0 did with the facts
  other_s            turn_s minus agent, env, retrieval and memory-update time (runner
                     bookkeeping, HTTP, waiting between processes)
  cpu_s              CPU time of all traced threads in the turn (per-action thread counters)
  states_new/read    state accesses in the turn (CREATE / READ)
  gpu_util           mean utilization of the GPU running the agent's LLM during the turn
"""
import argparse
import csv
import glob
import json
import time
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

from agent_state_profiler.analysis.run_files import read_json_lines
from agent_state_profiler.opnames import canon

AGENT = 'agent.generate_action'
LLM = 'LLM.chat.completions.create'
ENV_OPS = ('webshop.step', 'webshop.reset')
SEARCH_OPS = ('webshop.search', 'search_engine', 'pyserini')
RETR = 'mem0.search'
ADD = 'mem0.add'
EMBED = ('embedding.http',)
QDRANT = ('qdrant.search', 'qdrant.insert', 'qdrant.update', 'qdrant.get', 'qdrant.delete')
SQLITE = ('mem0.sqlite.add_history', 'mem0.sqlite.get_history')
MEM0_EVENTS = ('add', 'update', 'delete', 'none')
MAX_ANCESTRY = 64              # parent chains longer than this are cut (guards against cycles)
NS_PER_S = 1e9


def load(run):
    """({action id: action}, [state_access and think_budget_forced events]) of the run's trace.
    An action carries id, op, parent, t0 / t1 (mono ns), dur (s), ctx (its start context),
    end (its end event), wall (start time_ns) and start_ev (its start event)."""
    files = sorted(glob.glob(str(Path(run) / 'trace-*.jsonl'))) or [str(Path(run) / 'trace.jsonl')]
    starts, ends, other = {}, {}, []
    for f in files:
        for e in read_json_lines(f, errors='replace'):
            k = e.get('kind')
            if k == 'action_start':
                starts[e['action_id']] = e
            elif k in ('action_end', 'action_error'):
                ends[e['action_id']] = e
            elif k in ('state_access', 'think_budget_forced'):
                other.append(e)
    acts = {}
    for aid, s in starts.items():
        e = ends.get(aid)
        if e is None:
            continue
        acts[aid] = dict(id=aid, op=canon(s.get('operation')), parent=s.get('parent_action_id'),
                         t0=s['mono_ns'], t1=e['mono_ns'], dur=(e['mono_ns'] - s['mono_ns']) / NS_PER_S,
                         ctx=s.get('context') or {}, end=e, wall=s.get('time_ns'), start_ev=s)
    return acts, other


def ancestors(acts, a):
    """The actions above a, innermost first."""
    depth = 0
    while a and depth < MAX_ANCESTRY:
        parent = acts.get(a.get('parent'))
        if parent is None:
            return
        yield parent
        a, depth = parent, depth + 1


def gpu_series(run):
    """[(mono_ns, util of each GPU)] from resources.jsonl."""
    path = Path(run) / 'resources.jsonl'
    if not path.exists():
        return []
    return [(r['mono_ns'], {g['index']: g.get('util') for g in r['gpu']})
            for r in read_json_lines(path) if r.get('kind') == 'res_sample' and r.get('gpu')]


def _empty_row(a, t_end, t_first):
    return dict(_t0=a['t0'], _t1=t_end, step=a['ctx'].get('episode_step'), turn=a['ctx'].get('turn_idx'),
                wall=a['wall'], plus=(a['t0'] - t_first) / NS_PER_S, turn_s=(t_end - a['t0']) / NS_PER_S,
                agent_s=a['dur'], agent_llm_calls=0, agent_ptok=0, agent_ctok=0, agent_queue_s=0.0,
                agent_prefill_s=0.0, agent_decode_s=0.0, agent_ttft_s=0.0, _agent_cached=0, forced=0,
                env_s=0.0, search_s=0.0, retr_s=0.0, mem0_s=0.0, mem_llm_s=0.0, mem_llm_calls=0,
                mem_llm_ptok=0, mem_llm_ctok=0, mem_llm_decode_s=0.0, embed_s=0.0, embed_n=0, qdrant_s=0.0,
                qdrant_n=0, sqlite_s=0.0, add=0, update=0, delete=0, none=0, cpu_s=0.0,
                states_new=0, states_read=0)


def _add_llm_call(r, x, callers):
    """Count one LLM call into the row: the agent's, or Mem0's when it runs inside mem0.add."""
    end = x['end']
    result = end.get('result')
    usage = ((result or {}).get('usage') or {}) if isinstance(result, dict) else {}
    v = end.get('vllm') or {}
    prompt_tokens = usage.get('prompt_tokens') or int(v.get('prompt_tokens_total') or 0)
    completion_tokens = usage.get('completion_tokens') or int(v.get('generation_tokens_total') or 0)
    if AGENT in callers:
        r['agent_llm_calls'] += 1
        r['agent_ptok'] += prompt_tokens
        r['agent_ctok'] += completion_tokens
        r['agent_queue_s'] += v.get('request_queue_time_seconds_sum') or 0
        r['agent_prefill_s'] += v.get('request_prefill_time_seconds_sum') or 0
        r['agent_decode_s'] += v.get('request_decode_time_seconds_sum') or 0
        r['agent_ttft_s'] += v.get('time_to_first_token_seconds_sum') or 0
        r['_agent_cached'] += v.get('prefix_cache_hits_total') or 0
    elif ADD in callers:
        r['mem_llm_s'] += x['dur']
        r['mem_llm_calls'] += 1
        r['mem_llm_ptok'] += prompt_tokens
        r['mem_llm_ctok'] += completion_tokens
        r['mem_llm_decode_s'] += v.get('request_decode_time_seconds_sum') or 0


def _add_mem0_events(r, end):
    """Count what mem0.add did with each fact (ADD / UPDATE / DELETE / NONE)."""
    result = end.get('result')
    for m in (result.get('results') if isinstance(result, dict) else None) or []:
        event = str(m.get('event', '')).lower()
        if event in MEM0_EVENTS:
            r[event] += 1


def _add_action(r, x, acts):
    op, end = x['op'], x['end']
    thread = end.get('thread') or {}
    if thread.get('thread_cpu_ns'):
        r['cpu_s'] += thread['thread_cpu_ns'] / NS_PER_S
    if op == LLM:
        _add_llm_call(r, x, {p['op'] for p in ancestors(acts, x)})
    elif op in ENV_OPS:
        r['env_s'] += x['dur']
    elif op.startswith(SEARCH_OPS):
        r['search_s'] += x['dur']
    elif op == RETR:
        r['retr_s'] += x['dur']
    elif op == ADD:
        r['mem0_s'] += x['dur']
        _add_mem0_events(r, end)
    elif op in EMBED:
        r['embed_s'] += x['dur']
        r['embed_n'] += 1
    elif op in QDRANT:
        r['qdrant_s'] += x['dur']
        r['qdrant_n'] += 1
    elif op in SQLITE:
        r['sqlite_s'] += x['dur']


def _add_gpu_util(rows, gs, turn_of):
    """Mean utilization per turn of the GPU running the agent's LLM: the one busiest during
    turns with agent LLM calls."""
    busy = defaultdict(float)
    for t, util in gs:
        i = turn_of(t)
        if i is not None and rows[i]['agent_llm_calls']:
            for g, v in util.items():
                busy[g] += v or 0
    agent_gpu = max(busy, key=busy.get) if busy else None
    if agent_gpu is None:
        return
    for r in rows:
        v = [u.get(agent_gpu) for t, u in gs if r['_t0'] <= t < r['_t1'] and u.get(agent_gpu) is not None]
        r['gpu_util'] = round(sum(v) / len(v), 1) if v else None


def _add_derived(r):
    r['plus_end'] = r['plus'] + r['turn_s']                # turn ends (s since the first turn)
    r['wall_end'] = (r['wall'] + int(r['turn_s'] * NS_PER_S)) if r['wall'] else None
    r['other_s'] = max(0.0, r['turn_s'] - r['agent_s'] - r['env_s'] - r['retr_s'] - r['mem0_s'])
    r['agent_tok_s'] = round(r['agent_ctok'] / r['agent_decode_s'], 1) if r['agent_decode_s'] else None
    r['agent_cache_pct'] = round(100 * r['_agent_cached'] / r['agent_ptok'], 1) if r['agent_ptok'] else None


def table(run):
    """One dict per turn (keys starting with '_' are internal)."""
    acts, other = load(run)
    turns = sorted((a for a in acts.values() if a['op'] == AGENT), key=lambda a: a['t0'])
    if not turns:
        raise SystemExit(f'{run}: no {AGENT} actions in the trace')
    bounds = [a['t0'] for a in turns]
    t_first = turns[0]['t0']

    def turn_of(t):
        i = bisect_right(bounds, t) - 1
        return i if i >= 0 else None

    last_end = max(x['t1'] for x in acts.values())
    rows = [_empty_row(a, bounds[i + 1] if i + 1 < len(bounds) else last_end, t_first) for i, a in enumerate(turns)]
    for x in acts.values():
        i = turn_of(x['t0'])
        if i is not None:
            _add_action(rows[i], x, acts)
    for e in other:
        i = turn_of(e.get('mono_ns', 0))
        if i is None:
            continue
        if e['kind'] == 'think_budget_forced':
            rows[i]['forced'] += 1
        elif e.get('access') == 'CREATE':
            rows[i]['states_new'] += 1
        elif e.get('access') == 'READ':
            rows[i]['states_read'] += 1
    gs = gpu_series(run)
    if gs:
        _add_gpu_util(rows, gs, turn_of)
    for r in rows:
        _add_derived(r)
    return rows


# (row key, column header) of the printed table
COLS = [('wall', 'wall'), ('plus', '+t'), ('step', 'step'), ('turn', 'turn'), ('turn_s', 'turn_s'),
        ('agent_s', 'agent_s'), ('agent_llm_calls', 'llm'), ('agent_ptok', 'ptok'), ('agent_ctok', 'ctok'),
        ('agent_queue_s', 'queue_s'), ('agent_prefill_s', 'prefill_s'), ('agent_decode_s', 'decode_s'),
        ('agent_ttft_s', 'ttft_s'), ('agent_tok_s', 'tok/s'), ('agent_cache_pct', 'cache%'), ('forced', 'forced'),
        ('env_s', 'env_s'), ('retr_s', 'retr_s'), ('mem0_s', 'mem0_s'), ('mem_llm_s', 'mem_llm_s'),
        ('mem_llm_calls', 'mem_llm'), ('mem_llm_ptok', 'mem_ptok'), ('mem_llm_ctok', 'mem_ctok'),
        ('embed_n', 'embed_n'), ('embed_s', 'embed_s'), ('qdrant_s', 'qdrant_s'), ('sqlite_s', 'sqlite_s'),
        ('add', 'add'), ('update', 'upd'), ('delete', 'del'), ('none', 'none'), ('other_s', 'other_s'),
        ('cpu_s', 'cpu_s'), ('states_new', 'new'), ('states_read', 'read'), ('gpu_util', 'gpu%')]
# columns whose total row is not a plain sum
NOT_SUMMED = ('wall', 'plus', 'step', 'turn', 'agent_tok_s', 'agent_cache_pct', 'gpu_util')


def fmt(k, v):
    if v is None:
        return ''
    if k == 'wall':
        return time.strftime('%H:%M:%S', time.localtime(v / NS_PER_S)) if v else ''
    if k == 'plus':
        s = int(v)
        return f'{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}'
    if isinstance(v, float):
        return f'{v:.1f}' if abs(v) >= 0.1 or v == 0 else f'{v:.2f}'
    return str(v)


def _md_row(cells):
    return '| ' + ' | '.join(cells) + ' |'


def to_md(rows):
    head = _md_row(h for _, h in COLS)
    sep = _md_row('---' for _ in COLS)
    body = [_md_row(fmt(k, r.get(k)) for k, _ in COLS) for r in rows]
    tot = {k: sum(r[k] for r in rows if isinstance(r.get(k), (int, float)))
           for k, _ in COLS if k not in NOT_SUMMED}
    decode_s = sum(r['agent_decode_s'] for r in rows)
    tot['agent_tok_s'] = round(sum(r['agent_ctok'] for r in rows) / decode_s, 1) if decode_s else None
    total = _md_row('**total**' if k == 'wall' else fmt(k, tot.get(k)) for k, _ in COLS)
    return '\n'.join([head, sep, *body, total])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('--csv', type=Path)
    ap.add_argument('--md', type=Path)
    ap.add_argument('--json', type=Path, help='default <run>/turn_table.json')
    a = ap.parse_args()
    rows = table(a.run)
    clean = [{k: v for k, v in r.items() if not k.startswith('_')} for r in rows]
    (a.json or a.run / 'turn_table.json').write_text(json.dumps(clean, indent=1))
    if a.csv:
        with open(a.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(clean[0]))
            w.writeheader()
            w.writerows(clean)
    md = to_md(rows)
    if a.md:
        a.md.write_text(md + '\n')
    print(md)


if __name__ == '__main__':
    main()
