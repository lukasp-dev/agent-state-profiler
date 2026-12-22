"""Per-turn breakdown of a run: one row per agent turn (episode step, turn), with where its time
went across processes.

    python -m agent_state_profiler.analysis.turn_table <run dir> [--csv FILE] [--md FILE]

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
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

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


def load(run):
    files = sorted(glob.glob(str(Path(run) / 'trace-*.jsonl'))) or [str(Path(run) / 'trace.jsonl')]
    starts, ends, other = {}, {}, []
    for f in files:
        for line in open(f, errors='replace'):
            try:
                e = json.loads(line)
            except ValueError:
                continue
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
        acts[aid] = dict(id=aid, op=canon(s.get('operation')), parent=s.get('parent_action_id'), t0=s['mono_ns'], t1=e['mono_ns'],
                         dur=(e['mono_ns'] - s['mono_ns']) / 1e9, ctx=s.get('context') or {}, end=e,
                         wall=s.get('time_ns'), start_ev=s)
    return acts, other


def ancestors(acts, a):
    seen = 0
    while a and seen < 64:
        p = acts.get(a.get('parent'))
        if p is None:
            return
        yield p
        a, seen = p, seen + 1


def gpu_series(run):
    """[(mono_ns, util of each GPU)] from resources.jsonl."""
    out = []
    p = Path(run) / 'resources.jsonl'
    if not p.exists():
        return out
    for line in open(p):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get('kind') == 'res_sample' and r.get('gpu'):
            out.append((r['mono_ns'], {g['index']: g.get('util') for g in r['gpu']}))
    return out


def table(run):
    acts, other = load(run)
    turns = sorted((a for a in acts.values() if a['op'] == AGENT), key=lambda a: a['t0'])
    if not turns:
        raise SystemExit(f'{run}: no {AGENT} actions in the trace')
    bounds = [a['t0'] for a in turns]
    t_first, wall_first = turns[0]['t0'], turns[0]['wall']

    def turn_of(t):
        i = bisect_right(bounds, t) - 1
        return i if i >= 0 else None

    rows = []
    for i, a in enumerate(turns):
        t_end = bounds[i + 1] if i + 1 < len(bounds) else max(x['t1'] for x in acts.values())
        rows.append(dict(_t0=a['t0'], _t1=t_end, step=a['ctx'].get('episode_step'), turn=a['ctx'].get('turn_idx'),
                         wall=a['wall'], plus=(a['t0'] - t_first) / 1e9, turn_s=(t_end - a['t0']) / 1e9,
                         agent_s=a['dur'], agent_llm_calls=0, agent_ptok=0, agent_ctok=0, agent_queue_s=0.0,
                         agent_prefill_s=0.0, agent_decode_s=0.0, agent_ttft_s=0.0, _agent_cached=0, forced=0,
                         env_s=0.0, search_s=0.0, retr_s=0.0, mem0_s=0.0, mem_llm_s=0.0, mem_llm_calls=0,
                         mem_llm_ptok=0, mem_llm_ctok=0, mem_llm_decode_s=0.0, embed_s=0.0, embed_n=0, qdrant_s=0.0,
                         qdrant_n=0, sqlite_s=0.0, add=0, update=0, delete=0, none=0, cpu_s=0.0,
                         states_new=0, states_read=0))
    for x in acts.values():
        i = turn_of(x['t0'])
        if i is None:
            continue
        r, op, end = rows[i], x['op'], x['end']
        th = end.get('thread') or {}
        if th.get('thread_cpu_ns'):
            r['cpu_s'] += th['thread_cpu_ns'] / 1e9
        anc = {p['op'] for p in ancestors(acts, x)}
        if op == LLM:
            u = ((end.get('result') or {}).get('usage') or {}) if isinstance(end.get('result'), dict) else {}
            v = end.get('vllm') or {}
            pt, ct = u.get('prompt_tokens') or int(v.get('prompt_tokens_total') or 0), \
                u.get('completion_tokens') or int(v.get('generation_tokens_total') or 0)
            if AGENT in anc:
                r['agent_llm_calls'] += 1
                r['agent_ptok'] += pt
                r['agent_ctok'] += ct
                r['agent_queue_s'] += v.get('request_queue_time_seconds_sum') or 0
                r['agent_prefill_s'] += v.get('request_prefill_time_seconds_sum') or 0
                r['agent_decode_s'] += v.get('request_decode_time_seconds_sum') or 0
                r['agent_ttft_s'] += v.get('time_to_first_token_seconds_sum') or 0
                r['_agent_cached'] += v.get('prefix_cache_hits_total') or 0
            elif ADD in anc:
                r['mem_llm_s'] += x['dur']
                r['mem_llm_calls'] += 1
                r['mem_llm_ptok'] += pt
                r['mem_llm_ctok'] += ct
                r['mem_llm_decode_s'] += v.get('request_decode_time_seconds_sum') or 0
        elif op in ENV_OPS:
            r['env_s'] += x['dur']
        elif op.startswith(SEARCH_OPS):
            r['search_s'] += x['dur']
        elif op == RETR:
            r['retr_s'] += x['dur']
        elif op == ADD:
            r['mem0_s'] += x['dur']
            res = end.get('result')
            for m in (res.get('results') if isinstance(res, dict) else None) or []:
                ev = str(m.get('event', '')).lower()
                if ev in ('add', 'update', 'delete', 'none'):
                    r[ev] += 1
        elif op in EMBED:
            r['embed_s'] += x['dur']
            r['embed_n'] += 1
        elif op in QDRANT:
            r['qdrant_s'] += x['dur']
            r['qdrant_n'] += 1
        elif op in SQLITE:
            r['sqlite_s'] += x['dur']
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
    # GPU of the agent's LLM: the one busiest during agent calls
    gs = gpu_series(run)
    if gs:
        busy = defaultdict(float)
        for t, u in gs:
            i = turn_of(t)
            if i is not None and rows[i]['agent_llm_calls']:
                for g, v in u.items():
                    busy[g] += v or 0
        g0 = max(busy, key=busy.get) if busy else None
        if g0 is not None:
            for r in rows:
                v = [u.get(g0) for t, u in gs if r['_t0'] <= t < r['_t1'] and u.get(g0) is not None]
                r['gpu_util'] = round(sum(v) / len(v), 1) if v else None
    for r in rows:
        r['plus_end'] = r['plus'] + r['turn_s']                # turn ends (s since the first turn)
        r['wall_end'] = (r['wall'] + int(r['turn_s'] * 1e9)) if r['wall'] else None
        r['other_s'] = max(0.0, r['turn_s'] - r['agent_s'] - r['env_s'] - r['retr_s'] - r['mem0_s'])
        r['agent_tok_s'] = round(r['agent_ctok'] / r['agent_decode_s'], 1) if r['agent_decode_s'] else None
        r['agent_cache_pct'] = round(100 * r['_agent_cached'] / r['agent_ptok'], 1) if r['agent_ptok'] else None
    return rows


COLS = [('wall', 'wall'), ('plus', '+t'), ('step', 'step'), ('turn', 'turn'), ('turn_s', 'turn_s'),
        ('agent_s', 'agent_s'), ('agent_llm_calls', 'llm'), ('agent_ptok', 'ptok'), ('agent_ctok', 'ctok'),
        ('agent_queue_s', 'queue_s'), ('agent_prefill_s', 'prefill_s'), ('agent_decode_s', 'decode_s'),
        ('agent_ttft_s', 'ttft_s'), ('agent_tok_s', 'tok/s'), ('agent_cache_pct', 'cache%'), ('forced', 'forced'),
        ('env_s', 'env_s'), ('retr_s', 'retr_s'), ('mem0_s', 'mem0_s'), ('mem_llm_s', 'mem_llm_s'),
        ('mem_llm_calls', 'mem_llm'), ('mem_llm_ptok', 'mem_ptok'), ('mem_llm_ctok', 'mem_ctok'),
        ('embed_n', 'embed_n'), ('embed_s', 'embed_s'), ('qdrant_s', 'qdrant_s'), ('sqlite_s', 'sqlite_s'),
        ('add', 'add'), ('update', 'upd'), ('delete', 'del'), ('none', 'none'), ('other_s', 'other_s'),
        ('cpu_s', 'cpu_s'), ('states_new', 'new'), ('states_read', 'read'), ('gpu_util', 'gpu%')]


def fmt(k, v):
    if v is None:
        return ''
    if k == 'wall':
        import time
        return time.strftime('%H:%M:%S', time.localtime(v / 1e9)) if v else ''
    if k == 'plus':
        s = int(v)
        return f'{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}'
    if isinstance(v, float):
        return f'{v:.1f}' if abs(v) >= 0.1 or v == 0 else f'{v:.2f}'
    return str(v)


def to_md(rows):
    head = '| ' + ' | '.join(h for _, h in COLS) + ' |'
    sep = '| ' + ' | '.join('---' for _ in COLS) + ' |'
    body = ['| ' + ' | '.join(fmt(k, r.get(k)) for k, _ in COLS) + ' |' for r in rows]
    tot = {k: sum(r[k] for r in rows if isinstance(r.get(k), (int, float)))
           for k, _ in COLS if k not in ('wall', 'plus', 'step', 'turn', 'agent_tok_s', 'agent_cache_pct', 'gpu_util')}
    dec = sum(r['agent_decode_s'] for r in rows)
    tot['agent_tok_s'] = round(sum(r['agent_ctok'] for r in rows) / dec, 1) if dec else None
    total = '| ' + ' | '.join('**total**' if k == 'wall' else fmt(k, tot.get(k)) for k, _ in COLS) + ' |'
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
