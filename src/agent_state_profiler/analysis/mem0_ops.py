"""What the machine was doing while each Mem0 operation ran: one record per mem0.add /
mem0.search, with its internal steps and the GPU / memory / CPU samples of the same interval.

    python -m agent_state_profiler.analysis.mem0_ops <run dir> [--out FILE] [--pad S]

Feeds the run website's Mem0 view: views/site.py --build runs it for every run with a trace
(a run without Mem0 operations exits non-zero and is marked .site-no-mem0).

Output (default <run dir>/mem0_ops.json): {"hardware": ..., "ops": [...]}. hardware is
analysis/hardware.py's record of the machine (GPU model and memory, cores, RAM, each vLLM
server's KV cache), so the series below can be read against the whole. ops is a list of
operations, each with
  op, step, t0 / t1 (start / end, s since the run's first traced action), wall (start, ns since
  the epoch), dur_s, facts (add / update / ...)
  actions   every traced action of any process that started during the operation, per
            operation and process: count, total time, own time (minus its children), p50 /
            p90 / max duration
  tree      every action inside the operation (any depth) with its depth, times and
            details; LLM calls also carry 'parts': vLLM queue / prefill / decode and the
            output's facts or memory items (estimated times, see mem0_steps.llm_parts)
  mem0_own_s  time spent in Mem0's own code: the own time of mem0.add / _add_to_vector_store
            (and the server's memory.update wrapper), i.e. outside LLM, embedding, vector
            store and history calls
  spans     its sub-actions in time order: Mem0's LLM calls (role 'extract' for the first call
            of an add - fact extraction - and 'update' for the following ones - the decision
            to add / update / delete), embeddings, vector-store calls, history writes; each
            with start / end relative to the operation, tokens and vLLM prefill / decode time
  series    resources.jsonl samples from --pad (3) s before to --pad s after the operation,
            relative times, with
              gpu      util %, memory-bandwidth util %, memory used GB, power W, SM clock MHz,
                       PCIe rx / tx MB/s of the GPU that serves the LLM (the one running the
                       'llm' process group), plus memory used by each process group on it
              vllm     requests running / waiting, KV-cache use %, of the LLM server
              groups   per process group (memory = the Mem0 server, llm, embed, runner): CPU %
                       (one core = 100), RSS / PSS GB, minor / major page faults per s, IPC and
                       approximate DRAM traffic MB/s from LLC misses (user space only)
              node     MemAvailable / page cache GB; job cgroup memory GB
The sample period is the resource sampler's (ASP_RES_PERIOD_S, 1 s by default), so steps
shorter than that are seen only through their sums; set ASP_RES_PERIOD_S=0.2 for a run to
look closer.
"""
import argparse
import json
from bisect import bisect_left, bisect_right
from pathlib import Path

from agent_state_profiler.analysis.hardware import hardware
from agent_state_profiler.analysis.mem0_series import llm_gpu_index, pid_groups, samples, series
from agent_state_profiler.analysis.mem0_steps import (
    LLM_OP, action_table, children_by_parent, clip, descendants, detail, self_times, tree)
from agent_state_profiler.analysis.turn_table import load

OPS = ('mem0.add', 'mem0.search')
SPAN_OPS = {LLM_OP: 'llm', 'mem0.embed': 'embed', 'qdrant.search': 'qdrant',
            'qdrant.insert': 'qdrant', 'qdrant.update': 'qdrant', 'qdrant.get': 'qdrant', 'qdrant.delete': 'qdrant',
            'mem0.sqlite.add_history': 'sqlite', 'mem0.sqlite.get_history': 'sqlite'}
# operations whose own time is Mem0's own code
MEM0_OWN = ('mem0.add', 'mem0._add_to_vector_store', 'memory.update.mem0', 'mem0.search', 'memory.retrieval.mem0')
DEFAULT_CLK_TCK = 100
NS_PER_S = 1e9
ADDS_PRINTED = 30


def _span(k, kind, a, n_llm):
    """One sub-action of operation a; n_llm counts the LLM calls so far, this one included."""
    s = dict(kind=kind, op=k['op'], start=round((k['t0'] - a['t0']) / NS_PER_S, 3),
             end=round((k['t1'] - a['t0']) / NS_PER_S, 3))
    try:
        s.update(detail(k))
    except Exception as e:                  # never lose the step for a field it lacks
        s['detail_error'] = repr(e)
    if kind == 'llm':
        s['role'] = 'extract' if (a['op'] == 'mem0.add' and n_llm == 1) else 'update'
        res = k['end'].get('result')
        usage = (res.get('usage') or {}) if isinstance(res, dict) else {}
        v = k['end'].get('vllm') or {}
        s.update(ptok=usage.get('prompt_tokens'), ctok=usage.get('completion_tokens'),
                 prefill_s=v.get('request_prefill_time_seconds_sum'), decode_s=v.get('request_decode_time_seconds_sum'),
                 ttft_s=v.get('time_to_first_token_seconds_sum'), cached=v.get('prefix_cache_hits_total'))
    return s


def _spans(a, children):
    spans, n_llm = [], 0
    for k in sorted(descendants(children, a), key=lambda x: x['t0']):
        kind = SPAN_OPS.get(k['op'])
        if not kind:
            continue
        if kind == 'llm':
            n_llm += 1
        spans.append(_span(k, kind, a, n_llm))
    return spans


def _results(a):
    """The memory items mem0 returned (each with its event: ADD / UPDATE / ...)."""
    res = a['end'].get('result')
    return (res.get('results') if isinstance(res, dict) else None) or []


def _fact_counts(a):
    facts = {}
    for m in _results(a):
        event = str(m.get('event', '')).lower()
        facts[event] = facts.get(event, 0) + 1
    return facts


def _changes(a):
    return [dict(event=m.get('event'), memory=clip(m.get('memory'), 400),
                 previous=clip(m.get('previous_memory'), 400) if m.get('previous_memory') else None)
            for m in _results(a)]


def _input_text(a):
    """What the operation was given: the messages of an add, the query of a search."""
    start = a.get('start_ev') or {}
    kw = start.get('kwargs') or {}
    given = kw.get('messages') or kw.get('query') or start.get('args')
    if isinstance(given, list):
        given = '\n\n'.join(str(m.get('content') if isinstance(m, dict) else m) for m in given)
    return clip(given or '', 4000)


def _step(a, turns):
    """The episode step of a: its own context's, else that of the last agent turn before it
    (Mem0 calls carry no episode step)."""
    step = a['ctx'].get('episode_step')
    if step is None:
        prior = [st for t, st in turns if t <= a['t0']]
        step = prior[-1] if prior else None
    return step


def ops(run, pad=3.0):
    """One record per Mem0 operation of the run (see the module doc), in start order."""
    acts, _ = load(run)
    if not acts:
        return []
    t_first = min(a['t0'] for a in acts.values())
    S, meta = samples(run)
    clk = meta.get('clk_tck') or DEFAULT_CLK_TCK
    gpu_idx = llm_gpu_index(S)
    times = [r['mono_ns'] for r in S]
    selft, groups = self_times(acts), pid_groups(S)
    children = children_by_parent(acts)
    turns = sorted((x['t0'], x['ctx'].get('episode_step')) for x in acts.values() if x['op'] == 'agent.generate_action')
    pad_ns = int(pad * NS_PER_S)
    out = []
    for a in sorted((x for x in acts.values() if x['op'] in OPS), key=lambda x: x['t0']):
        spans = _spans(a, children)
        i0, i1 = bisect_left(times, a['t0'] - pad_ns), bisect_right(times, a['t1'] + pad_ns) - 1
        own = [a] + descendants(children, a)
        out.append(dict(op=a['op'], step=_step(a, turns), t0=round((a['t0'] - t_first) / NS_PER_S, 2),
                        t1=round((a['t1'] - t_first) / NS_PER_S, 2), wall=a.get('wall'),
                        dur_s=round(a['dur'], 2), facts=_fact_counts(a), input=_input_text(a), changes=_changes(a),
                        actions=action_table(acts, selft, groups, a['t0'], a['t1']),
                        tree=tree(children, a, groups),
                        mem0_own_s=round(sum(selft.get(x['id'], 0.0) for x in own if x['op'] in MEM0_OWN), 4),
                        spans=spans, gpu_index=gpu_idx,
                        series=series(S, i0, i1, clk, gpu_idx, a['t0']) if S else []))
    return out


def print_summary(res, dest):
    adds = [o for o in res if o['op'] == 'mem0.add']
    print(f'{len(res)} Mem0 operations ({len(adds)} add), {sum(len(o["series"]) for o in res)} samples '
          f'-> {dest}')
    for o in adds[:ADDS_PRINTED]:
        llm = [s for s in o['spans'] if s['kind'] == 'llm']
        gpu_util = [x['gpu']['util'] for x in o['series'] if x.get('gpu') and 0 <= x['t'] <= o['dur_s']]
        mem0_rss = [x['groups'].get('memory', {}).get('rss_gb') for x in o['series'] if 'memory' in x.get('groups', {})]
        print(f"  step {o['step']}  t0 {o['t0']:7.1f}s  {o['dur_s']:6.1f}s  llm {len(llm)} "
              f"({sum(s['ctok'] or 0 for s in llm)} out tok)  facts {o['facts']}  "
              f"gpu util mean {sum(gpu_util) / len(gpu_util) if gpu_util else 0:.0f}%  "
              f"mem0 rss max {max(mem0_rss) if mem0_rss else 0:.2f} GB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--pad', type=float, default=3.0)
    a = ap.parse_args()
    res = ops(a.run, a.pad)
    if not res:
        raise SystemExit(f'{a.run}: no Mem0 operations in the trace')
    dest = a.out or a.run / 'mem0_ops.json'
    dest.write_text(json.dumps(dict(hardware=hardware(a.run), ops=res), separators=(',', ':')))
    print_summary(res, dest)


if __name__ == '__main__':
    main()
