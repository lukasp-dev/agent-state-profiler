"""Where the episode time went: the agent's own LLM calls, the memory system, the environment.

Reads a run's trace-*.jsonl and splits the episodes' wall time by who was working. The runner
is sequential, so inside an episode the time is one of
  agent LLM      the runner's LLM.* calls (deciding the next action)
  memory system  the runner's memory.* calls (memory.http: retrieval before a turn, update after
                 an episode), split by what the memory service did meanwhile: its own LLM calls
                 (fact extraction, update decisions), embedding calls, store writes (vector
                 store, sqlite, graph db), and the rest (its Python)
  env            the runner's environment.* calls (WebShop step / reset / observation)
  other          runner glue and anything untraced
The memory backend is whatever name follows memory.update. / memory.retrieval. in the memory
service's root operations (mem0, letta, hipporag, store, vector ...), so every baseline gets the
same numbers and they compare across runs. Processes are told apart by what they emit: the
runner writes episode_start, the memory service writes memory.update.* roots; no resources.jsonl
needed, so this also works for runs without the resource sampler.

  python -m agent_state_profiler.analysis.memory_split <run dir>       prints the split

views/site.py stores split() in each run's record (the website's run summary);
views/resource_view.py uses backend_of() to name the memory backend.
"""
import json
import re
import sys
from pathlib import Path

from agent_state_profiler.opnames import canon

STORE_RE = re.compile(r'sqlite|qdrant|vector|store|faiss|chroma|index|graph|neo4j|\bdb\b|history|upsert|insert', re.I)
EMBED_RE = re.compile(r'embed', re.I)
MEMORY_ROOT_PREFIXES = ('memory.update.', 'memory.retrieval.', 'memory.init.')
NS_PER_S = 1e9


def kind(op, group):
    """One of agent_llm, mem_op, mem_llm, mem_embed, mem_store, mem_other, env, runner_mem,
    runner_other, other for an action, from its operation name and the process group."""
    if group == 'memory':
        if op.startswith('memory.'):
            return 'mem_op'
        if EMBED_RE.search(op):
            return 'mem_embed'
        if op.startswith('LLM.'):
            return 'mem_llm'
        if STORE_RE.search(op):
            return 'mem_store'
        return 'mem_other'
    if group == 'runner':
        if op.startswith('memory.'):
            return 'runner_mem'
        if op.startswith(('environment.', 'env.')):
            return 'env'
        if op.startswith('LLM.') and not EMBED_RE.search(op):
            return 'agent_llm'
        return 'runner_other'
    return 'other'


def _actions(run):
    """[(start_ns, end_ns, op, pid, root, info, leaf)] from the trace files, with the pids that
    emitted episode events (runner) and memory.* roots (memory service)."""
    starts, acts, eps, open_ep, children = {}, [], [], {}, set()
    runner_pids, memory_pids = set(), set()
    for path in sorted(Path(run).glob('trace-*.jsonl')):
        with open(path) as f:
            for line in f:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                k, m = e.get('kind'), e.get('mono_ns')
                if m is None:
                    continue
                if k == 'action_start':
                    starts[e['action_id']] = (m, e)
                    if e.get('parent_action_id'):
                        children.add(e['parent_action_id'])
                    op = canon(e.get('operation')) or ''
                    if op.startswith(MEMORY_ROOT_PREFIXES) and e.get('parent_action_id') is None:
                        memory_pids.add(e.get('pid'))
                elif k in ('action_end', 'action_error'):
                    st = starts.pop(e.get('action_id'), None)
                    if st:
                        info = {}
                        v = e.get('vllm')
                        if isinstance(v, dict):
                            info['gen_tok'] = v.get('generation_tokens_total')
                            info['prompt_tok'] = v.get('prompt_tokens_total')
                        acts.append([st[0], m, canon(st[1].get('operation')) or '?', st[1].get('pid'),
                                     st[1].get('parent_action_id') is None, info, e.get('action_id')])
                elif k == 'episode_start':
                    runner_pids.add(e.get('pid'))
                    open_ep[(e.get('session_id'), e.get('step'))] = m
                elif k == 'episode_end':
                    key = (e.get('session_id'), e.get('step'))
                    if key in open_ep:
                        eps.append((open_ep.pop(key), m))
    for a in acts:                   # leaf: no action nested inside it
        a[6] = a[6] not in children
    acts.sort()
    eps.sort()
    return acts, eps, runner_pids, memory_pids


def _seconds_in(episodes, a, b):
    """Seconds of [a, b] (ns) inside the episodes."""
    t = 0
    for s, e in episodes:
        lo, hi = max(a, s), min(b, e)
        if hi > lo:
            t += hi - lo
    return t / NS_PER_S


def _r1(x):
    return round(x, 1)


def backend_of(ops):
    """The memory backend: the most common name after memory.update. / .retrieval. / .init."""
    names = {}
    for op in ops:
        for p in MEMORY_ROOT_PREFIXES:
            if op.startswith(p):
                names[op[len(p):]] = names.get(op[len(p):], 0) + 1
    return max(names, key=names.get) if names else None


def split(run):
    """The split for the whole run (every episode), as a dict of seconds, counts and tokens.
    None when the run has no trace."""
    acts, eps, runner_pids, memory_pids = _actions(run)
    if not acts:
        return None

    def group(pid):
        return 'runner' if pid in runner_pids else 'memory' if pid in memory_pids else 'other'

    ep_s = sum(e - s for s, e in eps) / NS_PER_S
    out = dict(backend=backend_of(a[2] for a in acts if group(a[3]) == 'memory'), episodes=len(eps), episode_s=round(ep_s, 1))
    secs, counts, gen, prompt = {}, {}, {}, {}
    for s, e, op, pid, root, info, leaf in acts:
        k = kind(op, group(pid))
        if k == 'mem_op':
            k = 'mem_update' if '.update.' in op else 'mem_retrieval' if '.retrieval.' in op else 'mem_init'
            if not root:
                continue
        elif k in ('mem_llm', 'mem_embed', 'mem_store', 'mem_other') and not leaf:
            continue        # containers (mem0.add, _add_to_vector_store) hold the leaves' time
        d = _seconds_in(eps, s, e) if eps else (e - s) / NS_PER_S
        secs[k] = secs.get(k, 0) + d
        counts[k] = counts.get(k, 0) + 1
        if info.get('gen_tok'):
            gen[k] = gen.get(k, 0) + int(info['gen_tok'])
        if info.get('prompt_tok'):
            prompt[k] = prompt.get(k, 0) + int(info['prompt_tok'])
    mem_wall = secs.get('runner_mem', 0)
    mem_llm, mem_embed, mem_store = secs.get('mem_llm', 0), secs.get('mem_embed', 0), secs.get('mem_store', 0)
    out.update(
        agent_llm_s=_r1(secs.get('agent_llm', 0)), agent_llm_calls=counts.get('agent_llm', 0),
        agent_gen_tok=gen.get('agent_llm', 0), agent_prompt_tok=prompt.get('agent_llm', 0),
        memory_s=_r1(mem_wall), memory_llm_s=_r1(mem_llm), memory_llm_calls=counts.get('mem_llm', 0),
        memory_gen_tok=gen.get('mem_llm', 0), memory_prompt_tok=prompt.get('mem_llm', 0),
        memory_embed_s=_r1(mem_embed), memory_embed_calls=counts.get('mem_embed', 0),
        memory_store_s=_r1(mem_store), memory_store_calls=counts.get('mem_store', 0),
        memory_other_s=_r1(max(0, mem_wall - mem_llm - mem_embed - mem_store)),   # its Python outside the leaves
        memory_updates=counts.get('mem_update', 0), memory_update_s=_r1(secs.get('mem_update', 0)),
        memory_retrievals=counts.get('mem_retrieval', 0), memory_retrieval_s=_r1(secs.get('mem_retrieval', 0)),
        env_s=_r1(secs.get('env', 0)), env_calls=counts.get('env', 0),
    )
    out['other_s'] = _r1(max(0, ep_s - out['agent_llm_s'] - out['memory_s'] - out['env_s']))
    return out


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    s = split(Path(sys.argv[1]))
    if not s:
        sys.exit('no trace in that run')
    ep = s['episode_s'] or 1
    print(f"memory backend: {s['backend']}   episodes: {s['episodes']}   episode time: {ep / 60:.1f} min")
    for k, lab in (('agent_llm_s', 'agent LLM'), ('memory_s', 'memory system'), ('memory_llm_s', '  its LLM calls'),
                   ('memory_embed_s', '  its embedding calls'), ('memory_store_s', '  its store writes'),
                   ('memory_other_s', '  its other work'), ('env_s', 'environment'), ('other_s', 'other')):
        print(f"{lab:24} {s[k] / 60:6.1f} min  {100 * s[k] / ep:5.1f}%")
    print(f"agent LLM calls {s['agent_llm_calls']} ({s['agent_gen_tok']} generated tokens); memory LLM calls "
          f"{s['memory_llm_calls']} ({s['memory_gen_tok']} generated); updates {s['memory_updates']}, "
          f"retrievals {s['memory_retrievals']}, embeddings {s['memory_embed_calls']}, store writes {s['memory_store_calls']}")


if __name__ == '__main__':
    main()
