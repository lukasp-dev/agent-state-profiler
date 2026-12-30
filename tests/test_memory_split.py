"""analysis/memory_split.py: episode time by agent LLM / memory system / env, for any backend."""
import json

from agent_state_profiler.analysis.memory_split import backend_of, kind, split

S = 1_000_000_000


def _ev(kind_, pid, aid, op=None, parent=None, t=0, **extra):
    e = dict(kind=kind_, pid=pid, mono_ns=t, time_ns=t, session_id='s', action_id=aid, operation=op,
             parent_action_id=parent)
    e.update(extra)
    return e


def _write(run, pid, events):
    with open(run / f'trace-{pid}.jsonl', 'w') as f:
        for e in events:
            f.write(json.dumps(e) + '\n')


def test_split_counts_leaves_and_names_the_backend(tmp_path):
    R, M = 100, 200          # runner pid, memory-service pid
    runner = [
        dict(kind='episode_start', pid=R, mono_ns=0, time_ns=0, session_id='s', step=1),
        _ev('action_start', R, 'r1', 'agent.generate_action', t=0),
        _ev('action_start', R, 'r2', 'LLM.chat.completions.create', parent='r1', t=1 * S),
        _ev('action_end', R, 'r2', t=11 * S, vllm={'generation_tokens_total': 100}),
        _ev('action_end', R, 'r1', t=11 * S),
        _ev('action_start', R, 'r3', 'environment.http', t=11 * S),
        _ev('action_end', R, 'r3', t=12 * S),
        _ev('action_start', R, 'r4', 'memory.http', t=12 * S),
        _ev('action_end', R, 'r4', t=32 * S),
        dict(kind='episode_end', pid=R, mono_ns=33 * S, time_ns=33 * S, session_id='s', step=1),
    ]
    memory = [
        _ev('action_start', M, 'm1', 'memory.update.foo', t=12 * S),
        _ev('action_start', M, 'm2', 'foo.add', parent='m1', t=12 * S),                 # container
        _ev('action_start', M, 'm3', 'LLM.chat.completions.create', parent='m2', t=13 * S),
        _ev('action_end', M, 'm3', t=28 * S, vllm={'generation_tokens_total': 300}),
        _ev('action_start', M, 'm4', 'embedding.http', parent='m2', t=28 * S),
        _ev('action_end', M, 'm4', t=29 * S),
        _ev('action_start', M, 'm5', 'foo.sqlite.add_history', parent='m2', t=29 * S),
        _ev('action_end', M, 'm5', t=30 * S),
        _ev('action_end', M, 'm2', t=31 * S),
        _ev('action_end', M, 'm1', t=32 * S),
    ]
    _write(tmp_path, R, runner)
    _write(tmp_path, M, memory)
    s = split(tmp_path)
    assert s['backend'] == 'foo' and s['episodes'] == 1 and s['episode_s'] == 33.0
    assert s['agent_llm_s'] == 10.0 and s['agent_llm_calls'] == 1 and s['agent_gen_tok'] == 100
    assert s['env_s'] == 1.0 and s['env_calls'] == 1
    assert s['memory_s'] == 20.0 and s['memory_updates'] == 1 and s['memory_update_s'] == 20.0
    assert s['memory_llm_s'] == 15.0 and s['memory_llm_calls'] == 1 and s['memory_gen_tok'] == 300
    assert s['memory_embed_s'] == 1.0 and s['memory_store_s'] == 1.0
    assert s['memory_other_s'] == 3.0           # the container's own time, not double counted
    assert s['other_s'] == 2.0                  # 33 - 10 - 20 - 1: runner glue


def test_kind_and_backend():
    assert kind('LLM.chat.completions.create', 'runner') == 'agent_llm'
    assert kind('LLM.chat.completions.create', 'memory') == 'mem_llm'
    assert kind('mem0.embed', 'memory') == 'mem_embed'
    assert kind('mem0.sqlite.add_history', 'memory') == 'mem_store'
    assert kind('memory.http', 'runner') == 'runner_mem'
    assert kind('environment.http', 'runner') == 'env'
    assert kind('webshop.step', 'env') == 'other'
    assert backend_of(['memory.update.letta', 'memory.retrieval.letta', 'letta.search']) == 'letta'
    assert backend_of(['LLM.chat.completions.create']) is None


def test_split_without_trace(tmp_path):
    assert split(tmp_path) is None
