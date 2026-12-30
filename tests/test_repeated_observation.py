"""Each observation reaches the agent once; everything else about MemoryArena's episode is unchanged."""
import argparse
import copy
import sys
from collections import defaultdict
from pathlib import Path

import pytest

from agent_state_profiler.paths import arena
from agent_state_profiler.workloads.shopping import repeated_observation as ro


def test_drop_only_an_exact_repeat():
    u, a = dict(role='user', content='x'), dict(role='assistant', content='x')
    assert ro.drop([u, dict(u)]) == [u]
    assert ro.drop([a, u]) == [a, u] and ro.drop([a, dict(a)]) == [a, a] and ro.drop([u]) == [u]
    assert ro.drop([u, dict(role='user', content='y')]) == [u, dict(role='user', content='y')]


def _episode(monkeypatch, keep):
    """MemoryArena's own run_episode with a scripted LLM and shop; returns (prompts, stored, artifact)."""
    monkeypatch.syspath_prepend(str(arena()))
    # only the travel environment needs `datasets`; MemoryArena skips it when missing (saves minutes of imports)
    monkeypatch.setitem(sys.modules, 'datasets', None)
    runner = pytest.importorskip('run_shopping')
    monkeypatch.setenv('ASP_KEEP_REPEATED_OBSERVATION', keep)
    prompts, stored = [], []

    class Agent(runner.WebShopAgent):
        def __init__(self, **k):
            self.turns = []

        def act_with_messages(self, messages):
            prompts.append(copy.deepcopy(messages))
            self._last_raw_output = f'search[{len(prompts)}]'
            self._last_reasoning_content = None
            return self._last_raw_output

    class Env:
        def __init__(self, **k):
            self.n = 0

        def reset(self):
            return dict(state='page 0')

        def step(self, action, **k):
            self.n += 1
            return dict(observation=dict(state=f'page {self.n}'), reward=0, done=self.n == 4, info={})

        def close(self):
            pass

    class Memory:
        def wrap_user_prompt(self, p):
            return f'<memory_context>\nNone\n</memory_context>\nUser: {p}'

        def add(self, e):
            stored.append(e)
    ro.install(Agent)
    monkeypatch.setattr(runner, 'WebShopAgent', Agent)
    monkeypatch.setattr(runner, 'EnvironmentClient', Env)
    monkeypatch.setattr(runner, 'ensure_upstream_bootstrap', lambda a: None)
    monkeypatch.setattr(runner, 'build_env_config', lambda *a: {})
    args = argparse.Namespace(**defaultdict(lambda: None, model_name='m', temperature=0, max_tokens=1, api_key='',
                              model_base_url='', action_format='react', env_name='e', env_server_url='',
                              env_timeout=1, max_rounds=10, save_trajectories=False))
    art = runner.run_episode(args, Path('t.json'), Path('e.json'), {}, 'task', Memory(), 1)
    assert art['error'] is None
    return prompts, stored, art


def pages(messages):
    """The env observations ('page N') in a message list, in order."""
    return [m['content'] for m in messages if m['content'].startswith('page')]


def test_real_episode_sends_each_page_once(monkeypatch):
    up, up_mem, _ = _episode(monkeypatch, '1')         # upstream: the repeated observation kept
    fx, fx_mem, art = _episode(monkeypatch, '0')       # fixed: each observation once
    assert pages(up[-1]) == ['page 1', 'page 1', 'page 2', 'page 2', 'page 3', 'page 3']
    assert pages(fx[-1]) == ['page 1', 'page 2', 'page 3']
    assert fx[0] == up[0] and len(fx) == len(up) == 4        # turn 1 and the number of turns
    assert fx_mem == up_mem and len(fx_mem) == 4             # what memory stores
    for a, b in zip(fx, fx[1:]):                             # still a growing prefix (KV cache reuse)
        assert b[:len(a)] == a
    for t in art['turns']:
        assert t['assistant_message_index'] == len(t['input_messages'])
    assert pages(art['conversation']) == ['page 1', 'page 2', 'page 3', 'page 4']
