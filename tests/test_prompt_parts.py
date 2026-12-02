"""The agent's prompt is made of states: memory block, env observations (created by the env
server, EXTRACTED_FROM the WebShop session), earlier replies, and fixed prompt messages.
Mem0's update lookups are READs of existing memories. The labeler keeps the first
submission of one state's text."""
import json
import os
import subprocess
import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[1] / 'src')

SCRIPT = r'''
from types import SimpleNamespace as NS
from agent_state_profiler.tracing import state_access as st
from agent_state_profiler.tracing.trace import observe

class Env:                                 # env server: WebShopEnvironment._build_observation
    def _build_observation(self, text):
        return {'state': text, 'upstream_env_id': 7}
class EnvClient:                           # runner: EnvironmentClient._post
    def _post(self, path, payload):
        return {'observation': Env()._build_observation(payload['obs'])}
class Mem:                                 # runner: MemoryClient._post
    def _post(self, path, payload):
        return {'prompt': '<memory_context>\n<memory>likes blue</memory>\n</memory_context>\nUser: ' + payload['q']}
class LLM:
    def create(self, messages):
        return NS(id='c%d' % len(messages), usage=None,
                  choices=[NS(message=NS(content='search[blue]'), finish_reason='stop')])

observe(Env, '_build_observation', 'webshop.observation', around=st.around_env_observation)
observe(EnvClient, '_post', 'environment.http', around=st.around_runner_env_post)
observe(Mem, '_post', 'memory.http', around=st.around_runner_memory_post)
observe(LLM, 'create', 'LLM.create', around=st.around_runner_llm)

# Mem0: a search inside _add_to_vector_store is an update lookup, a plain search is not
class Qdrant:
    def search(self, query):
        return [NS(id='m1', score=0.9, payload={'data': 'likes blue'})]
observe(Qdrant, 'search', 'qdrant.search', around=st.around_qdrant_search)
class Memory:
    def _add_to_vector_store(self):
        return Qdrant().search('x')
Memory._add_to_vector_store = st.mem0_mark_update_lookup(Memory._add_to_vector_store)
observe(Memory, '_add_to_vector_store', 'mem0._add_to_vector_store')
Memory()._add_to_vector_store()
Qdrant().search('y')

sys_p = {'role': 'system', 'content': 'You are a WebShop agent. Reply with one action.'}
obs1, obs2 = 'Instruction: buy a blue shirt [SEP] Search', 'Results: B0AAA blue shirt $10'
o = EnvClient()._post('/reset', {'obs': obs1})['observation']['state']
wrapped = Mem()._post('/memory/wrap_user_prompt', {'q': o})['prompt']
conv = [sys_p, {'role': 'user', 'content': wrapped}]
r = LLM().create(messages=conv)
o2 = EnvClient()._post('/step', {'obs': obs2})['observation']['state']
conv = conv + [{'role': 'assistant', 'content': 'search[blue]'}, {'role': 'user', 'content': o2}]
LLM().create(messages=conv)
'''


def _events(tmp_path):
    return sorted((json.loads(l) for f in tmp_path.glob('trace-*.jsonl') for l in f.open()),
                  key=lambda r: r['mono_ns'])


def test_prompt_parts_and_update_lookups(tmp_path):
    env = dict(os.environ, ASP_OUT=str(tmp_path), PYTHONPATH=SRC, ASP_SESSION_ID='s1')
    env.pop('ASP_ADAPTER_SOCKET', None)
    subprocess.run([sys.executable, '-c', SCRIPT], check=True, env=env, cwd=tmp_path)
    ev = _events(tmp_path)
    acc = [e for e in ev if e['kind'] == 'state_access']
    der = [e for e in ev if e['kind'] == 'state_derive']

    # update lookup READ only inside _add_to_vector_store
    lookups = [e for e in acc if e['object'] == 'mem0.memory']
    assert len(lookups) == 1 and lookups[0]['purpose'] == 'update_lookup'

    # observations: created by the env server, linked to the session
    obs = {e['state_id'] for e in acc if e['object'] == 'env.observation' and e['access'] == 'CREATE'}
    assert len(obs) == 2
    for sid in obs:
        assert any(d['state_id'] == sid and d['relation'] == 'EXTRACTED_FROM'
                   and d['sources'] == ['webshop:session:7'] for d in der)

    # memory context is the memory block only
    ctx = [e for e in acc if e['object'] == 'runner.memory_context']
    assert ctx and ctx[0]['size']['bytes'] < 70

    # prompts: system message is a prompt message created once; the second prompt contains
    # system msg, memory block, both observations and the earlier reply; no other leftovers
    pm = [e for e in acc if e['object'] == 'runner.prompt_message']
    assert len(pm) == 1 and pm[0]['access'] == 'CREATE'
    prompts = [d for d in der if d['state_id'].startswith('runner:prompt:')]
    assert len(prompts) == 2
    kinds = {e['state_id']: e['object'] for e in acc}
    last = prompts[-1]['sources']
    assert sorted(kinds.get(s) for s in last) == sorted(
        ['runner.prompt_message', 'runner.memory_context', 'env.observation', 'env.observation',
         'runner.llm_completion'])

    # their texts reach the labeler's content file
    content = [json.loads(l) for f in tmp_path.glob('state_content-*.jsonl') for l in f.open()]
    objs = {r.get('object') for r in content}
    assert {'env.observation', 'runner.prompt_message'} <= objs


def test_labeler_keeps_first_submission():
    sys.path.insert(0, SRC)
    from agent_state_profiler.taxonomy.runtime_labeler import RuntimeLabeler
    c = RuntimeLabeler('http://127.0.0.1:1/v1', 'x', workers=0, snapshot='none')
    text = 'Step 1:\nUser Instruction: buy a blue shirt\nAgent Action: search[blue shirt]'
    from agent_state_profiler.taxonomy.segments import split
    for s in split('runner.memory_chunk', text):
        c.cache[s.seg_id] = ('Execution', False)
    c.submit('chunk:1', 'runner.memory_chunk', text)
    c.submit('chunk:1', 'memory.input_piece', text)          # same state, same text: skipped
    r = c.results()
    assert len(r) == 1 and r[0]['kind'] == 'runner.memory_chunk'
    assert c.st['resubmits_skipped'] == 1
    c.submit('chunk:1', 'runner.memory_chunk', text + '\nAgent Action: click[B0A]')   # new text: asked again
    assert 'chunk:1' in c.pending and c.st['resubmits_skipped'] == 1
