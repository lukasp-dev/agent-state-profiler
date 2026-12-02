"""Environment state hooks (state_access, shopping): WebShop session / catalog and the env
server's task state are recorded, reach the adapter as external states, and a purchase links
the task state to the session it was read from."""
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

class Lite:                      # same methods as launch_lite.WebshopEnvServerLite
    def __init__(self):
        self.env = {}
    def create(self):
        self.env[7] = NS(browser=NS(page_source='<html>home</html>'), server=NS(all_products=[1, 2, 3]))
        return 7
    def reset(self, env_idx, session_id):
        self.env[env_idx].browser.page_source = '<html>task</html>'
    def step(self, env_idx, action):
        self.env[env_idx].browser.page_source = '<html>' + action + '</html>'
        return ('obs', 0, False, None)
    def close(self, env_idx):
        return self.env.pop(env_idx, None) is not None

class Plus:                      # the WebshopPlusEnvClient fields the hooks read
    env_id = 7
    def reset(self, idx):
        self.purchased_asins, self.round_count = [], 0
    def step(self, action):
        self.round_count += 1
        if action.startswith('click[buy'):
            self.purchased_asins.append('B0TEST')

for m, a in (('create', st.around_webshop_create), ('reset', st.around_webshop_reset),
             ('step', st.around_webshop_step), ('close', st.around_webshop_close)):
    observe(Lite, m, 'webshop.runtime.' + m, include_self=True, around=a)
observe(Plus, 'reset', 'webshop.reset', include_self=True, around=st.around_env_reset)
observe(Plus, 'step', 'webshop.step', include_self=True, around=st.around_env_step)

lite, plus = Lite(), Plus()
lite.create(); plus.reset(0); lite.reset(7, 0)
for act in ('search[blue t-shirt]', 'click[B0TEST]', 'click[buy now]'):
    plus.step(act); lite.step(7, act)
lite.close(7)
'''


def test_env_state_reaches_adapter_as_external(tmp_path):
    env = dict(os.environ, ASP_OUT=str(tmp_path), PYTHONPATH=SRC, ASP_SESSION_ID='s1')
    env.pop('ASP_ADAPTER_SOCKET', None)
    subprocess.run([sys.executable, '-c', SCRIPT], check=True, env=env, cwd=tmp_path)

    from agent_state_profiler.adapter import Adapter
    from agent_state_profiler.adapter.daemon import fixed_taxonomy_states
    from agent_state_profiler.adapter.live import FORWARD, apply, slim
    events = sorted((json.loads(l) for f in tmp_path.glob('trace-*.jsonl') for l in f.open()),
                    key=lambda r: r['mono_ns'])
    fixed, external = fixed_taxonomy_states()
    a = Adapter(taxonomy_at_creation=lambda h, k: (fixed[k], False) if k in fixed else None)
    for r in events:
        if r['kind'] in FORWARD:
            apply(a, slim(r), external)

    s = a.states
    assert set(s) == {'webshop:session:7', 'webshop:catalog', 'env:task_state:7'}
    assert all(o.hints.location == 'external' for o in s.values())
    assert s['webshop:session:7'].released_ns is not None          # closed
    assert s['webshop:catalog'].reads == 2                           # one search, one product click
    pats = {e.access_pattern for e in a.edges if e.state_handle == 'webshop:catalog' and e.access == 'READ'}
    assert pats == {'non-sequential'}
    assert a.sources['env:task_state:7'] == {'webshop:session:7': 'EXTRACTED_FROM'}
    assert s['env:task_state:7'].hints.taxonomy_state == 'Execution' and s['webshop:catalog'].hints.taxonomy_state == 'Semantic'
