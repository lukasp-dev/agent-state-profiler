"""ThinkBudget's two requests are one agent call in the state graph: one prompt state, one
completion state (keyed by the logical call), both LLM spans tagged with logical_call.

    PYTHONPATH=src python -m pytest -q tests/test_think_budget_graph.py
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault('ASP_OUT', tempfile.mkdtemp(prefix='asp-tbg-'))

from agent_state_profiler.tracing import state_access, trace  # noqa: E402
from agent_state_profiler.workloads.llm_options import ThinkBudget  # noqa: E402
from test_think_budget import FakeLLM, consume, kw  # noqa: E402


class Client:
    def __init__(self, llm):
        self.llm = llm

    def create(self, **k):
        return self.llm(**k)


trace.observe(Client, 'create', 'LLM.chat.completions.create', around=state_access.around_runner_llm)


def events():
    out = []
    for f in os.listdir(os.environ['ASP_OUT']):
        if f.startswith('trace-'):
            out += [json.loads(l) for l in open(os.path.join(os.environ['ASP_OUT'], f))]
    return out


def run(stream, think, answer):
    for f in os.listdir(os.environ['ASP_OUT']):
        if f.endswith('.jsonl'):
            os.remove(os.path.join(os.environ['ASP_OUT'], f))
    c = Client(FakeLLM(think, answer))
    r = ThinkBudget(c.create, 1000).create(kw(stream, cap=4000))
    if stream:
        consume(r)
    ev = events()
    acc = [e for e in ev if e['kind'] == 'state_access']
    spans = [e for e in ev if e['kind'] == 'action_start' and e['operation'] == 'LLM.chat.completions.create']
    return acc, spans


def test_forced_is_one_call_streamed():
    acc, spans = run(True, 3000, 7)
    assert len(spans) == 2 and spans[0]['logical_call']['id'] == spans[1]['logical_call']['id']
    prompts = {e['state_id'] for e in acc if e['object'] == 'runner.llm_prompt'}
    comps = [e for e in acc if e['object'] == 'runner.llm_completion']
    assert len(prompts) == 1, prompts
    assert len(comps) == 1 and comps[0]['state_id'].startswith('runner:completion:L')


def test_forced_is_one_call_non_streamed():
    acc, spans = run(False, 3000, 7)
    assert len(spans) == 2
    assert len({e['state_id'] for e in acc if e['object'] == 'runner.llm_prompt'}) == 1
    assert len([e for e in acc if e['object'] == 'runner.llm_completion']) == 1


def test_no_truncation_unchanged():
    acc, spans = run(True, 100, 5)
    assert len(spans) == 1
    comps = [e for e in acc if e['object'] == 'runner.llm_completion']
    assert len(comps) == 1
