"""Offline tests for llm_options.ThinkBudget (no server): a fake chat-completions call that
behaves like vLLM's qwen3 reasoning parser.

    PYTHONPATH=src python -m pytest -q tests/test_think_budget.py     (or python tests/test_think_budget.py)
"""
import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from agent_state_profiler.workloads.llm_options import FORCE_TEXT, ThinkBudget  # noqa: E402

THINK = {'extra_body': {'chat_template_kwargs': {'enable_thinking': True}}}


class FakeLLM:
    """think_len reasoning tokens, then answer_len answer tokens (one word = one token).
    A continued request (continue_final_message) generates the answer only; streamed it is
    content, non-streamed it is reasoning (vLLM's parser sees no </think> in the output)."""

    def __init__(self, think_len, answer_len):
        self.think_len, self.answer_len, self.calls = think_len, answer_len, []

    def __call__(self, **kw):
        self.calls.append(kw)
        cap = kw.get('max_tokens') or 10**9
        cont = (kw.get('extra_body') or {}).get('continue_final_message')
        if cont:
            last = kw['messages'][-1]
            done = 0 if last['content'] == FORCE_TEXT else len(last['content'].split())
            toks = [('answer' if not kw.get('stream') else 'content', f'a{i}') for i in range(done, self.answer_len)]
        else:
            toks = [('reasoning', f'r{i}') for i in range(self.think_len)] + \
                   [('content', f'a{i}') for i in range(self.answer_len)]
        out, finish = toks[:cap], ('length' if len(toks) > cap else 'stop')
        usage = NS(prompt_tokens=10, completion_tokens=len(out), total_tokens=10 + len(out))
        if not kw.get('stream'):
            r = ' '.join(t for k, t in out if k in ('reasoning', 'answer')) or None
            c = ' '.join(t for k, t in out if k == 'content') or None
            return NS(choices=[NS(finish_reason=finish, message=NS(content=c, reasoning=r))], usage=usage)

        def gen():
            for i, (k, t) in enumerate(out):
                d = NS(content=t + ' ' if k == 'content' else None, reasoning=t + ' ' if k == 'reasoning' else None)
                yield NS(choices=[NS(delta=d, finish_reason=finish if i == len(out) - 1 else None)], usage=None)
            yield NS(choices=[], usage=usage)
        return gen()


def consume(stream):
    content, reasoning, finishes, usage = [], [], [], None
    for c in stream:
        if c.usage is not None:
            usage = c.usage
        for ch in c.choices:
            if ch.delta.content:
                content.append(ch.delta.content)
            if getattr(ch.delta, 'reasoning', None):
                reasoning.append(ch.delta.reasoning)
            if ch.finish_reason:
                finishes.append(ch.finish_reason)
    return ''.join(content).split(), ''.join(reasoning).split(), finishes, usage


def kw(stream, cap=16384):
    return dict(model='m', messages=[{'role': 'user', 'content': 'q'}], max_tokens=cap, stream=stream, **THINK)


def test_stream_no_truncation():
    llm = FakeLLM(100, 5)
    content, reasoning, fin, usage = consume(ThinkBudget(llm, 1000).create(kw(True)))
    assert len(llm.calls) == 1 and llm.calls[0]['max_tokens'] == 1000
    assert content == [f'a{i}' for i in range(5)] and len(reasoning) == 100 and fin == ['stop']
    assert usage.completion_tokens == 105


def test_stream_forced_close():
    llm = FakeLLM(3000, 7)
    content, reasoning, fin, usage = consume(ThinkBudget(llm, 1000).create(kw(True, cap=4000)))
    assert len(llm.calls) == 2
    c2 = llm.calls[1]
    assert c2['max_tokens'] == 3000 and c2['extra_body']['continue_final_message'] is True
    assert c2['extra_body']['add_generation_prompt'] is False
    assert c2['extra_body']['chat_template_kwargs'] == {'enable_thinking': True}
    last = c2['messages'][-1]
    assert last['role'] == 'assistant' and last['content'] == FORCE_TEXT and len(last['reasoning_content'].split()) == 1000
    assert len(llm.calls[0]['messages']) == 1          # caller's list not mutated
    assert content == [f'a{i}' for i in range(7)]       # FORCE_TEXT not returned
    assert fin == ['stop'] and usage.completion_tokens == 1007 and usage.prompt_tokens == 20


def test_stream_continue_answer():
    llm = FakeLLM(990, 50)                              # answer starts before the budget
    content, _, fin, usage = consume(ThinkBudget(llm, 1000).create(kw(True)))
    assert len(llm.calls) == 2 and llm.calls[1]['messages'][-1]['content'].split() == [f'a{i}' for i in range(10)]
    assert content == [f'a{i}' for i in range(50)] and fin == ['stop']


def test_cap_below_budget_passthrough():
    llm = FakeLLM(3000, 7)
    consume(ThinkBudget(llm, 8192).create(kw(True, cap=4096)))
    assert len(llm.calls) == 1 and llm.calls[0]['max_tokens'] == 4096


def test_nonstream_forced_close():
    llm = FakeLLM(3000, 7)
    r = ThinkBudget(llm, 1000).create(kw(False))
    assert len(llm.calls) == 2
    assert r.choices[0].message.content.split() == [f'a{i}' for i in range(7)]
    assert len(r.choices[0].message.reasoning.split()) == 1000
    assert r.choices[0].finish_reason == 'stop' and r.usage.completion_tokens == 1007


def test_nonstream_no_truncation():
    llm = FakeLLM(10, 3)
    r = ThinkBudget(llm, 1000).create(kw(False))
    assert len(llm.calls) == 1 and r.choices[0].message.content == 'a0 a1 a2'


def test_install_wrapper(monkeypatch=None):
    """install_agent_options: budget applies only to thinking agent calls; floor applied first."""
    from openai.resources.chat.completions import Completions
    import agent_state_profiler.workloads.llm_options as L
    llm = FakeLLM(3000, 4)
    saved = Completions.create
    try:
        Completions.create = lambda self, *a, **k: llm(**k)
        os.environ.update(THINKING='agent', ASP_AGENT_THINK_BUDGET='1000')
        L.install_agent_options(is_agent=lambda k: k['messages'][0]['content'] != 'judge', max_tokens_floor=16384)
        content, *_ = consume(Completions.create(None, model='m', messages=[{'role': 'user', 'content': 'q'}],
                                                 max_tokens=4096, stream=True))
        assert content == ['a0', 'a1', 'a2', 'a3'] and llm.calls[0]['max_tokens'] == 1000
        assert llm.calls[1]['max_tokens'] == 16384 - 1000
        llm.calls.clear()
        consume(Completions.create(None, model='m', messages=[{'role': 'user', 'content': 'judge'}],
                                   max_tokens=64, stream=True))
        assert len(llm.calls) == 1 and llm.calls[0]['max_tokens'] == 64
    finally:
        Completions.create = saved
        for k in ('THINKING', 'ASP_AGENT_THINK_BUDGET'):
            os.environ.pop(k, None)


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok', name)
