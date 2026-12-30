"""analysis/llm_calls.py: full prompts, their overlap with the previous call, one-line summaries."""
from agent_state_profiler.analysis.llm_calls import Calls, answer, messages, overlap

SYS = 'You are a WebShop shopping agent. Reply with one action.'


def _resp(text, why=None):
    return {'choices': [{'message': {'content': text, 'reasoning': why}}]}


def test_growing_conversation_is_shared_except_the_new_turn():
    a = [('system', SYS), ('user', 'page 1')]
    b = a + [('assistant', 'search[tv]'), ('user', 'page 2')]
    assert overlap(a, b) == (len(SYS) + 6, 0)
    assert overlap(b, b) == (sum(len(t) for _, t in b), 0)


def test_fixed_head_and_tail_of_one_message():
    assert overlap([('user', 'RULES aaa END')], [('user', 'RULES bbbb END')]) == (6, 4)
    # head and tail never count the same characters twice
    h, z = overlap([('user', 'aa')], [('user', 'aaa')])
    assert h + z <= 3


def test_calls_dedupe_texts_and_name_the_stored_turn():
    c = Calls()
    m1 = [dict(role='system', content=SYS), dict(role='user', content='page 1')]
    m2 = m1 + [dict(role='assistant', content='search[tv]'), dict(role='user', content='page 2')]
    c.add('a2', 1, 2.0, dict(messages=m2), _resp('\n\nclick[B01]', 'because'))
    c.add('a1', 1, 1.0, dict(messages=m1), _resp('search[tv]'))
    ext = 'You extract salient, self-contained facts from content'
    c.add('x', 2, 3.0, dict(messages=[dict(role='system', content=ext),
          dict(role='user', content='Input:\nuser: Step 2:\nfoo\nAgent Action: click[B01]')]),
          dict(stream=True, content='{"facts": ["a", "b"]}'))
    c.add('u', 2, 4.0, dict(messages=[dict(role='user', content='You are a smart memory manager which')]),
          dict(content='{"memory":[{"event": "ADD"},{"event" : "NONE"},{"event":"ADD"}]}'))
    r = c.result()
    assert len(r['texts']) == len(set(r['texts'])) == 7
    assert 'prev' not in r['calls']['a1'] and r['calls']['a2']['prev'] == 'a1'
    assert r['calls']['a2']['h'] == len(SYS) + 6 and r['calls']['a2']['r'] == 'because'
    assert r['calls']['a2']['a'] == 'click[B01]'
    assert (r['calls']['x']['rec'], r['calls']['x']['a']) == (2, '2 facts')
    assert (r['calls']['u']['rec'], r['calls']['u']['a']) == (2, '2 add, 1 unchanged')


def test_other_shapes():
    assert answer('plain text') == ('plain text', '') and answer(None) == ('', '')
    assert messages(dict(prompt='x')) == []
    got = messages(dict(messages=[dict(role='assistant', content=None, tool_calls=[dict(id=1)])]))
    assert got == [('assistant', 'tool_calls: [{"id": 1}]')]
