"""Live adapter: memory context CONTAINS what the memory server read; server actions without
their own session take the caller's (remote parent)."""
from agent_state_profiler.adapter import Adapter
from agent_state_profiler.adapter.live import apply


def ev(kind, **kw):
    """A slimmed trace event (live.slim's format); t defaults to 0."""
    return dict(kind=kind, t=kw.pop('t', 0), **kw)


def test_memory_context_contains_server_reads_and_session_inherited():
    a = Adapter()
    for m in [
        ev('action_start', a='R1', op='memory.http', session='s1', parent=None, task=1),
        # memory server process: no ASP_SESSION_ID -> trace's default 'session'
        ev('action_start', a='M1', op='mem0.search', session='session', parent='R1'),
        ev('state_access', a='M1', h='mem:1', acc='READ', obj='mem0.memory', size=10),
        ev('state_access', a='M1', h='mem:2', acc='READ', obj='mem0.memory', size=20),
        ev('state_access', a='M1', h='piece:1', acc='READ', obj='memory.input_piece', size=5),
        ev('action_end', a='M1'),
        ev('state_access', a='R1', h='ctx:1', acc='CREATE', obj='runner.memory_context', size=30),
        ev('action_end', a='R1'),
    ]:
        apply(a, m)
    assert a.actions['M1'].agent_id == 's1'
    assert a.sources['ctx:1'] == {'mem:1': 'CONTAINS', 'mem:2': 'CONTAINS'}
    assert 'included' in a.states['mem:1'].flags
    assert a.states['mem:1'].first_use_ns is not None


def test_label_timing_keeps_unlabeled_states_in_denominator():
    a = Adapter()
    for m in [
        ev('action_start', a='M1', op='mem0.search', session='s1', parent=None, task=1),
        ev('state_access', a='M1', h='mem:1', acc='CREATE', obj='mem0.memory', size=10, t=1),
        ev('state_access', a='M1', h='mem:2', acc='CREATE', obj='mem0.memory', size=10, t=1),
        ev('state_access', a='M1', h='mem:1', acc='READ', obj='mem0.memory', t=5),
        ev('state_access', a='M1', h='mem:2', acc='READ', obj='mem0.memory', t=5),
        ev('action_end', a='M1', t=6),
    ]:
        apply(a, m)
    a.set_taxonomy_state('mem:1', 'Semantic', t=3)          # before its first READ; mem:2 never labeled
    tot = a.label_timing({'mem0.memory'})['total']
    assert tot['before_first_use'] == 1 and tot['unlabeled_used'] == 1
    assert tot['frac_before_first_use'] == 0.5
    assert tot['frac_before_first_use_of_labeled'] == 1.0
