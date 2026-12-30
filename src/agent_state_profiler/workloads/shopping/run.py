"""MemoryArena's shopping runner (run_shopping.py), unchanged, with its methods and retained
state observed.

Started by scripts/run/shopping.sh once the memory and env servers are up:

    python -m agent_state_profiler.workloads.shopping.run --config <run dir>/config.json

The arguments go to run_shopping.main as they are. On top of the agent's LLM calls and the
memory / env HTTP calls, the runner's own frame is followed line by line (sys.settrace on
run_episode only) to record when it builds a prompt and when it keeps state:

  episode_initialized        after `memory_injected = False` (start of an episode)
  prompt_assembled           at `action = agent.act_with_messages(input_messages)`
  retained_state_checkpoint  right after `conversation = input_messages + [...]` and after
                             `turns.append(turn_record)`

When the runner returns, export_graph.py and report.py write the graph and report.md.
"""
import functools
import os
import subprocess
import sys

from agent_state_profiler.paths import REPO_ROOT, arena
from agent_state_profiler.tracing.trace import episode_locals, event, install_llm_observer, observe

ARENA = arena()
CHECKPOINT_STATEMENTS = ['conversation = input_messages + [output_message, observation_message]',
                         'turns.append(turn_record)']
EPISODE_START_STATEMENT = 'memory_injected = False'
PROMPT_STATEMENT = 'action = agent.act_with_messages(input_messages)'
SESSION_DEFINITION = 'one original bundled shopping task, including all product episodes'
AFTER_RUN_MODULES = ['agent_state_profiler.workloads.shopping.export_graph',
                     'agent_state_profiler.workloads.shopping.report']


def import_runner():
    """Import MemoryArena's run_shopping (from the patched MemoryArena checkout)."""
    os.environ.setdefault('ASP_PROC', 'runner')
    sys.path.insert(0, str(ARENA))
    # Child processes (the WebShop launcher) must import this package too.
    os.environ['PYTHONPATH'] = str(REPO_ROOT / 'src') + os.pathsep + os.environ.get('PYTHONPATH', '')
    import run_shopping
    return run_shopping


def install_hooks(runner):
    from agent.webshop import WebShopAgent
    from env.env_client import EnvironmentClient
    from memory.client import MemoryClient

    from agent_state_profiler.tracing import state_access as st
    from agent_state_profiler.workloads.llm_options import install_agent_options
    from agent_state_profiler.workloads.shopping import repeated_observation

    install_llm_observer(around=st.around_runner_llm)
    install_agent_options()   # the runner's only LLM calls are the agent's
    observe(WebShopAgent, 'act_with_messages', 'agent.generate_action')
    repeated_observation.install(WebShopAgent)   # each observation once in the prompt
    observe(WebShopAgent, 'record_turn', 'agent.retain_turn')
    observe(EnvironmentClient, '_post', 'environment.http', around=st.around_runner_env_post)
    observe(MemoryClient, '_post', 'memory.http', around=st.around_runner_memory_post)
    original_episode = runner.run_episode
    runner.run_episode = _with_episode_events(original_episode)
    return original_episode


def _with_episode_events(run_episode):
    @functools.wraps(run_episode)
    def episode(*args, **kwargs):
        event('episode_start', step=kwargs.get('step_num'))
        try:
            result = run_episode(*args, **kwargs)
            event('episode_end', step=kwargs.get('step_num'), artifact=result)
            return result
        except BaseException as e:
            event('episode_error', error=str(e))
            raise
    return episode


def _line_numbers(lines, statements, offset):
    """1-based line numbers (+ offset - 1) of the lines whose stripped text is a statement."""
    return {index + offset for index, line in enumerate(lines) if line.strip() in statements}


def line_tracer(run_episode):
    """A sys.settrace function that emits the checkpoint events from run_episode's frame."""
    lines = (ARENA / 'run_shopping.py').read_text().splitlines()
    # a line event fires before its line runs: +2 is the line after the statement
    checkpoints = _line_numbers(lines, CHECKPOINT_STATEMENTS, 2)
    episode_starts = _line_numbers(lines, [EPISODE_START_STATEMENT], 1)
    prompt_lines = _line_numbers(lines, [PROMPT_STATEMENT], 1)
    from agent_state_profiler.workloads.shopping import repeated_observation

    def trace(frame, kind, arg):
        if frame.f_code is not run_episode.__code__:
            return None
        if kind == 'line' and frame.f_lineno in episode_starts:
            event('episode_initialized', context=episode_locals(frame))
        if kind == 'line' and frame.f_lineno in prompt_lines:
            if repeated_observation.enabled():   # record the prompt as sent
                repeated_observation.drop(frame.f_locals['input_messages'])
            event('prompt_assembled', line=frame.f_lineno, context=episode_locals(frame))
        if kind == 'line' and frame.f_lineno in checkpoints:
            event('retained_state_checkpoint', line=frame.f_lineno, context=episode_locals(frame))
        return trace
    return trace


def main():
    runner = import_runner()
    original_episode = install_hooks(runner)
    sys.settrace(line_tracer(original_episode))
    event('session_start', definition=SESSION_DEFINITION, command=sys.argv)
    try:
        runner.main()
    except BaseException as e:
        event('session_end', status='error', error=type(e).__name__ + ': ' + str(e))
        raise
    else:
        event('session_end', status='runner_returned')
    finally:
        sys.settrace(None)
        for module in AFTER_RUN_MODULES:
            subprocess.run([sys.executable, '-m', module], check=True)


if __name__ == '__main__':
    main()
