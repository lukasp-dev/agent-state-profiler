"""Run the existing shopping runner with method/retained-state observation only."""
import sys,functools,os
from pathlib import Path
from agent_state_profiler.paths import arena, REPO_ROOT
from agent_state_profiler.tracing.trace import event,observe,install_llm_observer,episode_locals
ARENA=arena()
os.environ.setdefault('ASP_PROC','runner')
sys.path.insert(0,str(ARENA))
# Child processes (the WebShop launcher) must import this package too.
os.environ['PYTHONPATH']=str(REPO_ROOT/'src')+os.pathsep+os.environ.get('PYTHONPATH','')
import run_shopping as runner
from agent.webshop import WebShopAgent
from env.env_client import EnvironmentClient
from memory.client import MemoryClient
from agent_state_profiler.tracing import state_access as st
install_llm_observer(around=st.around_runner_llm)
from agent_state_profiler.workloads.llm_options import install_agent_options
install_agent_options()   # the runner's only LLM calls are the agent's
observe(WebShopAgent,'act_with_messages','agent.generate_action')
observe(WebShopAgent,'record_turn','agent.retain_turn')
observe(EnvironmentClient,'_post','environment.http',around=st.around_runner_env_post)
observe(MemoryClient,'_post','memory.http',around=st.around_runner_memory_post)
old_episode=runner.run_episode
@functools.wraps(old_episode)
def episode(*args,**kwargs):
    event('episode_start',step=kwargs.get('step_num'))
    try:
        result=old_episode(*args,**kwargs)
        event('episode_end',step=kwargs.get('step_num'),artifact=result)
        return result
    except BaseException as e:
        event('episode_error',error=str(e));raise
runner.run_episode=episode
# Observe only the shopping frame, after assignments of retained state.
source=ARENA/'run_shopping.py'
lines=source.read_text().splitlines()
checkpoints={i+2 for i,s in enumerate(lines) if s.strip() in ['conversation = input_messages + [output_message, observation_message]','turns.append(turn_record)']}
init_lines={i+1 for i,s in enumerate(lines) if s.strip()=='memory_injected = False'}
prompt_lines={i+1 for i,s in enumerate(lines) if s.strip()=='action = agent.act_with_messages(input_messages)'}
def trace(frame,kind,arg):
    if frame.f_code is old_episode.__code__:
        if kind=='line' and frame.f_lineno in init_lines:
            event('episode_initialized',context=episode_locals(frame))
        if kind=='line' and frame.f_lineno in prompt_lines:
            event('prompt_assembled',line=frame.f_lineno,context=episode_locals(frame))
        if kind=='line' and frame.f_lineno in checkpoints:
            event('retained_state_checkpoint',line=frame.f_lineno,context=episode_locals(frame))
        return trace
    return None
sys.settrace(trace)
event('session_start',definition='one original bundled shopping task, including all product episodes',command=sys.argv)
try:runner.main()
except BaseException as e:
    event('session_end',status='error',error=type(e).__name__+': '+str(e));raise
else:event('session_end',status='runner_returned')
finally:
    sys.settrace(None)
    import subprocess
    for module in ['agent_state_profiler.workloads.shopping.export_graph','agent_state_profiler.workloads.shopping.report']:
        subprocess.run([sys.executable,'-m',module],check=True)
