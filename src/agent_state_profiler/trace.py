"""Small append-only observer; events are observations, graph mapping is separate."""
import os, json, time, threading, itertools, functools, inspect
from pathlib import Path
from agent_state_profiler.paths import out_dir
OUT=out_dir()
SESSION=os.environ.get('ASP_SESSION_ID','session')
_counter=itertools.count(1)
_lock=threading.Lock()
_local=threading.local()

def safe(value):
    if value is None or isinstance(value,(str,int,float,bool)):return value
    if isinstance(value,dict):return {str(k):safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [safe(v) for v in value]
    if hasattr(value,'model_dump'):return safe(value.model_dump())
    return repr(value)

def event(kind,**data):
    record={'kind':kind,'time_ns':time.time_ns(),'pid':os.getpid(),'thread_id':threading.get_ident(),'session_id':SESSION,**safe(data)}
    with _lock:
        with (OUT/f'trace-{os.getpid()}.jsonl').open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')

def episode_locals(frame):
    while frame:
        if frame.f_code.co_name=='run_episode':
            d=frame.f_locals
            return {'episode_step':d.get('step_num'),'turn_idx':d.get('turn_idx'),
                'objects':{k:{'python_id':id(d[k]),'value':safe(d[k])} for k in ['conversation','turns','observation','input_messages'] if k in d},
                'observation_aliases': {k:[id(t['observation']) for t in seq if isinstance(t,dict) and isinstance(t.get('observation'),dict)] for k,seq in [('runner_turns',d.get('turns',[])),('agent_turns',d['agent'].turns if 'agent' in d else [])]},
                'agent_turns':{'python_id':id(d['agent'].turns),'value':safe(d['agent'].turns)} if 'agent' in d else None}
        frame=frame.f_back
    return {}

def upstream_sessions(obj, args, result=None):
    envs=getattr(obj,'env',None)
    if not isinstance(envs,dict):return []
    idx=args[0] if args else result
    env=envs.get(idx)
    if env is None:return []
    sessions=getattr(getattr(env,'server',None),'user_sessions',{})
    return [{'env_idx':idx,'upstream_session':str(key),'python_id':id(value),'value':safe(value)} for key,value in sessions.items()]

def observe(cls,name,label=None,include_self=False):
    old=getattr(cls,name)
    @functools.wraps(old)
    def wrapped(self,*args,**kwargs):
        aid=f'A{os.getpid()}_{next(_counter)}'
        context=episode_locals(inspect.currentframe().f_back)
        parent=getattr(_local, 'action', None)
        event('action_start',action_id=aid,parent_action_id=parent,operation=label or f'{cls.__name__}.{name}',args=args,kwargs=kwargs,context=context,external_before=upstream_sessions(self,args) if include_self else [])
        _local.action=aid
        try:
            result=old(self,*args,**kwargs)
            extra={}
            if isinstance(result,dict) and isinstance(result.get('observation'),dict):
                extra['observation_python_id']=id(result['observation'])
            if include_self:
                extra['external_after']=upstream_sessions(self,args,result)
                extra['retained_owner_python_id']=id(self)
                extra['retained']={k:{'python_id':id(getattr(self,k)),'value':safe(getattr(self,k))} for k in ['completed_steps','purchased_asins','purchased_prices','current_total_expense','agent_outputs'] if hasattr(self,k)}
            event('action_end',action_id=aid,result=result,context=episode_locals(inspect.currentframe().f_back),**extra)
            return result
        except BaseException as e:
            event('action_error',action_id=aid,error=type(e).__name__+': '+str(e));raise
        finally:
            _local.action=parent
    setattr(cls,name,wrapped)

def install_llm_observer():
    from openai.resources.chat.completions import Completions
    observe(Completions,'create','LLM.chat.completions.create')
