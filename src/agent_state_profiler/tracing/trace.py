"""Small append-only observer; events are observations, graph mapping is separate."""
import os, json, time, threading, itertools, functools, inspect, contextvars
from pathlib import Path
from agent_state_profiler.paths import out_dir
from agent_state_profiler.monitor import progress
OUT=out_dir()
SESSION=os.environ.get('ASP_SESSION_ID','session')
_counter=itertools.count(1)
_lock=threading.Lock()
# Innermost traced action of the current thread/task. A ContextVar (not threading.local)
# so it follows a request into Starlette's thread pool and asyncio tasks.
_action=contextvars.ContextVar('asp_action',default=None)
# Action of another process that this one is serving (from the X-ASP-Action header).
_remote=contextvars.ContextVar('asp_remote_action',default=None)
HEADER='X-ASP-Action'

def safe(value):
    if value is None or isinstance(value,(str,int,float,bool)):return value
    if isinstance(value,dict):return {str(k):safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [safe(v) for v in value]
    if hasattr(value,'model_dump'):return safe(value.model_dump())
    return repr(value)

# writes slower than this (trace events, log records) are recorded as *_write_slow events
SLOW_WRITE_NS=int(float(os.environ.get('ASP_SLOW_WRITE_MS','50'))*1e6)

def _watch_log_writes():
    """Log records go to files the job redirects (memory-server.log, runner.log): a record whose
    write blocks for SLOW_WRITE_NS or more becomes a log_write_slow event with its duration."""
    import logging
    old=logging.StreamHandler.emit
    if getattr(old,'_asp',False):return
    @functools.wraps(old)
    def emit(self,rec):
        t0=time.monotonic_ns()
        try:return old(self,rec)
        finally:
            dt=time.monotonic_ns()-t0
            if dt>=SLOW_WRITE_NS:
                try:event('log_write_slow',start_mono_ns=t0,duration_ns=dt,logger=rec.name,
                          stream=getattr(getattr(self,'stream',None),'name',None))
                except Exception:pass
    emit._asp=True
    logging.StreamHandler.emit=emit

# One logical LLM call made of several requests (llm_options.ThinkBudget: thinking capped, then
# a continuation): {'id', 'part', ...}. The observer records it on each request's action_start
# and state_access merges the parts into one prompt / completion state.
LOGICAL_CALL=contextvars.ContextVar('asp_logical_call',default=None)

from agent_state_profiler.tracing import action_counters as _ac

_listeners=[]
def add_listener(fn):
    """fn(record) is called for every event, after it is written (adapter/live.py)."""
    _listeners.append(fn)

def event(kind,**data):
    # time_ns: wall clock (cross-host). mono_ns: CLOCK_MONOTONIC, the clock nsys and the
    # resource sampler use; compare intervals and align with other sources on this one.
    record={'kind':kind,'time_ns':time.time_ns(),'mono_ns':time.monotonic_ns(),'pid':os.getpid(),'thread_id':threading.get_ident(),'session_id':SESSION,**safe(data)}
    line=json.dumps(record,ensure_ascii=False)+'\n'
    with _lock:
        t0=time.monotonic_ns()
        with (OUT/f'trace-{os.getpid()}.jsonl').open('a') as f:f.write(line)
        dt=time.monotonic_ns()-t0
        if dt>=SLOW_WRITE_NS:
            # the profiler's own write blocked this process (filesystem stall): record it
            with (OUT/f'trace-{os.getpid()}.jsonl').open('a') as f:
                f.write(json.dumps({'kind':'trace_write_slow','time_ns':time.time_ns(),'mono_ns':time.monotonic_ns(),'pid':os.getpid(),
                                    'thread_id':threading.get_ident(),'session_id':SESSION,'start_mono_ns':t0,'duration_ns':dt,
                                    'bytes':len(line),'path':str(OUT)})+'\n')
    progress.on_event(record)
    for fn in _listeners:
        try:fn(record)
        except Exception:pass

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

def shape(value):
    """Size-only summary for light observation (no content)."""
    if value is None or isinstance(value,(bool,int,float)):return value
    if isinstance(value,str) and len(value)<=80:return value     # names, ids, labels
    if isinstance(value,(str,bytes)):return {'type':type(value).__name__,'len':len(value)}
    if isinstance(value,(list,tuple,set,dict)):return {'type':type(value).__name__,'len':len(value)}
    return {'type':type(value).__name__}

def current_action():
    return _action.get()

def _is_stream(r):
    return hasattr(r,'__iter__') and hasattr(r,'__next__') and not isinstance(r,(dict,list,tuple,str,bytes))

class _StreamEnd:
    """Proxy for a streamed chat completion: collects the text and usage of the chunks and
    calls done(summary) once, when the stream is exhausted, closed or dropped. summary looks
    like a non-streamed completion (choices[0].message.content, usage).
    It also keeps when the text arrived (summary.timeline): points [ms since the stream
    started, answer chars so far, reasoning chars so far], one at most every
    ASP_STREAM_POINT_MS (50) ms plus the first and last chunk, so the time of any part of the
    output can be read off (analysis/trace_export.py)."""
    STEP_NS=int(float(os.environ.get('ASP_STREAM_POINT_MS','50'))*1e6)
    def __init__(self,stream,done):
        self._s,self._done,self._parts,self._usage,self._ended,self._finish=stream,done,[],None,False,None
        self._t0=time.monotonic_ns();self._nc=0;self._nr=0;self._pts=[];self._last=-1
    def _collect(self,c):
        try:
            got=False
            for ch in (getattr(c,'choices',None) or []):
                d=getattr(ch,'delta',None)
                t=getattr(d,'content',None)
                if t:self._parts.append(t);self._nc+=len(t);got=True
                r=getattr(d,'reasoning_content',None) or getattr(d,'reasoning',None)
                if isinstance(r,str) and r:self._nr+=len(r);got=True
                if getattr(ch,'finish_reason',None):self._finish=ch.finish_reason
            if got:
                now=time.monotonic_ns()-self._t0
                if not self._pts or now-self._last>=self.STEP_NS:
                    self._pts.append([round(now/1e6,1),self._nc,self._nr]);self._last=now
                else:self._tail=[round(now/1e6,1),self._nc,self._nr]
            if getattr(c,'usage',None) is not None:self._usage=c.usage
        except Exception:pass
    def _end(self):
        if self._ended:return
        self._ended=True
        tail=getattr(self,'_tail',None)
        if tail and (not self._pts or tail[0]>self._pts[-1][0]):self._pts.append(tail)
        from types import SimpleNamespace as NS
        try:self._done(NS(choices=[NS(message=NS(content=''.join(self._parts)),finish_reason=self._finish)],usage=self._usage,
                          timeline={'t0_mono_ns':self._t0,'points':self._pts}))
        except Exception:pass
    def __iter__(self):return self
    def __next__(self):
        try:c=next(self._s)
        except StopIteration:
            self._end();raise
        except BaseException:
            self._end();raise
        self._collect(c);return c
    def close(self):
        try:
            if hasattr(self._s,'close'):self._s.close()
        finally:self._end()
    def __enter__(self):return self
    def __exit__(self,*exc):self.close();return False
    def __del__(self):
        try:self._end()
        except Exception:pass
    def __getattr__(self,k):return getattr(self._s,k)

def observe(cls,name,label=None,include_self=False,around=None,light=False):
    """Wrap cls.name so each call emits action_start/action_end.
    around(self,args,kwargs) -> finish(result) -> dict: extra fields for action_end.
    light=True records only the shape of args/result (for large library objects)."""
    old=getattr(cls,name)
    if getattr(old,'_asp_observed',False):return
    @functools.wraps(old)
    def wrapped(self,*args,**kwargs):
        aid=f'A{os.getpid()}_{next(_counter)}'
        context=episode_locals(inspect.currentframe().f_back)
        parent=_action.get()
        link={} if parent else {'remote_parent_action_id':_remote.get()}
        rec_args,rec_kwargs=([shape(a) for a in args],{k:shape(v) for k,v in kwargs.items()}) if light else (args,kwargs)
        lc=LOGICAL_CALL.get()
        if lc:link=dict(link,logical_call={'id':lc['id'],'part':lc['part']})
        event('action_start',action_id=aid,parent_action_id=parent,operation=label or f'{cls.__name__}.{name}',args=rec_args,kwargs=rec_kwargs,context=context,external_before=upstream_sessions(self,args) if include_self else [],**link)
        token=_action.set(aid)
        finish=None
        if around:
            try:finish=around(self,args,kwargs)
            except Exception:finish=None
        snap=_ac.begin()     # this thread's counters (action_counters.py), around the call only
        try:
            result=old(self,*args,**kwargs)
            if kwargs.get('stream') and _is_stream(result):
                # streaming call (e.g. vendored Mem0 / Letta): the call itself returns at once;
                # end the action when the caller has consumed or closed the stream
                def done(summary):
                    extra=_ac.end(snap)     # thread_moved when consumed on another thread
                    if finish:
                        try:extra.update(finish(summary))
                        except Exception as e:extra['around_error']=repr(e)
                    event('action_end',action_id=aid,result={'stream':True,'content':summary.choices[0].message.content,
                          'usage':(summary.usage.model_dump() if hasattr(summary.usage,'model_dump') else safe(summary.usage))},context={},
                          stream_timeline=getattr(summary,'timeline',None),**extra)
                return _StreamEnd(result,done)
            extra=_ac.end(snap)
            if finish:
                try:extra.update(finish(result))
                except Exception as e:extra['around_error']=repr(e)
            if isinstance(result,dict) and isinstance(result.get('observation'),dict):
                extra['observation_python_id']=id(result['observation'])
            if include_self:
                extra['external_after']=upstream_sessions(self,args,result)
                extra['retained_owner_python_id']=id(self)
                extra['retained']={k:{'python_id':id(getattr(self,k)),'value':safe(getattr(self,k))} for k in ['completed_steps','purchased_asins','purchased_prices','current_total_expense','agent_outputs'] if hasattr(self,k)}
            event('action_end',action_id=aid,result=shape(result) if light else result,context=episode_locals(inspect.currentframe().f_back),**extra)
            return result
        except BaseException as e:
            event('action_error',action_id=aid,error=type(e).__name__+': '+str(e),**_ac.end(snap));raise
        finally:
            _action.reset(token)
    wrapped._asp_observed=True
    setattr(cls,name,wrapped)

# ------------------------------------------------------------ cross-process links
def install_http_propagation():
    """Send the current action id with every `requests` call (MemoryArena's memory and
    environment clients), so the server's actions can name their caller."""
    import requests
    old=requests.Session.request
    if getattr(old,'_asp',False):return
    @functools.wraps(old)
    def request(self,method,url,*args,**kwargs):
        aid=_action.get()
        if aid:
            headers=dict(kwargs.get('headers') or {})
            headers.setdefault(HEADER,aid)
            kwargs['headers']=headers
        return old(self,method,url,*args,**kwargs)
    request._asp=True
    requests.Session.request=request

class RemoteActionMiddleware:
    """ASGI middleware: X-ASP-Action -> remote parent of the request's root actions,
    plus one http_request span per request (server-side time incl. JSON (de)serialization)."""
    def __init__(self,app):self.app=app
    async def __call__(self,scope,receive,send):
        if scope.get('type')!='http':return await self.app(scope,receive,send)
        remote=next((v.decode() for k,v in scope.get('headers',[]) if k.decode().lower()==HEADER.lower()),None)
        token=_remote.set(remote)
        sizes={'request_bytes':0,'response_bytes':0,'status':None}
        async def recv():
            m=await receive()
            if m.get('type')=='http.request':sizes['request_bytes']+=len(m.get('body',b''))
            return m
        async def snd(m):
            if m.get('type')=='http.response.start':sizes['status']=m.get('status')
            elif m.get('type')=='http.response.body':sizes['response_bytes']+=len(m.get('body',b''))
            await send(m)
        t0=time.monotonic_ns()
        try:await self.app(scope,recv,snd)
        finally:
            event('http_request',path=scope.get('path'),method=scope.get('method'),remote_parent_action_id=remote,
                  start_mono_ns=t0,duration_ns=time.monotonic_ns()-t0,**sizes)
            _remote.reset(token)

# ---------------------------------------------------------------- LLM server side
# Prometheus series whose change over one call is that call's server-side breakdown
# (exact when it is the only request in flight; in_flight_at_start says whether it was).
_VLLM_DELTA=['vllm:request_queue_time_seconds_sum','vllm:request_prefill_time_seconds_sum',
    'vllm:request_decode_time_seconds_sum','vllm:request_inference_time_seconds_sum',
    'vllm:time_to_first_token_seconds_sum','vllm:e2e_request_latency_seconds_sum',
    'vllm:request_success_total','vllm:prompt_tokens_total','vllm:generation_tokens_total',
    'vllm:prefix_cache_hits_total','vllm:prefix_cache_queries_total','vllm:num_preemptions_total',
    'vllm:prompt_tokens_cached_total','vllm:prompt_tokens_recomputed_total']

def _scrape(url):
    import urllib.request
    vals={}
    with urllib.request.urlopen(url,timeout=2) as r:
        for line in r.read().decode().splitlines():
            if line.startswith('#') or ' ' not in line:continue
            name,val=line.rsplit(' ',1)
            base=name.split('{',1)[0]
            try:vals[base]=vals.get(base,0.0)+float(val)
            except ValueError:pass
    return vals

def _vllm_around(self,args,kwargs):
    base=str(getattr(getattr(self,'_client',None),'base_url','') or '')
    if os.environ.get('ASP_LLM_METRICS','1')=='0' or not base.startswith(('http://127.0.0.1','http://localhost')):return None
    url=base.rstrip('/').removesuffix('/v1')+'/metrics'
    try:before=_scrape(url)
    except Exception:return None
    def finish(result):
        after=_scrape(url)
        d={k.removeprefix('vllm:'):round(after.get(k,0)-before.get(k,0),6) for k in _VLLM_DELTA if k in after}
        return {'vllm':{**d,'in_flight_at_start':before.get('vllm:num_requests_running',0)+before.get('vllm:num_requests_waiting',0),
                        'kv_cache_usage_perc':after.get('vllm:kv_cache_usage_perc')}}
    return finish

def _chain(*arounds):
    arounds=[a for a in arounds if a]
    def around(self,args,kwargs):
        fs=[]
        for a in arounds:
            try:f=a(self,args,kwargs)
            except Exception:f=None
            if f:fs.append(f)
        if not fs:return None
        def finish(result):
            out={}
            for f in fs:
                try:out.update(f(result) or {})
                except Exception as e:out.setdefault('around_errors',[]).append(repr(e))
            return out
        return finish
    return around

def install_llm_observer(around=None):
    """around: extra hook for this process's LLM calls (runners pass state_access.around_runner_llm)."""
    from openai.resources.chat.completions import Completions
    install_http_propagation()
    observe(Completions,'create','LLM.chat.completions.create',around=_chain(_vllm_around,around))

try:_watch_log_writes()
except Exception:pass

# Real-time adapter (adapter/live.py): forward this process's events when the daemon runs.
if os.environ.get('ASP_ADAPTER_SOCKET'):
    try:
        from agent_state_profiler.adapter import live as _adapter_live
        _adapter_live.install()
    except Exception as _e:
        print(f'[asp] adapter forwarding disabled: {_e!r}')
