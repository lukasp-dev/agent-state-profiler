"""Map observed retained objects and persisted memory IDs; never fabricate steps."""
import os
from pathlib import Path
import json,hashlib,csv
from agent_state_profiler.paths import arena, out_dir
OUT=out_dir()
events=[]
for path in OUT.glob('trace-*.jsonl'):
    for line in path.read_text().splitlines():
        try:events.append(json.loads(line))
        except json.JSONDecodeError:pass
# Concurrent actions are ordered by start timestamp, not asserted causal order.
events.sort(key=lambda e:e['time_ns'])
(OUT/'trace.jsonl').write_text(''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in events))
actions={};states={};edges=[];relations=[];keys={};last_env={};last_chunk={};owner_generation={};chunks_by_digest={};last_retention={};history_lengths={};seen_checkpoints=set()
session=next((e['session_id'] for e in events),None)

def state(key,location,role,value,event,action=None,access='CREATE',python_id=None):
    if key not in keys:
        sid='S'+str(len(keys)+1);keys[key]=sid
        states[sid]={'state_id':sid,'storage':location,'role':role,'created_or_first_observed_ns':event['time_ns'],'creation':action or 'preexisting / first observed; creator not instrumented','python_id':python_id,'last_observed_ns':event['time_ns'],'retention':'last observation is a lower bound; no deletion inferred from action end','versions':[]}
    sid=keys[key];s=states[sid];s['last_observed_ns']=event['time_ns']
    encoded=json.dumps(value,sort_keys=True,ensure_ascii=False)
    digest=hashlib.sha256(encoded.encode()).hexdigest()
    if not s['versions'] or s['versions'][-1]['sha256']!=digest:
        snap=OUT/'state_snapshots'/f'{sid}-v{len(s["versions"])+1}.json';snap.parent.mkdir(exist_ok=True)
        snap.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
        s['versions'].append({'time_ns':event['time_ns'],'sha256':digest,'snapshot':str(snap.relative_to(OUT))})
    if action:edge(action,sid,access)
    return sid

def edge(a,s,mode):
    if mode=='CREATE' and s in states:
        states[s]['creation']=a
    if not any(x['action_id']==a and x['state_id']==s and x['access']==mode for x in edges):
        edges.append({'action_id':a,'state_id':s,'access':mode})

def relation(source,target,kind,evidence):
    if source!=target and not any(x['source']==source and x['target']==target and x['type']==kind for x in relations):
        relations.append({'source':source,'target':target,'type':kind,'evidence':evidence})

def context_states(e):
    ctx=e.get('context') or {};episode=ctx.get('episode_step');result={}
    for name,item in (ctx.get('objects') or {}).items():
        ident=item['python_id'];value=item['value']
        # conversation and prompt lists are replaced/copied, while turns is appended.
        key=(e['pid'],episode,name,ident,len(value) if name in {'conversation','input_messages'} else None)
        if name=='observation':key=(e['pid'],episode,'observation',ident)
        if value=={} and name=='observation':continue
        result[name]=state(key,f'run_episode(step={episode}).{name}; Python object {ident}',{'conversation':'retained conversation representation; each replacement list is distinct','input_messages':'cloned message dictionaries + current prompt; retained in turn_record.input_messages','observation':'agent-side JSON-decoded observation; distinct from environment authority','turns':'append-only runner turn records, including observation and input_messages'}[name],value,e,python_id=ident)
    if 'turns' in result:
        identity=(e['pid'],episode)
        size=len(ctx['objects']['turns']['value'])
        if size>history_lengths.get(identity,0) and identity in last_retention:
            retain=last_retention[identity]
            edge(retain,result['turns'],'UPDATE')
            actions[retain]['end_observed_bound_ns']=e['time_ns']
            actions[retain]['note']='conversation replacement + subsequent turns.append; history delta confirmed at next context snapshot, exact append timestamp not captured'
        history_lengths[identity]=size
    item=ctx.get('agent_turns')
    if item:
        result['agent_turns']=state((e['pid'],episode,'agent_turns',item['python_id']),f'WebShopAgent.turns(step={episode}); Python object {item["python_id"]}','separate outer turn list from run_episode.turns; nested observations can be shared',item['value'],e,python_id=item['python_id'])
    return result

def action(e,aid,operation):
    actions[aid]={'action_id':aid,'session_id':session,'operation':operation,'start_ns':e['time_ns'],'pid':e['pid'],'thread_id':e.get('thread_id'),'episode_step':(e.get('context') or {}).get('episode_step'),'turn_idx':(e.get('context') or {}).get('turn_idx'),'parent_action_id':e.get('parent_action_id'),'status':'started'}
    return actions[aid]

source=OUT/'task.json'
if source.exists() and events:
    task_sid=state(('task',),str(source),'official reconstructed task specification; preexisting before session',json.loads(source.read_text()),events[0])
else:task_sid=None
starts={}
for i,e in enumerate(events):
    kind=e['kind'];aid=e.get('action_id')
    if kind=='action_start':
        starts[aid]=e;a=action(e,aid,e['operation']);ctx=context_states(e)
        if e['operation'] in {'agent.generate_action','LLM.chat.completions.create'} and ctx.get('input_messages'):edge(aid,ctx['input_messages'],'READ')
        for snapshot in e.get('external_before',[]):
            sid=state(('external',e['pid'],snapshot['env_idx'],snapshot['upstream_session']),f'SimServer.user_sessions[{snapshot["upstream_session"]}] / env_idx={snapshot["env_idx"]}', 'authoritative local shopping environment: page, selected ASIN, options, goal, done, action counters',snapshot['value'],e,python_id=snapshot['python_id'])
            edge(aid,sid,'READ')
        if e['operation']=='agent.retain_turn':
            for name in ['observation','input_messages']:
                if name in ctx:edge(aid,ctx[name],'READ')
        if e['operation']=='memory.http':
            args=e.get('args',[]);path=args[0] if args else '';payload=args[1] if len(args)>1 else {}
            if path=='/memory/add':
                chunk=payload.get('chunk','');digest=hashlib.sha256(chunk.encode()).hexdigest()
                sid=state(('chunk',e['pid'],digest),'run_episode.memory_entries / MemoryClient.add(chunk) / serialized HTTP body','separately serialized action-observation entry; not shared Python storage across processes',chunk,e)
                edge(aid,sid,'READ');last_chunk[aid]=sid
                if digest in chunks_by_digest and chunks_by_digest[digest]!=sid:relation(sid,chunks_by_digest[digest],'COPIED_FROM','same serialized chunk transferred through observed MemoryClient HTTP request; distinct process storage')
                chunks_by_digest.setdefault(digest,sid)
        if e['operation']=='mem0._add_to_vector_store':
            messages=e.get('args',[[]])[0]
            for msg in messages if isinstance(messages,list) else []:
                if isinstance(msg,dict) and isinstance(msg.get('content'),str):
                    chunk=msg['content'];digest=hashlib.sha256(chunk.encode()).hexdigest()
                    sid=state(('chunk',e['pid'],digest),'serialized raw entry retained in runner.memory_entries and transmitted to Mem0','raw entry read by local Mem0 extraction pipeline',chunk,e)
                    edge(aid,sid,'READ');last_chunk[aid]=sid
                    if digest in chunks_by_digest and chunks_by_digest[digest]!=sid:relation(sid,chunks_by_digest[digest],'COPIED_FROM','HTTP-decoded message content in Mem0 worker; same bytes, separate process storage')
                    chunks_by_digest.setdefault(digest,sid)
    elif kind=='episode_initialized':
        aid=f'I{e["pid"]}_{i}';a=action(e,aid,'initialize episode retained objects');a['status']='observed_complete';ctx=context_states(e)
        for name in ['conversation','turns','agent_turns']:
            if name in ctx:edge(aid,ctx[name],'CREATE')
    elif kind=='prompt_assembled':
        aid=f'P{e["pid"]}_{i}';a=action(e,aid,'prompt assembly: clone conversation and append current prompt');a['status']='observed_complete';ctx=context_states(e)
        for name in ['conversation','observation']:
            if name in ctx:edge(aid,ctx[name],'READ')
        if 'input_messages' in ctx:
            edge(aid,ctx['input_messages'],'CREATE')
            for name in ['conversation','observation']:
                if name in ctx:relation(ctx['input_messages'],ctx[name],'DERIVED_FROM','run_shopping._clone_api_messages + _normalize_api_message; prompt_assembled checkpoint')
    elif kind=='retained_state_checkpoint':
        ctx_key=(e['pid'],(e.get('context') or {}).get('episode_step'),(e.get('context') or {}).get('turn_idx'),e['line'])
        if ctx_key in seen_checkpoints:
            context_states(e)
            continue
        seen_checkpoints.add(ctx_key)
        aid=f'R{e["pid"]}_{i}';a=action(e,aid,f'retain runner state at source line {e["line"]}');a['status']='observed_complete';ctx=context_states(e)
        # Two checkpoints: replacement conversation and append to runner turns.
        if 'input_messages' in ctx:edge(aid,ctx['input_messages'],'READ')
        if 'observation' in ctx:edge(aid,ctx['observation'],'READ')
        # Evidence in the checkpoint itself and source assignment determines mode.
        from_line=e['line']
        src=arena()/'run_shopping.py'
        previous=src.read_text().splitlines()[from_line-2].strip()
        if (e.get('retained_slot')=='conversation' or previous.startswith('conversation =')) and 'conversation' in ctx:
            last_retention[(e['pid'],(e.get('context') or {}).get('episode_step'))]=aid
            edge(aid,ctx['conversation'],'CREATE')
            if 'input_messages' in ctx:relation(ctx['conversation'],ctx['input_messages'],'DERIVED_FROM','new list = input_messages + assistant/observation messages; separate outer list, existing dictionaries shared')
        elif (e.get('retained_slot')=='turns' or previous=='turns.append(turn_record)') and 'turns' in ctx:edge(aid,ctx['turns'],'UPDATE')
    elif kind in {'action_end','action_error'} and aid in actions:
        a=actions[aid];a['end_ns']=e['time_ns'];a['status']='error' if kind=='action_error' else 'returned';a['error']=e.get('error')
        start=starts[aid];operation=start['operation'];ctx=context_states(e);args=start.get('args',[]);kwargs=start.get('kwargs',{})
        if operation=='agent.retain_turn' and 'agent_turns' in ctx:edge(aid,ctx['agent_turns'],'UPDATE')
        if operation=='environment.http' and kind=='action_end':
            result=e.get('result') or {};path=args[0] if args else ''
            if isinstance(result,dict) and isinstance(result.get('observation'),dict) and 'observation_python_id' in e:
                episode=(e.get('context') or {}).get('episode_step')
                sid=state((e['pid'],episode,'observation',e['observation_python_id']),f'run_episode(step={episode}).observation; decoded response from {path}','agent-side observation copy; not the authoritative WebShop state',result['observation'],e,aid,python_id=e['observation_python_id'])
            if path=='/env/initialize' and len(args)>1:
                task_path=Path(args[1].get('env_config',{}).get('task_file',''))
                if task_path.is_file():
                    sid=state(('task_file',str(task_path)),str(task_path),'actual per-product task file read by environment initialization',json.loads(task_path.read_text()),e)
                    edge(aid,sid,'READ')
                    if task_sid:relation(sid,task_sid,'DERIVED_FROM','executed process_task_file_split -> build_single_step_task -> write_temp_task_file')
        for snapshot in e.get('external_after',[]):
            key=('external',e['pid'],snapshot['env_idx'],snapshot['upstream_session'])
            access='UPDATE' if key in keys else 'CREATE'
            state(key,f'SimServer.user_sessions[{snapshot["upstream_session"]}] / env_idx={snapshot["env_idx"]}','authoritative local shopping environment: page, selected ASIN, options, goal, done, action counters',snapshot['value'],e,aid,access,snapshot['python_id'])
        if 'retained' in e and e['retained']:
            owner=e['retained_owner_python_id']
            sid=state(('env_tracking',e['pid'],owner),f'WebshopPlusEnvClient instance {owner}: completed_steps, purchased_asins/prices, total expense, agent_outputs','external benchmark purchase/progress tracker; authoritative upstream page state is not instrumented',e['retained'],e,aid,'UPDATE',owner)
        if operation in {'qdrant.insert','qdrant.update'} and kind=='action_end':
            if operation=='qdrant.insert':
                ids=kwargs.get('ids',args[2] if len(args)>2 else []);payloads=kwargs.get('payloads',args[1] if len(args)>1 else [])
                for index,ident in enumerate(ids):
                    value=payloads[index] if index<len(payloads) else {}
                    sid=state(('mem0_record',str(ident)),f'local Qdrant record UUID {ident}','persistent Mem0 record and stored embedding representation',value,e,aid)
                    parent=start.get('parent_action_id')
                    while parent:
                        if parent in last_chunk:relation(sid,last_chunk[parent],'DERIVED_FROM','instrumented Mem0 extraction worker -> vector insert within the same observed parent call');break
                        parent=actions.get(parent,{}).get('parent_action_id')
            else:
                ident=kwargs.get('vector_id',args[0] if args else None)
                if ident:state(('mem0_record',str(ident)),f'local Qdrant record {ident}','persistent Mem0 record',kwargs.get('payload',{}),e,aid,'UPDATE')
        if operation in {'qdrant.search','qdrant.get'} and kind=='action_end':
            result=e.get('result') or [];result=result if isinstance(result,list) else [result]
            for record in result:
                if isinstance(record,dict) and 'id' in record:
                    sid=state(('mem0_record',str(record['id'])),f'local Qdrant record {record["id"]}','persistent Mem0 record accessed by search/get',record.get('payload',record),e)
                    edge(aid,sid,'READ')
        if operation in ('mem0.embed','embedding.local') and kind=='action_end':
            # Embedding output is transient here; its stored representation is part
            # of a Qdrant record only when an actual insert/update is observed.
            a['note']='embedding return value is not promoted to an independent retained state'

ordered=sorted(actions.values(),key=lambda a:a['start_ns'])
# Files are separate retained copies, never treated as shared in-memory objects.
for path in sorted((OUT/'results').rglob('*.json')) if (OUT/'results').exists() else []:
    try:value=json.loads(path.read_text())
    except (ValueError,OSError):continue
    if events:state(('task_file' if ('task_file',str(path)) in keys else 'artifact',str(path)),str(path),'persisted benchmark artifact; separate serialized copy',value,events[-1])
graph={'status':'observed_execution' if any(a['operation']=='agent.generate_action' for a in ordered) else 'no_observed_agent_action','session_id':session,'session_definition':'one official bundled shopping task, all internal product episodes','actions':ordered,'states':list(states.values()),'action_state_edges':edges,'state_state_relations':relations,'runtime_bindings':[{'action_id':a['action_id'],'pid':a['pid'],'thread_id':a['thread_id'],'host_file':'gpu-host.txt'} for a in ordered]}
(OUT/'graph.json').write_text(json.dumps(graph,ensure_ascii=False,indent=2)+'\n')
with (OUT/'actions.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['order','session_id','action_id','operation','read_states','created_or_updated_states','status','pid'])
    for n,a in enumerate(ordered,1):
        es=[x for x in edges if x['action_id']==a['action_id']]
        w.writerow([n,session,a['action_id'],a['operation'],','.join(x['state_id'] for x in es if x['access']=='READ'),','.join(x['state_id']+':'+x['access'] for x in es if x['access']!='READ'),a['status'],a['pid']])
mermaid=['flowchart LR']
linked_actions={x['action_id'] for x in edges}
for a in ordered:
    if a['action_id'] in linked_actions:mermaid.append(f'  {a["action_id"]}["{a["action_id"]}: {a["operation"][:65]}"]')
for s in states.values():mermaid.append(f'  {s["state_id"]}[("{s["state_id"]}: {s["role"][:65]}")]')
for e in edges:mermaid.append(f'  {e["action_id"]} -->|{e["access"]}| {e["state_id"]}')
for e in relations:mermaid.append(f'  {e["source"]} -. {e["type"]} .-> {e["target"]}')
if not states:mermaid.append('  blocked["No retained state was observed"]')
(OUT/'graph.mmd').write_text('\n'.join(mermaid)+'\n')
print(json.dumps({'events':len(events),'actions':len(actions),'states':len(states),'edges':len(edges),'status':graph['status']}))

views=OUT/'graph_views';views.mkdir(exist_ok=True)
episodes=[]
for e in events:
    if e['kind']=='episode_start':episodes.append({'step':e.get('step'),'start':e['time_ns'],'end':float('inf')})
    elif e['kind']=='episode_end':
        for episode in reversed(episodes):
            if episode['step']==e.get('step') and episode['end']==float('inf'):
                episode['end']=e['time_ns'];break
panels=[('setup',[a for a in ordered if not any(p['start']<=a['start_ns']<=p['end'] for p in episodes)])]
for episode in episodes:panels.append((f'product-{episode["step"]}',[a for a in ordered if episode['start']<=a['start_ns']<=episode['end']]))
for name,panel_actions in panels:
    aids={a['action_id'] for a in panel_actions}
    panel_edges=[e for e in edges if e['action_id'] in aids]
    sids={e['state_id'] for e in panel_edges}
    panel_relations=[r for r in relations if r['source'] in sids and r['target'] in sids]
    if name=='setup':sids|={sid for sid in states if not any(e['state_id']==sid for e in edges)}
    output=['flowchart LR']
    for a in panel_actions:
        if any(e['action_id']==a['action_id'] for e in panel_edges):output.append(f'  {a["action_id"]}["{a["action_id"]}: {a["operation"][:55]}"]')
    for sid in sorted(sids,key=lambda v:int(v[1:])):output.append(f'  {sid}[("{sid}: {states[sid]["role"][:55]}")]')
    for e in panel_edges:output.append(f'  {e["action_id"]} -->|{e["access"]}| {e["state_id"]}')
    for r in panel_relations:output.append(f'  {r["source"]} -. {r["type"]} .-> {r["target"]}')
    (views/(name+'.mmd')).write_text('\n'.join(output)+'\n')
