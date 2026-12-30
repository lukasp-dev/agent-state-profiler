# Figures of the agent-state-profiler system (English). Plain SVG; render with rsvg-convert -z 1.5.
import html, json, sys, os
FONT="Inter, Noto Sans, Noto Sans CJK KR, sans-serif"
C=dict(bg='#ffffff', ink='#1d1d1f', mute='#6b6b6b', line='#8a8a8a',
       ours='#e8f1fb', oursb='#338ced', mem='#fdebdd', memb='#e76624', env='#fbe3ec', envb='#e24d8b',
       gpu='#efeafc', gpub='#9887ef', obs='#e6f6f1', obsb='#00a888', store='#f5f0e1', storeb='#d28e05',
       grey='#f1f1f1', greyb='#9a9a9a', red='#c0392b')
class Fig:
    def __init__(s,w,h): s.w,s.h=w,h; s.o=[]
    def box(s,x,y,w,h,title,lines=(),fill='#fff',stroke='#999',r=8,ts=15,ls=12.5,dash=None,bold=True):
        d=f' stroke-dasharray="{dash}"' if dash else ''
        s.o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1.6"{d}/>')
        ty=y+ts+10
        s.o.append(f'<text x="{x+12}" y="{ty}" font-size="{ts}" font-weight="{"700" if bold else "400"}" fill="{C["ink"]}">{html.escape(title)}</text>')
        for i,l in enumerate(lines):
            s.o.append(f'<text x="{x+12}" y="{ty+ls*1.5*(i+1)+2}" font-size="{ls}" fill="{C["mute"]}">{html.escape(l)}</text>')
    def text(s,x,y,t,size=12.5,fill=None,anchor='start',weight='400'):
        s.o.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill or C["ink"]}">{html.escape(t)}</text>')
    def arrow(s,x1,y1,x2,y2,label='',color=None,dash=None,lx=None,ly=None,size=11.5,bend=None,head=True):
        color=color or C['line']; d=f' stroke-dasharray="{dash}"' if dash else ''
        path=f'M{x1},{y1} L{x2},{y2}' if bend is None else f'M{x1},{y1} Q{bend[0]},{bend[1]} {x2},{y2}'
        mk=' marker-end="url(#ah)"' if head else ''
        s.o.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="1.6"{d}{mk}/>')
        if label:
            mx=(x1+x2)/2 if lx is None else lx; my=(y1+y2)/2-5 if ly is None else ly
            wdt=sum(size*(0.56 if ord(ch)<128 else 1.0) for ch in label)+10
            s.o.append(f'<rect x="{mx-wdt/2}" y="{my-size}" width="{wdt}" height="{size+6}" rx="3" fill="#fff" fill-opacity="0.92"/>')
            s.o.append(f'<text x="{mx}" y="{my}" font-size="{size}" text-anchor="middle" fill="{color if color!=C["line"] else C["ink"]}">{html.escape(label)}</text>')
    def group(s,x,y,w,h,title,stroke='#bbb',fill='none',dash='6,4'):
        s.o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill}" stroke="{stroke}" stroke-width="1.4" stroke-dasharray="{dash}"/>')
        s.o.append(f'<text x="{x+12}" y="{y+20}" font-size="13.5" font-weight="700" fill="{C["mute"]}">{html.escape(title)}</text>')
    def save(s,path,title):
        head=(f'<svg xmlns="http://www.w3.org/2000/svg" width="{s.w}" height="{s.h}" viewBox="0 0 {s.w} {s.h}" font-family="{FONT}">'
              f'<defs><marker id="ah" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="{C["line"]}"/></marker></defs>'
              f'<rect width="100%" height="100%" fill="{C["bg"]}"/>'
              f'<text x="24" y="34" font-size="20" font-weight="700" fill="{C["ink"]}">{html.escape(title)}</text>')
        open(path,'w').write(head+'\n'.join(s.o)+'</svg>')

# ---------- Fig 1
f=Fig(1400,560)
f.group(24,60,300,470,'Login node')
f.box(44,100,260,110,'scripts/slurm/submit.sh',['workload, --model preset, QOS, time limit','ASP_ONE_CHIP / ASP_EXCLUSIVE options','one sbatch call → job id'],fill=C['ours'],stroke=C['oursb'])
f.box(44,240,260,96,'Code and configuration',['agent-state-profiler (git)','configs/site.env, configs/taxonomy/','third_party/MemoryArena + port.patch'],fill=C['grey'],stroke=C['greyb'])
f.box(44,366,260,140,'Analysis CLIs (any node)',['analysis.memory_split, critical_path,','breakdown, event_cost, state_graph,','adapter.replay (scores the hints),','taxonomy.offline_labeler (human review sample)'],fill=C['obs'],stroke=C['obsb'])
f.box(360,100,170,110,'Slurm',['gpu-h200 · gts-ag117','inferno / embers queues','cgroup: cores, RAM, GPUs'],fill=C['grey'],stroke=C['greyb'])
f.arrow(304,150,360,150,'sbatch')
f.group(570,60,420,470,'GPU node (one job)')
f.box(590,100,380,150,'scripts/run/shopping.sh + lib.sh',['1 private network namespace (unshare -Urn)','2 placement check (one chip?), stage model + venv to NVMe /tmp','3 start servers: vLLM LLM (GPU 0), embedding + labeler (GPU 1),','   memory service, env service, WebShop, adapter, samplers','4 run the runner → 6 episodes'],fill=C['ours'],stroke=C['oursb'])
f.box(590,280,380,110,'Run directory (NVMe /tmp, rsync to Lustre at the end)',['trace-<pid>.jsonl · resources.jsonl · progress.log','state_content · adapter_graph.json · results/','vllm.log · placement.txt · run_manifest.json'],fill=C['store'],stroke=C['storeb'])
f.arrow(780,250,780,280,'writes')
f.box(590,420,380,86,'At exit: automatic follow-up job',['scripts/slurm/update_site.sh submitted with afterany dependency','(cpu-small, outside the namespace: it needs the network)'],fill=C['grey'],stroke=C['greyb'])
f.arrow(530,150,590,150,'schedules')
f.group(1030,60,346,470,'Shared storage · web')
f.box(1050,100,306,86,'Lustre /storage/scratch1',['asp-runs/<date>_<workload>_<job>/','model weights, data, venv originals'],fill=C['store'],stroke=C['storeb'])
f.arrow(970,335,1050,160,'rsync',bend=(1010,300),lx=1000,ly=250)
f.box(1050,220,306,150,'Site update job (cpu-small)',['views/site.py: views of new runs','(resource_view, graph_view, report, summary)','AES-GCM encryption, random file names','web/ (React + Vite) build → vercel deploy'],fill=C['obs'],stroke=C['obsb'])
f.arrow(970,463,1050,300,'sbatch',bend=(1010,420),lx=1000,ly=395)
f.arrow(1200,186,1200,220,'reads')
f.box(1050,400,306,106,'Browser',['agent-state-runs.vercel.app (password)','tabs: Summary · Turns · Memory ops ·','State graph · Resources · Report'],fill=C['ours'],stroke=C['oursb'])
f.arrow(1200,370,1200,400,'deploy')
f.arrow(304,440,590,345,'reads run directories (Lustre)',bend=(450,520),dash='4,3',lx=450,ly=478)
f.save('fig1-pipeline.svg','Figure 1. The path of one run: submit → GPU node → results → web')

# ---------- Fig 2
f=Fig(1400,810)
f.group(24,60,1352,700,"Inside one GPU node: our job's cgroup and private network namespace (all traffic on 127.0.0.1)")
f.box(50,110,300,130,'runner  (workloads/shopping/run.py)',['MemoryArena run_shopping.py, unmodified','+ observes agent LLM calls, memory requests, episodes','WebShopAgent: think → act (search / click / buy)','one pid, 6 episodes in sequence'],fill=C['ours'],stroke=C['oursb'])
f.box(50,330,300,110,'env service  (services.py env)',['MemoryArena env server + webshop.* observers','WebshopPlusEnvClient: instructions, reward, step changes'],fill=C['env'],stroke=C['envb'])
f.box(50,500,300,96,'WebShop server  (webshop_lite.py)',['the fake shop: search engine + 1.18 M products (15 GiB RAM)','webshop.observation observed'],fill=C['env'],stroke=C['envb'])
f.box(390,330,300,150,'memory service  (services.py memory)',['MemoryArena memory server + memory_hooks','backend: mem0 (default) · letta · hipporag · store · vector','mem0 add = 2 fact-extraction LLM calls, embeddings,','qdrant (local), sqlite history; all as action spans + state_access','retrieval = 1 embedding + qdrant search (~50 ms)'],fill=C['mem'],stroke=C['memb'])
f.arrow(200,240,200,330,'environment.http: reset / step',color=C['envb'],lx=200,ly=290)
f.arrow(200,440,200,500,'HTTP',color=C['envb'])
f.arrow(350,200,540,330,'memory.http: search / add',color=C['oursb'],lx=470,ly=262)
f.group(730,100,300,310,'GPU 0',stroke=C['gpub'])
f.box(750,130,260,120,'vLLM: agent LLM',['Qwen3.8-27B FP8','agent generations + mem0 extraction calls','/metrics: queue · prefill · decode ·','KV cache · prefix-cache hits'],fill=C['gpu'],stroke=C['gpub'])
f.text(750,285,'GPU memory 108 GiB (weights + KV cache)',size=12,fill=C['mute'])
f.group(730,430,300,290,'GPU 1',stroke=C['gpub'])
f.box(750,460,260,86,'vLLM: embedding server',['Qwen3-Embedding-0.6B (1024-d)','embeddings for mem0'],fill=C['gpu'],stroke=C['gpub'])
f.box(750,570,260,120,'vLLM: run-time labeler',['LLM for taxonomy labels','(label_prompt.md, temperature 0)','called only by the adapter: separate','from the agent path, not in its timings'],fill=C['gpu'],stroke=C['gpub'])
f.arrow(350,140,750,170,'agent LLM calls (OpenAI API)',color=C['oursb'],lx=560,ly=142)
f.arrow(690,360,750,215,'mem0 extraction LLM calls',color=C['memb'],lx=640,ly=310)
f.arrow(690,440,750,500,'embedding requests',color=C['memb'],lx=640,ly=505)
f.group(1060,100,296,620,"Observation (the profiler's)",stroke=C['obsb'])
f.box(1080,130,256,150,'tracing (inside each process)',['trace.py: action spans, parent-child,','kwargs, vLLM counters','state_access / state_derive:','which state was C/R/U/D by whom','action_counters: thread CPU, faults, ctx sw','→ trace-<pid>.jsonl'],fill=C['obs'],stroke=C['obsb'])
f.box(1080,300,256,150,'adapter daemon  (adapter/daemon.py)',['receives every process\'s events live','over a unix socket','updates the Action–State graph at once,','computes a hint word per state','runtime_labeler → taxonomy state','→ adapter_graph.json, requests.jsonl'],fill=C['obs'],stroke=C['obsb'])
f.box(1080,470,256,150,'samplers  (monitor/resources.py)',['every 1 s: /proc (RSS, PSS, faults, ctx sw),','perf counters (IPC, LLC, dTLB per group),','cgroup, vmstat, NVML, vLLM /metrics,','lo traffic → resources.jsonl','progress.py: progress.log every 10 s'],fill=C['obs'],stroke=C['obsb'])
f.box(1080,640,256,66,'job shell  (lib.sh)',['placement.txt, gpu_check, staging,','nsys window (optional), cleanup, rsync'],fill=C['grey'],stroke=C['greyb'])
f.arrow(350,112,1080,150,'runner · memory · env · WebShop: spans and state events → own trace file + adapter socket',dash='4,3',color=C['obsb'],lx=560,ly=100)
f.arrow(690,345,1080,340,'',dash='4,3',color=C['obsb'],bend=(900,300))
f.arrow(1080,420,1010,600,'label requests',color=C['gpub'],lx=1035,ly=505,bend=(1040,560))
f.text(50,785,'Colours: blue = agent path (runner), orange = memory system, pink = environment, purple = GPU servers, green = profiler observation. Dashed = observation events.',size=12,fill=C['mute'])
f.text(50,803,'The process group names (llm, embed, labeler, memory, env, webshop, runner) are the Groups chips of the resource page. The samplers read all of these processes from outside through /proc.',size=12,fill=C['mute'])
f.save('fig2-job.svg','Figure 2. The processes of one job and who calls whom')

# ---------- Fig 3
f=Fig(1400,620)
f.group(24,60,330,540,'Raw data left in the run directory')
f.box(44,100,290,120,'trace-<pid>.jsonl',['action spans (op, parent, start/end, kwargs, vLLM counters)','state_access · state_derive','episode_start/end, session bounds','state_content-<pid>.jsonl: text for labeling'],fill=C['store'],stroke=C['storeb'])
f.box(44,250,290,96,'resources.jsonl',['1 s samples, cumulative counters (intervals = differences)','procs · hw · cgroup · gpu · vllm · net · vmstat'],fill=C['store'],stroke=C['storeb'])
f.box(44,376,290,86,'adapter_graph.json · adapter_stats.json',['the live graph, hint words, label delays','adapter time per event, request stream size'],fill=C['store'],stroke=C['storeb'])
f.box(44,492,290,86,'results/ · run_manifest · placement',['MemoryArena scoring (per-step correctness)','model, settings, placement record'],fill=C['store'],stroke=C['storeb'])
f.group(400,60,480,540,'Analysis (src/agent_state_profiler/analysis, taxonomy, adapter)')
f.box(420,100,440,96,'memory_split  "who was working"',['episode time cut gap-free into pieces with one worker each:','agent LLM / memory system (its LLM, embeddings, store) / env / glue','backend-agnostic → compare runs, mem0 vs letta'],fill=C['obs'],stroke=C['obsb'])
f.box(420,216,440,86,'critical_path · breakdown · event_cost',["every ns of the runner's wall time to one leaf, across processes",'waits, queueing, idle; why an event happened and what it cost'],fill=C['obs'],stroke=C['obsb'])
f.box(420,322,440,110,'state_graph · segments · offline_labeler · adapter.replay',['Action–State graph: lifetime, reuse, size, cost per state','taxonomy state (5 functions × internal/external × volatile)','per-segment LLM labels, human review sample and kappa; hint scores'],fill=C['obs'],stroke=C['obsb'])
f.box(420,452,440,126,'resource_view · graph_view · report · hardware',['resource_view.html: timeline (who was working, turns, mem0 calls / inside),','45 charts with capacities, shared-hardware marks, ordered table, only <backend>','graph_view.html: graph explorer / report.md: call order and state list'],fill=C['obs'],stroke=C['obsb'])
f.arrow(334,160,420,148,''); f.arrow(334,300,420,260,''); f.arrow(334,160,420,370,'',bend=(370,330)); f.arrow(334,420,420,500,''); f.arrow(334,300,420,520,'',bend=(360,520))
f.group(920,60,456,540,'Where it is read')
f.box(940,100,416,150,'Run site (site.py → web/, Vercel)',['Summary: results, hardware, memory tiles, comparison of runs','Turns: prompt, reply and time per turn','Memory ops: open one mem0 add and see what it did inside','State graph · Resources · Report: the HTML views as built','encrypted per run, opened with a password'],fill=C['ours'],stroke=C['oursb'])
f.box(940,280,416,110,'Documents',['docs/profiling.md: formats and tools','docs/architecture.md: these figures','Notion: Phoenix cluster structure, this page'],fill=C['grey'],stroke=C['greyb'])
f.box(940,420,416,158,'Questions this answers',['does the memory system take more time than the agent? (mem0: 53%)','which states are reused, which are written once and never read','do the hint words predict the real accesses? (adapter.replay)','how much do measurements move: exclusive · one chip · shared node'],fill=C['mem'],stroke=C['memb'])
f.arrow(860,180,940,175,''); f.arrow(860,520,940,200,'',bend=(900,420)); f.arrow(860,370,940,470,'',bend=(900,440))
f.save('fig3-analysis.svg','Figure 3. From raw data to analysis to the places it is read')

# ---------- Fig 4: from the Action-State graph to memory hints
f=Fig(1400,760)
f.group(24,60,290,480,'1  What the run records')
f.box(44,100,250,150,'state_access (per access)',['action_id: innermost traced action','access: CREATE / READ / UPDATE / DELETE','state_id: backend id or content hash','object kind, backend, location, size','shopping run: 287 states, 1,908 edges'],fill=C['store'],stroke=C['storeb'],ls=12)
f.box(44,270,250,110,'state_derive',['COPY_OF, SPLIT_OF: same bytes elsewhere','EXTRACTED_FROM, SUMMARY_OF: via an LLM','CONTAINS: prompts, memory contexts'],fill=C['store'],stroke=C['storeb'],ls=12)
f.box(44,400,250,124,'Object kinds (this workload)',['webshop.catalog, webshop.session','env.task_state, env.observation','runner.llm_prompt, runner.llm_completion','runner.prompt_message, memory_chunk,','runner.memory_context, mem0.memory'],fill=C['store'],stroke=C['storeb'],ls=12)
f.group(340,60,320,480,'2  Taxonomy state (the high-level mapping)')
f.box(360,100,280,140,'function',['Semantic · Episodic · Procedural ·','Execution · Persona','fixed by kind for some objects, else','labeled from content, per segment, by the','labeler LLM (run-time: p50 1.1 s after creation)'],fill=C['obs'],stroke=C['obsb'],ls=12)
f.box(360,260,280,70,'location',['internal (held by the agent) / external','(the world: page, catalog, DB)'],fill=C['obs'],stroke=C['obsb'],ls=12)
f.box(360,350,280,70,'volatile',['values the world can change (price,','stock, result lists); set by the labeler'],fill=C['obs'],stroke=C['obsb'],ls=12)
f.text(360,450,'Run 17498647, labels at the end of the run:',size=12,fill=C['mute'])
f.text(360,468,'Semantic 127 · Execution 76 · Episodic 14 · Unknown 70',size=12,fill=C['mute'])
f.text(360,486,'47% of states had their label before their first use',size=12,fill=C['mute'])
f.text(360,504,'(68% of the labeled ones); 66 were used unlabeled.',size=12,fill=C['mute'])
f.group(690,60,370,480,'3  Adapter: online hints per state')
f.box(710,100,330,160,'Hints (adapter/model.py, hints.py)',['expected_reuse: next_turn / in_task / later_task / none','priority: low / medium / high','discardable: yes / no','reconstructability: exact / inexact / impossible','reconstruction cost bucket · sharing (users)','RulesPolicy: kind + taxonomy state + facts seen so far','HistoryPolicy: most common value in earlier runs'],fill=C['obs'],stroke=C['obsb'],ls=12)
f.box(710,280,330,244,'Examples of the rules (kind, state, state_derive)',['a prompt: read once, then reuse = none','a memory record (mem0.memory): never discardable,','  reuse later_task (113 later reads were seen)','an Execution state whose task ended: discardable','COPY_OF with the source alive: reconstruct exactly','an observation or completion: a snapshot, impossible','retrieved or included in a prompt → priority high','every new fact (read, included, task end)','  re-evaluates the hints of that state'],fill='#fff',stroke=C['obsb'],ls=12)
f.group(1090,60,286,480,'4  Hint word → OS side')
f.box(1110,100,246,130,'Hint word (hints.pack)',['FULL: 17 bits in one 32-bit word per','state object (an object table entry)','PTE3: 3 bits that fit the x86-64 PTE','software bits 9–11: [high priority]','[reused in task] [discardable]'],fill=C['gpu'],stroke=C['gpub'],ls=12)
f.box(1110,250,246,130,'Requests (adapter/backend.py)',['create(obj, word) · update(obj, word)','access(obj, edge) · release(obj)','run 17498647: 286 create, 826 update,','1,908 access; 467 KB stream;','3 µs per event (p50)'],fill=C['gpu'],stroke=C['gpub'],ls=12)
f.box(1110,400,246,124,"Today's stand-ins",['LogBackend: the request stream','ShmBackend: a /dev/shm file per state,','hints become madvise: WILLNEED','(reuse soon), COLD (none, low priority),','PAGEOUT / hole punch (discardable)'],fill=C['gpu'],stroke=C['gpub'],ls=12)
f.arrow(294,175,360,165,''); f.arrow(640,165,710,180,''); f.arrow(1040,180,1110,160,''); f.arrow(1233,230,1233,250,''); f.arrow(1233,380,1233,400,'')
f.box(44,570,1332,170,'Why the OS needs this: what the kernel cannot see on its own (numbers from the shopping runs)',[
 'Memory: the job cgroup sat at its 128 GiB limit while 97 GiB of model files streamed through the page cache; the kernel reclaimed 23 GiB by LRU and re-read 2.7 GiB (694 k refaults, 680 major faults).',
 'It cannot know that the 5.5 GB catalog is read every 51 s for the whole run while the staged weights are dead after loading. The adapter knows: webshop.catalog = Semantic / external, reuse later_task; staging files = reuse none.',
 'GPU: one vLLM serves the agent and mem0 in turn, never concurrently (max 1 request running, KV cache 1.4% used): mem0\'s 15.2 min sit on the agent\'s critical path. Priority hints are what a scheduler needs to overlap them.',
 'Timing: labels arrive 1.1 s after a state is created and half of the states are used before that, so the first hint comes from kind-based rules; replay: priority 77% right at creation and 83% at the end, discardable 99.3%,',
 'reconstructability 91%, no unsafe use after a discardable hint; reuse at creation only 36%, because 176 of 301 states were still "unknown" when created (their label had not arrived).'],fill='#fff8f1',stroke=C['memb'],ts=14,ls=12)
f.save('fig4-mapping-to-memory.svg','Figure 4. From the Action–State graph to memory: how a hint reaches the OS')

# ---------- Fig 5: memory timeline of run 17498647 (cgroup) with phases
d=json.load(open(sys.argv[1])) if len(sys.argv)>1 else None
if d:
    f=Fig(1400,520)
    X0,X1,Y0,Y1=80,1360,80,420; T=max(r['t'] for r in d['series']); L=128
    def px(t): return X0+(X1-X0)*t/T
    def py(g): return Y1-(Y1-Y0)*g/140
    f.o.append(f'<line x1="{X0}" y1="{py(L)}" x2="{X1}" y2="{py(L)}" stroke="{C["red"]}" stroke-dasharray="6,4"/>')
    f.text(X1,py(L)-6,'cgroup limit 128 GiB',size=12,fill=C['red'],anchor='end')
    for g in (0,32,64,96,128):
        f.o.append(f'<line x1="{X0}" y1="{py(g)}" x2="{X1}" y2="{py(g)}" stroke="#eee"/>'); f.text(X0-8,py(g)+4,f'{g} GiB',size=11,fill=C['mute'],anchor='end')
    for m in range(0,int(T//60)+1,5):
        f.o.append(f'<line x1="{px(m*60)}" y1="{Y1}" x2="{px(m*60)}" y2="{Y1+5}" stroke="#999"/>'); f.text(px(m*60),Y1+18,f'{m} min',size=11,fill=C['mute'],anchor='middle')
    def poly(key,color,width=2):
        pts=' '.join(f'{px(r["t"]):.1f},{py(r[key]):.1f}' for r in d['series'][::3]); f.o.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}"/>')
    # file cache as a band under current
    pts=' '.join(f'{px(r["t"]):.1f},{py(r["cur"]):.1f}' for r in d['series'][::3]); base=' '.join(f'{px(r["t"]):.1f},{py(r["anon"]):.1f}' for r in d['series'][::-3])
    f.o.append(f'<polygon points="{pts} {base}" fill="{C["store"]}" stroke="none"/>')
    pts=' '.join(f'{px(r["t"]):.1f},{py(r["anon"]):.1f}' for r in d['series'][::3]); base=f'{px(d["series"][-1]["t"]):.1f},{py(0)} {px(0):.1f},{py(0)}'
    f.o.append(f'<polygon points="{pts} {base}" fill="{C["ours"]}" stroke="none"/>')
    poly('cur',C['storeb']); poly('anon',C['oursb'])
    # reclaim rate as red bars (GiB per 10 s) along the bottom
    S=d['series']; 
    for i in range(0,len(S)-10,10):
        a,b=S[i],S[i+10]; steal=(b['pgsteal']-a['pgsteal'])*4096/2**30
        if steal>0.05:
            h=min(steal*12,100); f.o.append(f'<rect x="{px(a["t"])}" y="{py(0)-h}" width="{max(px(b["t"])-px(a["t"]),1.5)}" height="{h}" fill="{C["red"]}" fill-opacity="0.55"/>')
    # phases
    marks=[(t,p) for t,p in d['phases'] if any(k in p for k in ('episode_start','runner start','page cache dropped','LLM ready'))]
    for t,p in marks:
        if t<0: continue
        f.o.append(f'<line x1="{px(t)}" y1="{Y0}" x2="{px(t)}" y2="{Y1}" stroke="#bbb" stroke-dasharray="3,3"/>')
        lab='episode '+p.split()[-1] if 'episode_start' in p else ('runner start' if 'runner start' in p else ('page cache dropped' if 'dropped' in p else 'LLM ready'))
        yy={'LLM ready':Y0+12,'runner start':Y0+40,'page cache dropped':Y0+26}.get(lab,Y0+26)
        f.text(px(t)+3,yy,lab,size=10.5,fill=C['mute'])
    f.text(X0,Y1+44,'Area: job cgroup memory. Blue = anonymous memory of our processes (runner, WebShop, vLLM host side, memory service). Tan = file pages (page cache) charged to the job.',size=12,fill=C['mute'])
    f.text(X0,Y1+62,'Red bars at the bottom = pages the kernel reclaimed in that 10 s (height ∝ GiB). All reclaim happened in the first 3.5 minutes, while the model files were staged through the page cache up to the limit.',size=12,fill=C['mute'])
    f.text(X0,Y1+80,'Run 17498647 (shared node, 2 GPUs, 16 cores, 128 GiB): 23.0 GiB reclaimed, 2.7 GiB refaulted, 680 major faults. During the episodes the job used 54–80 GiB and nothing was reclaimed.',size=12,fill=C['mute'])
    f.save('fig5-memory-timeline.svg','Figure 5. Where memory contention appeared in one run: the cgroup at its limit during staging')
print('svg written')
