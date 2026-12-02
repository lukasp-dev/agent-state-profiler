"""Interactive view of a run's Action-State graph, in the style of Obsidian's graph view: one
self-contained HTML file (no network), force layout, pan / zoom / drag, hover to light up a
node's neighbours, click for its details.

    python -m agent_state_profiler.analysis.graph_view <run dir> [--out FILE] [--no-actions]

Reads, from the run directory:
  adapter_graph.json   the live adapter's graph: run-time taxonomy state (LLM labeler) and the online
                       hints it sent while the run went
  state_graph.json     the offline graph (python -m agent_state_profiler.analysis.state_graph): observed
                       lifetime, reuse, sharing, reconstructability, criticality, sizes
  state_content-*.jsonl  state text (a snippet goes into the details panel)
Either graph alone is enough; with both, each state shows run-time hints next to the
observed values. Output: <run dir>/state_graph_view.html.

Nodes: states (colour = taxonomy state, size = bytes, hollow = external / environment state) and,
unless --no-actions, the actions that touched them (small grey dots). Links: access edges
(action -> state, CREATE / READ / UPDATE / DELETE) and state relations (CONTAINS,
EXTRACTED_FROM, SPLIT_OF, COPY_OF, ...).
"""
import argparse
import glob
import json
from pathlib import Path

SNIPPET = 600


def _load(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def _texts(run):
    out, by_md5 = {}, {}
    for f in sorted(glob.glob(str(run / 'state_content-*.jsonl'))):
        for line in open(f, encoding='utf-8', errors='replace'):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if 'text_md5' in r:
                by_md5[r['text_md5']] = r.get('text', '')
            elif 'text' in r and r.get('state_id'):
                out[r['state_id']] = r['text']             # last version wins
            elif 'parts' in r and r.get('state_id'):        # a prompt: its messages in order
                out.setdefault(r['state_id'], [p for p in r['parts']])
    for sid, v in list(out.items()):
        if isinstance(v, list):
            out[sid] = '\n\n'.join(f"[{role}] {by_md5.get(h, '')}" for role, h in v)
    return {k: v[:SNIPPET] for k, v in out.items()}


def _short(sid):
    return sid if len(sid) <= 34 else sid[:22] + '…' + sid[-8:]


def build(run, actions=True):
    run = Path(run)
    live = _load(run / 'adapter_graph.json') or {}
    off = (_load(run / 'state_graph.json') or {}).get('graph') or {}
    if not live and not off:
        raise SystemExit(f'{run}: neither adapter_graph.json nor state_graph.json')
    texts = _texts(run)
    nodes, links = {}, []

    off_states = {s['id']: s for s in off.get('states', [])}
    live_states = {s['state_handle']: s for s in live.get('states', [])}
    for sid in list(dict.fromkeys(list(live_states) + list(off_states))):
        L, O = live_states.get(sid, {}), off_states.get(sid, {})
        h = L.get('hints') or {}
        taxonomy_state = h.get('taxonomy_state') or O.get('taxonomy_state', O.get('class'))
        crit = O.get('criticality') or {}
        reuse = O.get('reuse') or {}
        info = {
            'kind': L.get('kind') or O.get('object'),
            'taxonomy state': taxonomy_state or 'unlabeled',
            'taxonomy state source': 'run-time' if h.get('taxonomy_state') else ('offline' if O.get('taxonomy_state', O.get('class')) else None),
            'taxonomy state mix (bytes)': ', '.join(f'{k} {v:.0%}' for k, v in sorted(
                (O.get('taxonomy_mix') or {}).items(), key=lambda kv: -kv[1]) if k != 'volatile_frac') or None,
            'location': h.get('location') or O.get('location'),
            'bytes': O.get('bytes') if O.get('bytes') is not None else L.get('size'),
            'accesses': O.get('accesses'),
            'lifetime s': None if O.get('lifetime_s') is None else round(O['lifetime_s'], 3),
            'reads same task / later tasks': (f"{reuse.get('reads_same_task')} / {reuse.get('reads_later_tasks')}"
                                              if reuse else None),
            'sharing (actions)': (O.get('sharing') or {}).get('actions', h.get('sharing')),
            'volatile': h.get('volatile'),
            'observed: discardable': O.get('discardable'),
            'observed: reconstructability': O.get('reconstructability'),
            'observed: criticality': crit.get('level'),
            'hint: expected reuse': h.get('expected_reuse'),
            'hint: priority': h.get('priority'),
            'hint: discardable': h.get('discardable'),
            'hint: reconstructability': h.get('reconstructability'),
            'write cost s': (O.get('write_cost') or {}).get('seconds'),
            'derived from': O.get('derived_from'),
        }
        nodes[sid] = dict(id=sid, t='s', label=_short(sid), taxonomy_state=info['taxonomy state'],
                          ext=info['location'] == 'external', bytes=info['bytes'] or 0,
                          kind=info['kind'], info={k: v for k, v in info.items() if v not in (None, {}, '')},
                          text=texts.get(sid) or O.get('preview') or '')

    acts = {a['action_id']: a for a in live.get('actions', [])}
    for a in off.get('actions', []):
        acts.setdefault(a['action_id'], a)
    edges = live.get('edges') or off.get('edges') or []
    if actions:
        for e in edges:
            aid, sid = e['action_id'], e['state_handle']
            if sid not in nodes:
                continue
            if aid not in nodes:
                a = acts.get(aid, {})
                dur = a.get('dur_s')
                if dur is None and a.get('end_ns') and a.get('start_ns'):
                    dur = (a['end_ns'] - a['start_ns']) / 1e9
                nodes[aid] = dict(id=aid, t='a', label=a.get('op') or aid, taxonomy_state='action', ext=False, bytes=0,
                                  kind=a.get('op'), text='',
                                  info={k: v for k, v in {'op': a.get('op'), 'agent': a.get('agent_id'),
                                                          'task': a.get('task_id'), 'status': a.get('status'),
                                                          'duration s': None if dur is None else round(dur, 4),
                                                          'pid': a.get('pid')}.items() if v is not None})
            links.append(dict(s=aid, t=sid, k=e['access'], g='access', p=e.get('access_pattern')))
    for r in live.get('relations') or off.get('relations') or []:
        if r['source_state'] in nodes and r['target_state'] in nodes:
            links.append(dict(s=r['source_state'], t=r['target_state'], k=r['relation_type'], g='relation'))
    return dict(run=run.name, nodes=list(nodes.values()), links=links)


def render(data):
    return HTML.replace('/*DATA*/null', json.dumps(data, ensure_ascii=False).replace('</', '<\\/')) \
               .replace('{{RUN}}', data['run'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--no-actions', action='store_true')
    a = ap.parse_args()
    data = build(a.run, actions=not a.no_actions)
    out = a.out or a.run / 'state_graph_view.html'
    out.write_text(render(data), encoding='utf-8')
    ns = sum(n['t'] == 's' for n in data['nodes'])
    print(f'{ns} states, {len(data["nodes"]) - ns} actions, {len(data["links"])} links -> {out}')


HTML = r'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>State graph · {{RUN}}</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
.viz-root{color-scheme:dark;--surface-1:#1e1e1e;--surface-2:#262626;--border:#3a3a3a;
 --text-primary:#efefef;--text-secondary:#9c9c9c;--muted:#5c5c5c;
 --c-Semantic:#338ced;--c-Episodic:#e76624;--c-Procedural:#00a888;--c-Execution:#d28e05;--c-Persona:#e24d8b;
 --c-composite:#8a8a8a;--c-unlabeled:#5c5c5c;--c-action:#b0b0b0}
html,body{margin:0;height:100%;background:#1e1e1e;font:13px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif}
.viz-root{position:fixed;inset:0;background:var(--surface-1);color:var(--text-primary)}
canvas{position:absolute;inset:0;width:100%;height:100%;cursor:grab}
canvas.drag{cursor:grabbing}
.bar{position:absolute;left:12px;top:12px;display:flex;gap:8px;align-items:center;flex-wrap:wrap;max-width:calc(100% - 400px)}
.bar input[type=search]{background:var(--surface-2);border:1px solid var(--border);color:var(--text-primary);border-radius:6px;padding:5px 8px;width:220px}
.chip{display:inline-flex;gap:6px;align-items:center;background:var(--surface-2);border:1px solid var(--border);border-radius:999px;padding:3px 10px;cursor:pointer;user-select:none;color:var(--text-primary)}
.chip.off{opacity:.35}
.dot{width:9px;height:9px;border-radius:50%}
.dot.ring{background:transparent!important;border:2px solid var(--text-secondary);width:6px;height:6px}
.title{position:absolute;left:12px;bottom:10px;color:var(--text-secondary)}
.panel{position:absolute;right:12px;top:12px;bottom:12px;width:360px;background:var(--surface-2);border:1px solid var(--border);border-radius:8px;padding:12px 14px;overflow:auto;display:none}
.panel h2{font-size:14px;margin:0 0 4px;word-break:break-all}
.panel .sub{color:var(--text-secondary);margin-bottom:10px}
.panel table{border-collapse:collapse;width:100%}
.panel table{table-layout:fixed}
.panel td{padding:2px 0;vertical-align:top;word-break:break-word;overflow-wrap:anywhere}
.panel td:first-child{color:var(--text-secondary);padding-right:10px;width:44%}
.panel pre{white-space:pre-wrap;word-break:break-word;background:#1b1b1b;border-radius:6px;padding:8px;color:#d0d0d0;font-size:12px}
.panel .x{float:right;cursor:pointer;color:var(--text-secondary)}
.panel .nb{cursor:pointer;color:var(--text-primary);text-decoration:underline dotted}
.tip{position:absolute;pointer-events:none;background:var(--surface-2);border:1px solid var(--border);border-radius:6px;padding:4px 8px;display:none;max-width:420px;word-break:break-all}
.tip .k{color:var(--text-secondary)}
</style></head>
<body><div class="viz-root">
<canvas id="c"></canvas>
<div class="bar">
 <input id="q" type="search" placeholder="Search states / actions…">
 <span id="legend"></span>
 <span class="chip" id="tAct">actions</span>
 <span class="chip" id="tLbl">labels</span>
 <span class="chip" id="tTab">table</span>
 <span class="chip" id="tFit">fit</span>
</div>
<div class="title" id="ttl"></div>
<div class="panel" id="panel"></div>
<div class="tip" id="tip"></div>
</div>
<script>
const DATA=/*DATA*/null;
const TAXONOMY_STATES=['Semantic','Episodic','Procedural','Execution','Persona','composite','unlabeled'];
const css=getComputedStyle(document.querySelector('.viz-root'));
const COL={};for(const c of TAXONOMY_STATES.concat(['action']))COL[c]=css.getPropertyValue('--c-'+c).trim();
const REL_COL={CONTAINS:'#9887ef',EXTRACTED_FROM:'#00a888',SPLIT_OF:'#338ced',COPY_OF:'#338ced',SUMMARY_OF:'#e24d8b'};
const ACC_COL={CREATE:'#0aac23',READ:'#7a7a7a',UPDATE:'#d28e05',DELETE:'#eb6263'};
const cv=document.getElementById('c'),ctx=cv.getContext('2d'),tip=document.getElementById('tip'),panel=document.getElementById('panel');
const N=DATA.nodes,byId=new Map(N.map(n=>[n.id,n]));
const L=DATA.links.filter(l=>byId.has(l.s)&&byId.has(l.t)).map(l=>({...l,a:byId.get(l.s),b:byId.get(l.t)}));
const nbr=new Map(N.map(n=>[n,new Set()]));for(const l of L){nbr.get(l.a).add(l.b);nbr.get(l.b).add(l.a)}
let showAct=true,showLbl=true;const clsOn=new Set(TAXONOMY_STATES);
// sizes
for(const n of N){n.r=n.t==='a'?2.6:Math.max(4,Math.min(16,2+Math.sqrt(n.bytes||0)/9));
 const a=Math.random()*6.283,d=Math.random()*300;n.x=Math.cos(a)*d;n.y=Math.sin(a)*d;n.vx=n.vy=0}
// legend
const counts={};for(const n of N)if(n.t==='s')counts[n.taxonomy_state]=(counts[n.taxonomy_state]||0)+1;
const leg=document.getElementById('legend');
for(const c of TAXONOMY_STATES){if(!counts[c])continue;const s=document.createElement('span');s.className='chip';
 s.innerHTML=`<span class="dot" style="background:${COL[c]}"></span>${c} <span style="color:var(--text-secondary)">${counts[c]}</span>`;
 s.onclick=()=>{clsOn.has(c)?clsOn.delete(c):clsOn.add(c);s.classList.toggle('off');heat()};leg.appendChild(s)}
{const s=document.createElement('span');s.className='chip';s.style.cursor='default';
 s.innerHTML='<span class="dot ring"></span>external (environment)';leg.appendChild(s)}
const ns=N.filter(n=>n.t==='s').length;
document.getElementById('ttl').textContent=`${DATA.run} · ${ns} states · ${N.length-ns} actions · ${L.length} links · size = bytes · drag, scroll to zoom, click a node`;
const vis=n=>n.t==='a'?showAct:clsOn.has(n.taxonomy_state);
// view
let W,H,dpr,k=1,ox=0,oy=0;
function resize(){dpr=devicePixelRatio||1;W=cv.clientWidth;H=cv.clientHeight;cv.width=W*dpr;cv.height=H*dpr;if(!ox&&!oy){ox=W/2;oy=H/2}draw()}
addEventListener('resize',resize);
// force simulation: grid-hashed repulsion, springs, gravity
let alpha=1;
function tick(){
 const act=N.filter(vis),cell=90,grid=new Map();
 for(const n of act){const key=((n.x/cell)|0)+','+((n.y/cell)|0);(grid.get(key)||grid.set(key,[]).get(key)).push(n)}
 for(const n of act){const gx=(n.x/cell)|0,gy=(n.y/cell)|0;
  for(let i=-2;i<=2;i++)for(let j=-2;j<=2;j++){const g=grid.get((gx+i)+','+(gy+j));if(!g)continue;
   for(const m of g){if(m===n)continue;let dx=n.x-m.x,dy=n.y-m.y,d2=dx*dx+dy*dy+.01;if(d2>32400)continue;
    const f=(n.t==='a'?260:700)*alpha/d2;n.vx+=dx*f;n.vy+=dy*f}}}
 for(const l of L){if(!vis(l.a)||!vis(l.b))continue;const dx=l.b.x-l.a.x,dy=l.b.y-l.a.y,d=Math.sqrt(dx*dx+dy*dy)+.01;
  const rest=l.g==='relation'?40:28,f=(d-rest)/d*.06*alpha;l.a.vx+=dx*f;l.a.vy+=dy*f;l.b.vx-=dx*f;l.b.vy-=dy*f}
 for(const n of act){n.vx-=n.x*.0025*alpha;n.vy-=n.y*.0025*alpha;
  if(n!==dragN){n.x+=n.vx;n.y+=n.vy}n.vx*=.55;n.vy*=.55}
 alpha=Math.max(alpha*.985,.02)}
// draw
let hov=null,sel=null,query='';
function lit(n){const f=sel||hov;if(!f)return null;return n===f||nbr.get(f).has(n)}
function match(n){return query&&(n.id.toLowerCase().includes(query)||(n.kind||'').toLowerCase().includes(query)||(n.text||'').toLowerCase().includes(query))}
function draw(){
 ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle='#1e1e1e';ctx.fillRect(0,0,W,H);
 ctx.setTransform(dpr*k,0,0,dpr*k,dpr*ox,dpr*oy);
 const f=sel||hov;
 for(const l of L){if(!vis(l.a)||!vis(l.b))continue;
  const on=f&&(l.a===f||l.b===f);ctx.globalAlpha=f?(on?.95:.05):(l.g==='relation'?.55:.18);
  ctx.strokeStyle=l.g==='relation'?(REL_COL[l.k]||'#9887ef'):(on?ACC_COL[l.k]||'#888':'#8a8a8a');
  ctx.lineWidth=(on?1.6:(l.g==='relation'?1:.6))/Math.sqrt(k);ctx.beginPath();ctx.moveTo(l.a.x,l.a.y);ctx.lineTo(l.b.x,l.b.y);ctx.stroke();
  if(on&&l.g==='relation'){const ang=Math.atan2(l.b.y-l.a.y,l.b.x-l.a.x),tx=l.b.x-Math.cos(ang)*(l.b.r+2),ty=l.b.y-Math.sin(ang)*(l.b.r+2),s=6/Math.sqrt(k);
   ctx.fillStyle=ctx.strokeStyle;ctx.beginPath();ctx.moveTo(tx,ty);ctx.lineTo(tx-s*Math.cos(ang-.4),ty-s*Math.sin(ang-.4));ctx.lineTo(tx-s*Math.cos(ang+.4),ty-s*Math.sin(ang+.4));ctx.fill()}}
 for(const n of N){if(!vis(n))continue;const li=lit(n),m=match(n);
  ctx.globalAlpha=query?(m?1:.12):(li===false?.12:1);
  const c=COL[n.taxonomy_state]||COL.unlabeled;ctx.beginPath();ctx.arc(n.x,n.y,n.r,0,6.283);
  if(n.ext){ctx.fillStyle='#1e1e1e';ctx.fill();ctx.lineWidth=2.4;ctx.strokeStyle=c;ctx.stroke()}
  else{ctx.fillStyle=c;ctx.fill();ctx.lineWidth=1.5/k;ctx.strokeStyle='#1e1e1e';ctx.stroke()}
  if(n===f||m){ctx.lineWidth=2/k;ctx.strokeStyle='#efefef';ctx.beginPath();ctx.arc(n.x,n.y,n.r+3/k,0,6.283);ctx.stroke()}}
 if(showLbl){ctx.font=`${11/k}px system-ui,sans-serif`;ctx.textAlign='center';
  for(const n of N){if(!vis(n))continue;const li=lit(n);
   const show=li===true||match(n)||(n.t==='s'&&k>1.4&&(!f))||(n.t==='a'&&k>3&&!f);if(!show)continue;
   ctx.globalAlpha=li===true||match(n)?1:Math.min(1,(k-1.4)*1.5);ctx.fillStyle=n.t==='a'?'#9c9c9c':'#d6d6d6';
   ctx.fillText(n.label,n.x,n.y+n.r+12/k)}}
 ctx.globalAlpha=1}
function loop(){if(alpha>.021||dragN)tick();draw();requestAnimationFrame(loop)}
function heat(){alpha=Math.max(alpha,.3)}
// interaction
const toW=(x,y)=>[(x-ox)/k,(y-oy)/k];
function pick(x,y){const[wx,wy]=toW(x,y);let best=null,bd=1e9;
 for(const n of N){if(!vis(n))continue;const d=Math.hypot(n.x-wx,n.y-wy);if(d<n.r+5/k&&d<bd){bd=d;best=n}}return best}
let dragN=null,pan=null,moved=false;
cv.onmousedown=e=>{moved=false;const n=pick(e.offsetX,e.offsetY);if(n){dragN=n;heat()}else pan=[e.offsetX-ox,e.offsetY-oy];cv.classList.add('drag')};
addEventListener('mouseup',e=>{if(!moved&&e.target===cv){const n=pick(e.offsetX,e.offsetY);sel=n;show(n)}dragN=null;pan=null;cv.classList.remove('drag')});
cv.onmousemove=e=>{moved=true;if(dragN){const[wx,wy]=toW(e.offsetX,e.offsetY);dragN.x=wx;dragN.y=wy;dragN.vx=dragN.vy=0;alpha=Math.max(alpha,.15)}
 else if(pan){ox=e.offsetX-pan[0];oy=e.offsetY-pan[1]}
 else{hov=pick(e.offsetX,e.offsetY);if(hov){tip.style.display='block';tip.style.left=(e.offsetX+14)+'px';tip.style.top=(e.offsetY+10)+'px';
  tip.innerHTML=`<b>${esc(hov.t==='a'?hov.label:hov.id)}</b><br><span class="k">${esc(hov.t==='a'?'action '+hov.id:(hov.kind+' · '+hov.taxonomy_state+(hov.ext?' · external':'')+' · '+(hov.bytes||0)+' B'))}</span>`}else tip.style.display='none'}};
cv.onmouseleave=()=>{hov=null;tip.style.display='none'};
cv.onwheel=e=>{e.preventDefault();const z=Math.exp(-e.deltaY*.0015),nk=Math.min(12,Math.max(.1,k*z));
 ox=e.offsetX-(e.offsetX-ox)*nk/k;oy=e.offsetY-(e.offsetY-oy)*nk/k;k=nk};
document.getElementById('q').oninput=e=>{query=e.target.value.trim().toLowerCase()};
const tA=document.getElementById('tAct'),tL=document.getElementById('tLbl');
tA.onclick=()=>{showAct=!showAct;tA.classList.toggle('off',!showAct);heat()};
tL.onclick=()=>{showLbl=!showLbl;tL.classList.toggle('off',!showLbl)};
document.getElementById('tTab').onclick=table;
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function fmt(v){return typeof v==='object'?esc(JSON.stringify(v)):esc(v)}
function show(n){if(!n){panel.style.display='none';return}
 const ins=L.filter(l=>l.b===n),outs=L.filter(l=>l.a===n);
 const row=(l,o)=>`<tr><td>${esc(l.k)}</td><td><span class="nb" data-id="${esc(o.id)}">${esc(o.t==='a'?o.label:o.id)}</span></td></tr>`;
 panel.innerHTML=`<span class="x" onclick="sel=null;show(null)">✕</span><h2>${esc(n.t==='a'?n.label:n.id)}</h2>
 <div class="sub">${n.t==='a'?'action '+esc(n.id):esc(n.kind)+' · <span style="color:'+COL[n.taxonomy_state]+'">●</span> '+esc(n.taxonomy_state)+(n.ext?' · external':'')}</div>
 <table>${Object.entries(n.info).map(([a,b])=>`<tr><td>${esc(a)}</td><td>${fmt(b)}</td></tr>`).join('')}</table>
 ${n.text?`<h3 style="font-size:12px;color:var(--text-secondary);margin:12px 0 4px">content</h3><pre>${esc(n.text)}</pre>`:''}
 ${ins.length?`<h3 style="font-size:12px;color:var(--text-secondary);margin:12px 0 4px">in (${ins.length})</h3><table>${ins.slice(0,80).map(l=>row(l,l.a)).join('')}</table>`:''}
 ${outs.length?`<h3 style="font-size:12px;color:var(--text-secondary);margin:12px 0 4px">out (${outs.length})</h3><table>${outs.slice(0,80).map(l=>row(l,l.b)).join('')}</table>`:''}`;
 panel.style.display='block';
 panel.querySelectorAll('.nb').forEach(el=>el.onclick=()=>{const m=byId.get(el.dataset.id);sel=m;show(m);ox=W/2-m.x*k;oy=H/2-m.y*k})}
function table(){const rows=N.filter(n=>n.t==='s').sort((a,b)=>a.kind<b.kind?-1:1);
 const cols=['kind','taxonomy state','location','bytes','lifetime s','reads same task / later tasks','hint: expected reuse','observed: discardable','observed: reconstructability','observed: criticality'];
 panel.innerHTML=`<span class="x" onclick="show(null)">✕</span><h2>States (${rows.length})</h2><div style="overflow:auto"><table style="font-size:11px"><tr>${['state'].concat(cols).map(c=>`<td style="color:var(--text-secondary)">${c}</td>`).join('')}</tr>
 ${rows.map(n=>`<tr><td><span class="nb" data-id="${esc(n.id)}">${esc(n.label)}</span></td>${cols.map(c=>`<td>${fmt(n.info[c]??'')}</td>`).join('')}</tr>`).join('')}</table></div>`;
 panel.style.width='760px';panel.style.display='block';
 panel.querySelectorAll('.nb').forEach(el=>el.onclick=()=>{panel.style.width='360px';const m=byId.get(el.dataset.id);sel=m;show(m);ox=W/2-m.x*k;oy=H/2-m.y*k})}
const _show=show;show=function(n){panel.style.width='360px';_show(n)};
function fit(){const v=N.filter(vis);if(!v.length)return;let x0=1e9,y0=1e9,x1=-1e9,y1=-1e9;
 for(const n of v){x0=Math.min(x0,n.x);y0=Math.min(y0,n.y);x1=Math.max(x1,n.x);y1=Math.max(y1,n.y)}
 const pw=W-(panel.style.display==='block'?380:0);
 k=Math.min(4,Math.max(.1,Math.min(pw/(x1-x0+80),(H-90)/(y1-y0+80))));ox=pw/2-(x0+x1)/2*k;oy=(H+40)/2-(y0+y1)/2*k}
document.getElementById('tFit').onclick=fit;
for(let i=0;i<300;i++)tick();alpha=.2;
resize();fit();
{const m=/sel=([^&]+)/.exec(location.hash);if(m){const n=byId.get(decodeURIComponent(m[1]));if(n){sel=n;show(n);fit()}}}
loop();
</script></body></html>
'''

if __name__ == '__main__':
    main()
