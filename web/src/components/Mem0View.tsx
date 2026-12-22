import { useEffect, useMemo, useState } from 'react'
import { Hardware, SiteData, gib } from '../data'
import FlameChart, { Node, Picked } from './FlameChart'
import LineChart from './LineChart'

// Data: analysis/mem0_ops.py (see its docstring): {hardware, ops}, or a bare list of ops in
// files written before 2026-12-22.
interface Hit { id: string; score: number; text: string }
interface Span {
  kind: 'llm' | 'embed' | 'qdrant' | 'sqlite'
  op: string
  start: number
  end: number
  role?: 'extract' | 'update'
  instruction?: string
  input?: string
  output?: string
  hits?: Hit[]
  ids?: string
  ptok?: number
  ctok?: number
  prefill_s?: number
  decode_s?: number
  ttft_s?: number
}
interface Sample {
  t: number
  gpu?: { util: number; mem_util: number; mem_gb: number; power_w: number; sm_mhz: number }
  vllm?: { running: number; waiting: number; kv_pct: number }
  groups?: Record<string, { cpu_pct: number; rss_gb: number; minflt_s: number; majflt_s: number; dram_mbs: number | null }>
}
interface ActionRow { op: string; group: string; n: number; total_s: number; self_s: number; p50_s: number; p90_s: number; max_s: number }
interface Op {
  gpu_index?: number | null
  t1?: number
  wall?: number | null
  tree?: Node[]
  op: string
  actions?: ActionRow[]
  mem0_own_s?: number
  step: number | null
  t0: number
  dur_s: number
  facts: Record<string, number>
  input: string
  changes: { event: string; memory: string; previous: string | null }[]
  spans: Span[]
  series: Sample[]
}

/** Consecutive steps that belong together: per new fact an embedding and a vector search;
 *  per memory change a vector-store write and its history row. */
interface Phase { label: string; kind: string; start: number; end: number; spans: Span[] }
function phases(spans: Span[]): Phase[] {
  const out: Phase[] = []
  for (const s of spans) {
    let label: string, kind: string
    if (s.kind === 'llm') { label = s.role === 'extract' ? 'Fact extraction (LLM)' : 'Memory update decision (LLM)'; kind = s.role ?? 'llm' }
    else if (s.op === 'mem0.embed' || s.op === 'embedding.local' || s.op === 'qdrant.search') { label = 'Look up similar memories (embed + vector search)'; kind = 'lookup' }
    else { label = 'Apply changes (vector store + history)'; kind = 'apply' }
    const last = out[out.length - 1]
    if (last && last.kind === kind && kind !== 'extract' && kind !== 'update') { last.spans.push(s); last.end = s.end }
    else out.push({ label, kind, start: s.start, end: s.end, spans: [s] })
  }
  return out
}
const COLOR: Record<string, string> = { extract: '#2f6fde', update: '#8b5cf6', lookup: '#0e9f6e', apply: '#d97706', llm: '#2f6fde' }
const f1 = (x: number) => (x >= 10 ? x.toFixed(1) : x >= 0.1 ? x.toFixed(2) : (x * 1000).toFixed(0) + ' ms')
const secs = (x: number) => (x >= 0.1 ? `${f1(x)} s` : f1(x))

function Timeline({ op, ph }: { op: Op; ph: Phase[] }) {
  const W = 1000, D = Math.max(op.dur_s, 0.001)
  return (
    <svg viewBox={`0 0 ${W} 34`} className="timeline" preserveAspectRatio="none" role="img" aria-label="phases over time">
      {ph.map((p, i) => (
        <rect key={i} x={(p.start / D) * W} y={4} width={Math.max(1.5, ((p.end - p.start) / D) * W)} height={26}
          fill={COLOR[p.kind]}><title>{`${p.label}: ${secs(p.end - p.start)}`}</title></rect>
      ))}
    </svg>
  )
}

function Chart({ op, title, unit, yMax, cap, capLabel, lines }: { op: Op; title: string; unit: string; yMax?: number; cap?: number | null; capLabel?: string;
  lines: { name: string; color: string; get: (s: Sample) => number | null | undefined }[] }) {
  const s = op.series
  if (!s.length || lines.every((l) => s.every((p) => l.get(p) == null))) return null
  return <LineChart title={title} unit={unit} yMax={yMax} cap={cap} capLabel={capLabel} t={s.map((p) => p.t)} band={[0, op.dur_s]}
    lines={lines.map((l) => ({ name: l.name, color: l.color, values: s.map(l.get) }))} />
}

function SpanDetail({ s }: { s: Span }) {
  return (
    <div className="detail">
      {s.kind === 'llm' && (
        <div className="muted">{s.ptok} prompt tok → {s.ctok} output tok · prefill {secs(s.prefill_s ?? 0)} · decode {secs(s.decode_s ?? 0)}
          {s.decode_s ? ` (${((s.ctok ?? 0) / s.decode_s).toFixed(0)} tok/s)` : ''}</div>
      )}
      {s.instruction && <><h5>Instruction</h5><pre>{s.instruction}</pre></>}
      {s.input && <><h5>{s.kind === 'qdrant' && s.op === 'qdrant.search' ? 'Query' : 'Input'}</h5><pre>{s.input}</pre></>}
      {s.hits && s.hits.length > 0 && (<><h5>Similar memories found</h5>
        <table><tbody>{s.hits.map((h) => <tr key={h.id}><td>{h.score.toFixed(2)}</td><td>{h.text}</td></tr>)}</tbody></table></>)}
      {s.ids && <><h5>Memory id</h5><pre>{s.ids}</pre></>}
      {s.output && <><h5>Output</h5><pre>{s.output}</pre></>}
    </div>
  )
}

function PickedDetail({ p }: { p: Picked | null }) {
  if (!p) return <p className="muted pickhint">Click a bar to see what that step received and produced.</p>
  const n = p.node, part = p.part
  if (part) return (
    <div className="picked">
      <h4>{part.name.split(':')[0]} <span className="muted">{secs(part.end - part.start)} · {f1(part.start)} → {f1(part.end)} s{part.est ? ' · estimated' : ''}</span></h4>
      {part.event && <div><span className={`ev ${String(part.event).toLowerCase()}`}>{part.event}</span></div>}
      {part.old && <div className="prev">{part.old}</div>}
      {part.text && <pre>{part.text}</pre>}
      {part.kind === 'decode' && <p className="muted">Output generated token by token by the LLM server; the bars below it are the parts of that output.</p>}
      {part.kind === 'prefill' && <p className="muted">The LLM server reading the prompt before producing the first token.</p>}
      {part.kind === 'queue' && <p className="muted">The request waiting in the LLM server's queue.</p>}
    </div>
  )
  return (
    <div className="picked">
      <h4>{n.op} <span className="muted">{n.group} · {secs(n.end - n.start)} · {f1(n.start)} → {f1(n.end)} s</span></h4>
      <SpanDetail s={{ kind: n.op.startsWith('LLM') ? 'llm' : n.op.startsWith('qdrant') ? 'qdrant' : 'embed', op: n.op, start: n.start, end: n.end,
        instruction: n.instruction, input: n.input, output: n.output, hits: n.hits, ids: n.ids }} />
    </div>
  )
}

function RunSummary({ ops }: { ops: Op[] }) {
  const adds = ops.filter((o) => o.op === 'mem0.add')
  const total = adds.reduce((a, o) => a + o.dur_s, 0)
  const agg = new Map<string, number>()
  for (const o of adds) for (const r of o.actions ?? []) agg.set(r.op, (agg.get(r.op) ?? 0) + r.self_s)
  const rows = [...agg].sort((a, b) => b[1] - a[1])
  if (!rows.length) return null
  return (
    <details className="runsum" open>
      <summary>Whole run: {adds.length} memory updates, {secs(total)} — where the time went (own time)</summary>
      <table className="acts"><tbody>{rows.map(([op, s]) => (
        <tr key={op}><td>{op}</td><td>{secs(s)}</td><td>{((100 * s) / (total || 1)).toFixed(2)}%</td>
          <td><span className="bar" style={{ width: `${Math.max(1, (100 * s) / (total || 1))}%` }} /></td></tr>
      ))}</tbody></table>
    </details>
  )
}

export default function Mem0View({ site, path }: { site: SiteData; path: string }) {
  const [ops, setOps] = useState<Op[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [hw, setHw] = useState<Hardware | null>(null)
  const [sel, setSel] = useState(0)
  const [open, setOpen] = useState<string | null>(null)
  const [picked, setPicked] = useState<Picked | null>(null)
  useEffect(() => {
    site.text(path).then((t) => {
      const j = JSON.parse(t)
      if (Array.isArray(j)) setOps(j)
      else { setOps(j.ops ?? []); setHw(j.hardware ?? null) }
    }).catch((e) => setError(String(e.message ?? e)))
  }, [site, path])
  const op = ops?.[sel]
  const ph = useMemo(() => (op ? phases(op.spans) : []), [op])
  if (error) return <p className="empty">Could not load Mem0 operations: {error}</p>
  if (!ops) return <p className="empty">Decrypting…</p>
  if (!op) return <p className="empty">No Mem0 operations in this run.</p>
  const factStr = (f: Record<string, number>) => Object.entries(f).map(([k, v]) => `${v} ${k}`).join(', ') || '—'
  // capacities of the GPU that serves the LLM, the job's cores and memory, the LLM server's KV cache
  const gpu = hw?.gpus.find((g) => g.index === op.gpu_index) ?? hw?.gpus[0]
  const GB = 2 ** 30
  const gpuMemGb = gpu?.mem_total ? gpu.mem_total / GB : null
  const llm = hw?.servers?.llm
  const cores = hw?.cpu.job_cores
  const memLimitGb = hw?.memory.cgroup_limit ? hw.memory.cgroup_limit / GB : null
  const memNote = hw ? [hw.memory.cgroup_limit ? `job limit ${gib(hw.memory.cgroup_limit)}` : '', hw.memory.node_total ? `node ${gib(hw.memory.node_total)}` : ''].filter(Boolean).join(', ') : ''
  return (
    <div className="mem0">
      <aside>
        {ops.map((o, i) => (
          <button key={i} className={i === sel ? 'sel' : ''} onClick={() => { setSel(i); setOpen(null); setPicked(null) }}>
            <b>{o.op === 'mem0.add' ? 'add' : 'search'}</b> step {o.step ?? '?'} · {secs(o.dur_s)}
            <span className="muted">+{o.t0.toFixed(1)} → +{(o.t1 ?? o.t0 + o.dur_s).toFixed(1)} s{o.op === 'mem0.add' ? ` · ${factStr(o.facts)}` : ''}</span>
          </button>
        ))}
      </aside>
      <section className="opmain">
        <RunSummary ops={ops} />
        <h2>{op.op} · step {op.step ?? '?'} · {secs(op.dur_s)} <span className="muted">+{op.t0.toFixed(1)} → +{(op.t1 ?? op.t0 + op.dur_s).toFixed(1)} s in the run{op.wall ? ` (${new Date(op.wall / 1e6).toTimeString().slice(0, 8)} → ${new Date(op.wall / 1e6 + op.dur_s * 1000).toTimeString().slice(0, 8)})` : ''}</span></h2>
        {op.tree?.length ? (<>
          <FlameChart key={sel} nodes={op.tree} total={op.dur_s} picked={picked} onPick={setPicked} />
          <PickedDetail p={picked} />
        </>) : <Timeline op={op} ph={ph} />}
        <div className="legend">{[['extract', 'fact extraction'], ['lookup', 'look up similar memories'], ['update', 'update decision'], ['apply', 'apply changes']]
          .map(([k, l]) => <span key={k} className="key"><i style={{ background: COLOR[k] }} />{l}</span>)}</div>

        <h3>What Mem0 did</h3>
        <table className="phases"><tbody>
          {ph.map((p, i) => {
            const id = `${sel}-${i}`
            const n = p.kind === 'lookup' ? p.spans.filter((s) => s.op === 'qdrant.search').length
              : p.kind === 'apply' ? p.spans.filter((s) => s.op.startsWith('qdrant.')).length : 0
            return [
              <tr key={id} className="prow" onClick={() => setOpen(open === id ? null : id)}>
                <td><i className="dot" style={{ background: COLOR[p.kind] }} /></td>
                <td>{f1(p.start)} → {f1(p.end)} s</td>
                <td className="num">{secs(p.end - p.start)}</td>
                <td>{p.label}{n ? ` × ${n}` : ''}</td>
                <td className="muted">{open === id ? '▾' : '▸'}</td>
              </tr>,
              open === id && (
                <tr key={id + 'd'}><td colSpan={5}>
                  {p.spans.length === 1 ? <SpanDetail s={p.spans[0]} /> : p.spans.map((s, j) => (
                    <div key={j} className="sub"><div className="muted">{f1(s.start)} s · {s.op} · {secs(s.end - s.start)}</div><SpanDetail s={s} /></div>
                  ))}
                </td></tr>
              ),
            ]
          })}
        </tbody></table>

        {op.actions && op.actions.length > 0 && (<>
          <h3>Every action during this operation <span className="muted">(all processes; own = minus its sub-actions)</span></h3>
          <p className="own">Mem0's own code (outside LLM, embedding, vector store and history calls): <b>{secs(op.mem0_own_s ?? 0)}</b>
            <span className="muted"> of {secs(op.dur_s)} ({((100 * (op.mem0_own_s ?? 0)) / (op.dur_s || 1)).toFixed(2)}%)</span></p>
          <table className="acts"><thead><tr><th>operation</th><th>process</th><th>n</th><th>total</th><th>own</th><th>p50</th><th>p90</th><th>max</th><th>share</th></tr></thead>
            <tbody>{op.actions.map((r) => (
              <tr key={r.op + r.group}><td>{r.op}</td><td>{r.group}</td><td>{r.n}</td><td>{secs(r.total_s)}</td><td>{secs(r.self_s)}</td>
                <td>{secs(r.p50_s)}</td><td>{secs(r.p90_s)}</td><td>{secs(r.max_s)}</td>
                <td><span className="bar" style={{ width: `${Math.max(1, (100 * r.self_s) / (op.dur_s || 1))}%` }} /></td></tr>
            ))}</tbody></table>
        </>)}

        {op.changes.length > 0 && (<>
          <h3>Memory changes ({factStr(op.facts)})</h3>
          <table className="changes"><tbody>{op.changes.map((c, i) => (
            <tr key={i}><td><span className={`ev ${c.event?.toLowerCase()}`}>{c.event}</span></td>
              <td>{c.previous && <div className="prev">{c.previous}</div>}<div>{c.memory}</div></td></tr>
          ))}</tbody></table>
        </>)}

        <details>
          <summary>Input given to Mem0</summary>
          <pre>{op.input}</pre>
        </details>

        <h3>Machine state during this operation <span className="muted">(1 s samples; x = seconds from the operation start; shaded = the operation; hover for values)</span></h3>
        {hw?.text && <p className="hwline"><b>Hardware:</b> {hw.text}</p>}
        <div className="charts">
          <Chart op={op} title={`LLM GPU utilization${gpu?.name ? ` · ${gpu.name}` : ''}`} unit="%" yMax={100} lines={[
            { name: 'compute (SM busy)', color: '#2f6fde', get: (s) => s.gpu?.util },
            { name: 'memory bandwidth', color: '#0e9f6e', get: (s) => s.gpu?.mem_util }]} />
          <Chart op={op} title="LLM GPU memory used" unit={gpuMemGb ? `GiB of ${gpuMemGb.toFixed(0)} GiB${gpu?.name ? ` (${gpu.name})` : ''}` : 'GiB'}
            cap={gpuMemGb} capLabel={gpuMemGb ? `${gpuMemGb.toFixed(0)} GiB` : undefined} lines={[
            { name: 'all processes', color: '#2f6fde', get: (s) => s.gpu?.mem_gb }]} />
          <Chart op={op} title="vLLM requests running" unit={llm?.max_concurrency && llm.max_model_len ? `requests · ${llm.max_concurrency.toPrecision(3)} full ${llm.max_model_len.toLocaleString()}-token requests fit the KV cache` : 'requests'} lines={[
            { name: 'running', color: '#2f6fde', get: (s) => s.vllm?.running },
            { name: 'waiting', color: '#ef4444', get: (s) => s.vllm?.waiting }]} />
          <Chart op={op} title="vLLM KV cache in use" unit={llm?.kv_cache_tokens ? `% of ${llm.kv_cache_tokens.toLocaleString()} tokens${llm.kv_cache_gib ? ` (${llm.kv_cache_gib.toPrecision(3)} GiB)` : ''}` : '% of capacity'} yMax={100} lines={[
            { name: 'KV cache', color: '#d97706', get: (s) => s.vllm?.kv_pct }]} />
          <Chart op={op} title="CPU · Mem0 server" unit={cores ? `% of one core · the job has ${cores} cores` : '% of one core'} lines={[
            { name: 'Mem0 server', color: '#8b5cf6', get: (s) => s.groups?.memory?.cpu_pct }]} />
          <Chart op={op} title="CPU · vLLM and embedding server" unit={cores ? `% of one core · the job has ${cores} cores` : '% of one core'} lines={[
            { name: 'vLLM', color: '#2f6fde', get: (s) => s.groups?.llm?.cpu_pct },
            { name: 'embedding server', color: '#0e9f6e', get: (s) => s.groups?.embed?.cpu_pct }]} />
          <Chart op={op} title="Host memory (RSS) · Mem0 server" unit={memNote ? `GiB · ${memNote}` : 'GiB'} cap={memLimitGb} capLabel={memLimitGb ? `${memLimitGb.toFixed(0)} GiB job limit` : undefined} lines={[
            { name: 'Mem0 server', color: '#8b5cf6', get: (s) => s.groups?.memory?.rss_gb }]} />
          <Chart op={op} title="Host memory (RSS) · vLLM" unit={memNote ? `GiB · ${memNote}` : 'GiB'} cap={memLimitGb} capLabel={memLimitGb ? `${memLimitGb.toFixed(0)} GiB job limit` : undefined} lines={[
            { name: 'vLLM', color: '#2f6fde', get: (s) => s.groups?.llm?.rss_gb }]} />
          <Chart op={op} title="DRAM traffic estimate · Mem0 server" unit="MB/s" lines={[
            { name: 'Mem0 server', color: '#8b5cf6', get: (s) => s.groups?.memory?.dram_mbs }]} />
          <Chart op={op} title="DRAM traffic estimate · vLLM" unit="MB/s" lines={[
            { name: 'vLLM', color: '#2f6fde', get: (s) => s.groups?.llm?.dram_mbs }]} />
          <Chart op={op} title="Page faults · Mem0 server" unit="per s" lines={[
            { name: 'minor', color: '#8b5cf6', get: (s) => s.groups?.memory?.minflt_s },
            { name: 'major', color: '#ef4444', get: (s) => s.groups?.memory?.majflt_s }]} />
        </div>
      </section>
    </div>
  )
}
