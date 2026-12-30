import { useMemo, useRef, useState, PointerEvent, WheelEvent } from 'react'

// Every action of one Mem0 operation on a time axis (one row per call depth), with the
// inside of each LLM call below it: vLLM queue / prefill / decode and the output's parts.
export interface Part { name: string; kind: string; start: number; end: number; est?: boolean; text?: string; event?: string; old?: string | null }
export interface Node {
  id: string; op: string; group: string; depth: number; start: number; end: number
  instruction?: string; input?: string; output?: string; hits?: { id: string; score: number; text: string }[]; ids?: string
  parts?: Part[]
}
export type Picked = { node: Node; part?: Part }

const COLORS: Record<string, string> = {
  'mem0.add': '#64748b', 'mem0._add_to_vector_store': '#94a3b8', 'mem0.search': '#64748b',
  'LLM.chat.completions.create': '#2f6fde', 'mem0.embed': '#0e9f6e', 'embedding.http': '#34d399', 'embedding.local': '#0e9f6e', 'embedding.openai': '#34d399',
  'qdrant.search': '#d97706', 'qdrant.insert': '#f59e0b', 'qdrant.update': '#f59e0b', 'qdrant.get': '#fbbf24',
  'mem0.sqlite.add_history': '#a855f7',
  queue: '#ef4444', prefill: '#0ea5e9', decode: '#2563eb',
  item_fact: '#16a34a', item_add: '#16a34a', item_update: '#8b5cf6', item_delete: '#dc2626', item_none: '#9ca3af',
}
const color = (k: string) => COLORS[k] ?? '#6b7280'
const ROW = 22
const fmt = (s: number) => (s >= 1 ? `${s.toFixed(s >= 10 ? 1 : 2)} s` : s >= 0.001 ? `${(s * 1000).toFixed(1)} ms` : `${(s * 1e6).toFixed(0)} µs`)

export default function FlameChart({ nodes, total, onPick, picked }: {
  nodes: Node[]; total: number; onPick: (p: Picked) => void; picked: Picked | null
}) {
  const [view, setView] = useState<[number, number]>([0, total])
  const box = useRef<HTMLDivElement>(null)
  const drag = useRef<{ x: number; v: [number, number] } | null>(null)
  const maxDepth = Math.max(0, ...nodes.map((n) => n.depth))
  const llms = nodes.filter((n) => n.parts?.length)
  const rows = maxDepth + 1 + (llms.length ? 2 : 0)
  const span = view[1] - view[0] || 1
  const pct = (t: number) => ((t - view[0]) / span) * 100

  // axis ticks: a round step giving ~8 ticks
  const ticks = useMemo(() => {
    const raw = span / 8, p = 10 ** Math.floor(Math.log10(raw))
    const step = [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw) ?? raw
    const out: number[] = []
    for (let t = Math.ceil(view[0] / step) * step; t <= view[1]; t += step) out.push(t)
    return out
  }, [view, span])

  function zoomAt(frac: number, factor: number) {
    const c = view[0] + frac * span
    let a = c - (c - view[0]) * factor, b = c + (view[1] - c) * factor
    const min = 0.0002
    if (b - a < min) { a = c - min / 2; b = c + min / 2 }
    setView([Math.max(-0.05 * total, a), Math.min(total * 1.05, b)])
  }
  function onWheel(e: WheelEvent) {
    const r = box.current!.getBoundingClientRect()
    zoomAt((e.clientX - r.left) / r.width, e.deltaY > 0 ? 1.25 : 0.8)
  }
  function onDown(e: PointerEvent) { drag.current = { x: e.clientX, v: view }; (e.target as Element).setPointerCapture?.(e.pointerId) }
  function onMove(e: PointerEvent) {
    if (!drag.current) return
    const r = box.current!.getBoundingClientRect()
    const dt = ((e.clientX - drag.current.x) / r.width) * (drag.current.v[1] - drag.current.v[0])
    setView([drag.current.v[0] - dt, drag.current.v[1] - dt])
  }
  function onUp() { drag.current = null }

  const bar = (key: string, row: number, s: number, e: number, kind: string, label: string, title: string, pick: Picked, est = false) => {
    if (e < view[0] || s > view[1]) return null
    const l = Math.max(0, pct(s)), r = Math.min(100, pct(e))
    const sel = picked && picked.node.id === pick.node.id && picked.part === pick.part
    return (
      <div key={key} className={`fbar${est ? ' est' : ''}${sel ? ' sel' : ''}`} title={title}
        style={{ left: `${l}%`, width: `max(2px, ${r - l}%)`, top: row * ROW, background: color(kind) }}
        onClick={(ev) => { ev.stopPropagation(); onPick(pick) }}>
        <span>{label}</span>
      </div>
    )
  }

  return (
    <div className="flame">
      <div className="ftools">
        <button onClick={() => zoomAt(0.5, 0.5)}>zoom in</button>
        <button onClick={() => zoomAt(0.5, 2)}>zoom out</button>
        <button onClick={() => setView([0, total])}>reset</button>
        <span className="muted">wheel to zoom, drag to move, click a bar for details · showing {fmt(view[0] < 0 ? 0 : view[0])} – {fmt(view[1])}</span>
      </div>
      <div className="fbox" ref={box} onWheel={onWheel} onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp}
        onDoubleClick={() => setView([0, total])} style={{ height: rows * ROW + 22 }}>
        {ticks.map((t) => (
          <div key={t} className="ftick" style={{ left: `${pct(t)}%` }}><span>{fmt(t)}</span></div>
        ))}
        <div className="flayer">
          {nodes.map((n) => bar(n.id, n.depth, n.start, n.end, n.op, `${n.op} ${fmt(n.end - n.start)}`,
            `${n.op} (${n.group})\n${fmt(n.start)} → ${fmt(n.end)}  =  ${fmt(n.end - n.start)}${n.input ? `\n\n${n.input.slice(0, 300)}` : ''}`,
            { node: n }))}
          {llms.flatMap((n) => (n.parts ?? []).map((p, i) => {
            const row = p.kind.startsWith('item_') ? maxDepth + 2 : maxDepth + 1
            return bar(`${n.id}-${i}`, row, p.start, p.end, p.kind, p.name,
              `${p.name}\n${fmt(p.start)} → ${fmt(p.end)}  =  ${fmt(p.end - p.start)}${p.est ? '\n(estimated from the share of the output text)' : ''}`,
              { node: n, part: p }, p.est)
          }))}
        </div>
        {llms.length > 0 && <>
          <div className="flabel" style={{ top: (maxDepth + 1) * ROW }}>vLLM</div>
          <div className="flabel" style={{ top: (maxDepth + 2) * ROW }}>LLM output (est.)</div>
        </>}
      </div>
    </div>
  )
}
