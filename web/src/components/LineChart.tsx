import { useEffect, useRef, useState, PointerEvent } from 'react'

// Time-series chart with labeled axes: y ticks with units and grid lines, x ticks in seconds
// relative to the operation start, the operation interval shaded, and a hover readout of
// every line at the nearest sample. `cap` is the capacity the values are a share of (GPU
// memory total, cores allocated, ...): drawn as a dashed line when it is within reach of the
// data, and the readout gives each value's share of it.
export interface Line { name: string; color: string; values: (number | null | undefined)[] }

function niceTicks(max: number, n = 4) {
  if (!(max > 0)) return [0, 1]
  const raw = max / n, p = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => s >= raw) ?? raw
  const top = Math.ceil(max / step) * step
  const out: number[] = []
  for (let v = 0; v <= top + step / 2; v += step) out.push(+v.toPrecision(6))
  return out
}
const num = (v: number) => (Math.abs(v) >= 1000 ? v.toLocaleString(undefined, { maximumFractionDigits: 0 })
  : Math.abs(v) >= 10 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(1) : v === 0 ? '0' : v.toPrecision(2))

export default function LineChart({ title, unit, t, lines, band, yMax, cap, capLabel, height = 150 }: {
  title: string; unit: string; t: number[]; lines: Line[]; band?: [number, number]; yMax?: number; cap?: number | null; capLabel?: string; height?: number
}) {
  const ref = useRef<HTMLDivElement>(null)
  const [w, setW] = useState(600)
  const [hover, setHover] = useState<number | null>(null)
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const ro = new ResizeObserver(() => setW(el.clientWidth))
    ro.observe(el)
    setW(el.clientWidth)
    return () => ro.disconnect()
  }, [])
  if (!t.length) return null
  const L = 52, R = 10, T = 8, B = 22, H = height
  const vals = lines.flatMap((l) => l.values).filter((v): v is number => v != null)
  const vmax = Math.max(...vals, 0)
  const yticks = niceTicks(yMax ?? (cap != null && cap <= vmax * 2.5 ? Math.max(vmax, cap) : vmax))
  const ytop = yticks[yticks.length - 1] || 1
  const t0 = Math.min(t[0], band?.[0] ?? t[0]), t1 = Math.max(t[t.length - 1], band?.[1] ?? t[t.length - 1])
  const xr = niceTicks(t1 - t0, Math.max(3, Math.floor((w - L - R) / 90)))
  const xstep = xr[1] - xr[0] || 1
  const xticks: number[] = []
  for (let v = Math.ceil(t0 / xstep) * xstep; v <= t1 + 1e-9; v += xstep) xticks.push(+v.toPrecision(6))
  const X = (v: number) => L + ((v - t0) / (t1 - t0 || 1)) * (w - L - R)
  const Y = (v: number) => T + (1 - v / ytop) * (H - T - B)
  function move(e: PointerEvent) {
    const r = ref.current!.getBoundingClientRect()
    const tv = t0 + ((e.clientX - r.left - L) / (w - L - R)) * (t1 - t0)
    let best = 0
    for (let i = 1; i < t.length; i++) if (Math.abs(t[i] - tv) < Math.abs(t[best] - tv)) best = i
    setHover(best)
  }
  return (
    <div className="lchart" ref={ref}>
      <div className="ctitle"><b>{title}</b> <span className="muted">({unit})</span>
        {lines.map((l) => <span key={l.name} className="key"><i style={{ background: l.color }} />{l.name}</span>)}</div>
      <svg width={w} height={H} onPointerMove={move} onPointerLeave={() => setHover(null)}>
        {band && <rect x={X(band[0])} y={T} width={Math.max(0, X(band[1]) - X(band[0]))} height={H - T - B} className="opband" />}
        {yticks.map((v) => (
          <g key={v}>
            <line x1={L} x2={w - R} y1={Y(v)} y2={Y(v)} className="grid" />
            <text x={L - 6} y={Y(v)} className="ylab">{num(v)}</text>
          </g>
        ))}
        {xticks.map((v) => (
          <g key={v}>
            <line x1={X(v)} x2={X(v)} y1={H - B} y2={H - B + 4} className="axis" />
            <text x={X(v)} y={H - 6} className="xlab">{num(v)} s</text>
          </g>
        ))}
        <line x1={L} x2={L} y1={T} y2={H - B} className="axis" />
        <line x1={L} x2={w - R} y1={H - B} y2={H - B} className="axis" />
        {cap != null && cap <= ytop && <>
          <line x1={L} x2={w - R} y1={Y(cap)} y2={Y(cap)} className="cap" />
          <text x={w - R - 4} y={Y(cap) - 3} className="caplab">{capLabel ?? `capacity ${num(cap)} ${unit}`}</text>
        </>}
        {lines.map((l) => {
          const pts = t.map((tv, i) => [tv, l.values[i]] as const).filter((p): p is readonly [number, number] => p[1] != null)
          return <polyline key={l.name} fill="none" stroke={l.color} strokeWidth={1.8} points={pts.map(([a, b]) => `${X(a)},${Y(b)}`).join(' ')} />
        })}
        {hover != null && <>
          <line x1={X(t[hover])} x2={X(t[hover])} y1={T} y2={H - B} className="cross" />
          {lines.map((l) => l.values[hover] != null && <circle key={l.name} cx={X(t[hover])} cy={Y(l.values[hover] as number)} r={3} fill={l.color} />)}
        </>}
      </svg>
      {hover != null && (
        <div className="readout" style={{ left: Math.min(X(t[hover]) + 8, w - 190) }}>
          <div>{num(t[hover])} s</div>
          {lines.map((l) => <div key={l.name}><i style={{ background: l.color }} />{l.name}: <b>{l.values[hover] == null ? '–' : num(l.values[hover] as number)}</b> {unit}{cap != null && l.values[hover] != null && <span className="muted"> · {num((100 * (l.values[hover] as number)) / cap)}% of {capLabel ?? num(cap)}</span>}</div>)}
        </div>
      )}
    </div>
  )
}
