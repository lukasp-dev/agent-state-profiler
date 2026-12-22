import { useEffect, useState } from 'react'
import { Hardware, SiteData, gib } from '../data'

type Row = Record<string, number | null>

// Column groups of analysis/turn_table.py (see its docstring for the definitions).
const GROUPS: { name: string; cols: [string, string, string][] }[] = [
  { name: 'Turn', cols: [['plus', 'start', 'time since the first turn'], ['plus_end', 'end', 'when the turn ended'], ['step', 'step', ''], ['turn', 'turn', ''],
    ['turn_s', 'turn s', 'length of the turn']] },
  { name: 'Agent LLM', cols: [['agent_s', 'agent s', 'agent.generate_action'], ['agent_ptok', 'prompt tok', ''],
    ['agent_ctok', 'output tok', ''], ['agent_prefill_s', 'prefill s', 'vLLM prefill time'],
    ['agent_decode_s', 'decode s', 'vLLM decode time'], ['agent_ttft_s', 'TTFT s', 'time to first token'],
    ['agent_tok_s', 'tok/s', 'output tokens / decode time'], ['agent_cache_pct', 'cache %', 'prompt tokens served from the prefix cache'],
    ['forced', 'forced', 'thinking closed by the think budget']] },
  { name: 'Env / retrieval', cols: [['env_s', 'env s', 'WebShop step / reset'], ['retr_s', 'retrieval s', 'mem0.search']] },
  { name: 'Memory update (Mem0)', cols: [['mem0_s', 'mem0 s', 'mem0.add'], ['mem_llm_s', 'LLM s', "Mem0's own LLM calls"],
    ['mem_llm_calls', 'LLM calls', ''], ['mem_llm_ptok', 'prompt tok', ''], ['mem_llm_ctok', 'output tok', ''],
    ['embed_n', 'embeds', ''], ['embed_s', 'embed s', ''], ['qdrant_s', 'qdrant s', 'vector store calls'],
    ['sqlite_s', 'sqlite s', 'history writes'], ['add', 'add', 'facts added'], ['update', 'upd', 'facts updated'],
    ['delete', 'del', 'facts deleted']] },
  { name: 'Rest', cols: [['other_s', 'other s', 'turn time outside agent, env, retrieval and memory update'],
    ['cpu_s', 'CPU s', 'CPU time of traced threads'], ['states_new', 'new states', ''], ['states_read', 'state reads', ''],
    ['gpu_util', 'GPU %', 'mean utilization of the agent LLM GPU']] },
]
const NO_SUM = new Set(['plus', 'plus_end', 'step', 'turn', 'agent_tok_s', 'agent_cache_pct', 'gpu_util'])

const mmss = (v: number) => { const s = Math.round(v); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}` }
const clock = (ns: number | null | undefined) => (ns ? new Date(ns / 1e6).toTimeString().slice(0, 8) : '')

function fmt(k: string, v: number | null | undefined) {
  if (v == null) return ''
  if (k === 'plus' || k === 'plus_end') return mmss(v)
  if (Number.isInteger(v)) return v.toLocaleString()
  return Math.abs(v) >= 10 ? v.toFixed(0) : Math.abs(v) >= 0.1 ? v.toFixed(1) : v.toFixed(2)
}

export default function TurnsView({ site, path, hw }: { site: SiteData; path: string; hw?: Hardware | null }) {
  const [rows, setRows] = useState<Row[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    site.text(path).then((t) => setRows(JSON.parse(t))).catch((e) => setError(String(e.message ?? e)))
  }, [site, path])
  if (error) return <p className="empty">Could not load the turn table: {error}</p>
  if (!rows) return <p className="empty">Decrypting…</p>
  const cols = GROUPS.flatMap((g) => g.cols)
  const total: Row = {}
  for (const [k] of cols) if (!NO_SUM.has(k)) total[k] = rows.reduce((a, r) => a + (r[k] ?? 0), 0)
  const dec = total.agent_decode_s ?? 0
  total.agent_tok_s = dec ? Math.round((10 * (total.agent_ctok ?? 0)) / dec) / 10 : null
  const max = (k: string) => Math.max(...rows.map((r) => r[k] ?? 0))
  const heat = new Set(['turn_s', 'agent_s', 'mem0_s', 'other_s'])
  return (
    <div className="page turns">
      <p className="note">One row per agent turn; the last turn of a step includes the step's memory update.
        Hover a column name for its definition. Shaded cells: share of the column's largest value.
        {hw?.gpus.length ? <> GPU %: the GPU serving the agent's LLM, {hw.gpus[0].name}{hw.gpus[0].mem_total ? ` with ${gib(hw.gpus[0].mem_total)}` : ''}.</> : null}
        {hw?.cpu.job_cores ? <> CPU s is CPU time of traced threads; the job has {hw.cpu.job_cores} cores.</> : null}</p>
      <div className="scroll">
        <table>
          <thead>
            <tr>{GROUPS.map((g) => <th key={g.name} colSpan={g.cols.length} className="group">{g.name}</th>)}</tr>
            <tr>{cols.map(([k, label, tip]) => <th key={k} title={tip || undefined}>{label}</th>)}</tr>
          </thead>
          <tbody>
            {rows.map((r, i) => {
              const first = i === 0 || rows[i - 1].step !== r.step
              const stepRows = first ? rows.filter((x) => x.step === r.step) : []
              const st = stepRows[0], en = stepRows[stepRows.length - 1]
              return [
                first && (
                  <tr key={`s${i}`} className="steprow">
                    <td colSpan={cols.length}>
                      <b>Step {r.step}</b> · {mmss(st.plus ?? 0)} → {mmss(en.plus_end ?? 0)}
                      <span className="muted"> ({clock(st.wall)} → {clock(en.wall_end)}) · {fmt('x', (en.plus_end ?? 0) - (st.plus ?? 0))} s · {stepRows.length} turns
                        · agent {fmt('x', stepRows.reduce((a, x) => a + (x.agent_s ?? 0), 0))} s
                        · memory update {fmt('x', stepRows.reduce((a, x) => a + (x.mem0_s ?? 0), 0))} s</span>
                    </td>
                  </tr>
                ),
                <tr key={i}>
                  {cols.map(([k]) => {
                    const v = r[k]
                    const m = heat.has(k) ? max(k) : 0
                    const style = m && v ? { background: `color-mix(in srgb, var(--accent) ${Math.round((40 * v) / m)}%, transparent)` } : undefined
                    return <td key={k} style={style}>{fmt(k, v)}</td>
                  })}
                </tr>,
              ]
            })}
          </tbody>
          <tfoot>
            <tr>{cols.map(([k], j) => <td key={k}>{j === 0 ? 'total' : fmt(k, total[k])}</td>)}</tr>
          </tfoot>
        </table>
      </div>
    </div>
  )
}
