import { useEffect, useMemo, useState } from 'react'
import { Run } from '../data'

// The run list: filter by benchmark, memory system, model and status, search the rest, open a run.

const BENCHMARK: Record<string, string> = {
  shopping: 'MemoryArena shopping', physics: 'MemoryArena physics', 'ama-bench': 'AMA-Bench', beam: 'BEAM',
  label: 'Labeler only', netns: 'Network test',   // not benchmark runs
}
export const benchmarkName = (w: string) => BENCHMARK[w] ?? w

const correct = (r: Run) => r.steps.filter((s) => s.reward).length
const failed = (r: Run) => r.status !== 'finished'
// hidden.json records: why the run is off the site, from its .site-exclude marker
const hiddenWhy = (r: Run) => (r.hidden?.startsWith('test run') ? 'Test run' : 'Hidden from Manage')
// finished, error in run, stopped during/before run, gpu check failed; hidden runs: why
const statusOf = (r: Run) => (r.hidden ? hiddenWhy(r) : r.status)
const systemsOf = (r: Run) => (r.memory_systems?.length ? r.memory_systems : ['–'])
const modelOf = (r: Run) => r.model ?? '–'
// run labels often start with the model name, which has its own column
const labelOf = (r: Run) => (r.model && r.label.toLowerCase().startsWith(r.model + '-') ? r.label.slice(r.model.length + 1) : r.label)

/** One line naming a run: benchmark · memory system · model · date. */
export function runTitle(r: Run) {
  return [benchmarkName(r.workload), systemsOf(r).join(' + '), r.model, `${r.date} ${r.time}`]
    .filter((x) => x && x !== '–').join(' · ')
}

type Facet = 'benchmark' | 'system' | 'model' | 'status'
const FACETS: [Facet, string, (r: Run) => string[]][] = [
  ['benchmark', 'Benchmark', (r) => [benchmarkName(r.workload)]],
  ['system', 'Memory system', systemsOf],
  ['model', 'Model', (r) => [modelOf(r)]],
  ['status', 'Status', (r) => [statusOf(r)]],
]
type Filters = { q: string; views: boolean; picked: Record<Facet, string[]> }
const EMPTY: Filters = { q: '', views: false, picked: { benchmark: [], system: [], model: [], status: [] } }
function load(key: string): Filters {
  try { return { ...EMPTY, ...JSON.parse(localStorage.getItem(key) ?? '{}') } } catch { return EMPTY }
}

/** Does run r pass every filter, leaving out facet `skip` (to count that facet's options)? */
function passes(r: Run, f: Filters, skip?: Facet) {
  if (f.views && !r.views.length) return false
  const q = f.q.trim().toLowerCase()
  if (q && ![r.handle, r.label, r.job, r.host, r.model, r.hidden, ...systemsOf(r)].some((x) => x?.toLowerCase().includes(q))) return false
  return FACETS.every(([k, , values]) => k === skip || !f.picked[k].length || values(r).some((v) => f.picked[k].includes(v)))
}

/** The run list. With `selected` it is a picker (Manage page): rows toggle a checkbox instead of
 * opening the run. `storageKey` keeps each list's filters apart. */
export default function RunBrowser({ runs, onOpen, selected, onSelect, storageKey = 'asp-run-filters' }: {
  runs: Run[]
  onOpen?: (handle: string) => void
  selected?: Set<string>
  onSelect?: (handles: string[], on: boolean) => void
  storageKey?: string
}) {
  const [f, setF] = useState<Filters>(() => load(storageKey))
  const [oldestFirst, setOldestFirst] = useState(false)
  useEffect(() => localStorage.setItem(storageKey, JSON.stringify(f)), [f, storageKey])
  const picking = !!selected && !!onSelect
  const hiddenList = runs.some((r) => r.hidden)
  const act = (h: string) => (picking ? onSelect!([h], !selected!.has(h)) : onOpen?.(h))

  const shown = useMemo(() => {
    const rs = runs.filter((r) => passes(r, f))
    return oldestFirst ? [...rs].reverse() : rs   // runs.json is newest first
  }, [runs, f, oldestFirst])

  const toggle = (k: Facet, v: string) => setF((p) => {
    const cur = p.picked[k]
    return { ...p, picked: { ...p.picked, [k]: cur.includes(v) ? cur.filter((x) => x !== v) : [...cur, v] } }
  })
  const active = f.q || f.views || FACETS.some(([k]) => f.picked[k].length)

  return (
    <div className="page"><div className="wrap browser">
      <div className="filters">
        <input type="search" placeholder="Search label, job, host…" value={f.q} aria-label="Search runs"
          onChange={(e) => setF({ ...f, q: e.target.value })} />
        {FACETS.map(([k, title, values]) => {
          // options with how many runs each would show, given the other filters
          const counts = new Map<string, number>()
          for (const r of runs) {
            const ok = passes(r, f, k)
            for (const v of values(r)) counts.set(v, (counts.get(v) ?? 0) + (ok ? 1 : 0))
          }
          const options = [...counts].sort((a, b) => (a[0] === '–' ? 1 : b[0] === '–' ? -1 : a[0].localeCompare(b[0])))
          const name = k === 'status' && hiddenList ? 'Why hidden' : title
          return (
            <div key={k} className="facet" role="group" aria-label={name}>
              <span className="ftitle">{name}</span>
              {options.map(([v, n]) => {
                const on = f.picked[k].includes(v)
                return (
                  <button key={v} className="fchip" aria-pressed={on} disabled={!n && !on} onClick={() => toggle(k, v)}>
                    {v} <span className="n">{n}</span>
                  </button>
                )
              })}
            </div>
          )
        })}
        {!hiddenList && <div className="facet">
          <label className="check"><input type="checkbox" checked={f.views}
            onChange={(e) => setF({ ...f, views: e.target.checked })} /> Only runs with views (graph, resources)</label>
          {active && <button className="link" onClick={() => setF(EMPTY)}>Clear filters</button>}
        </div>}
        {hiddenList && active && <div className="facet"><button className="link" onClick={() => setF(EMPTY)}>Clear filters</button></div>}
      </div>

      <p className="muted count">{shown.length} of {runs.length} runs{picking && selected!.size ? ` · ${selected!.size} selected` : ''}</p>
      {shown.length === 0 ? <p className="empty">No run matches these filters.</p> : (
        <div className="tablewrap"><table className="runlist"><thead><tr>
          {picking && <th className="pick"><input type="checkbox" aria-label="Select all shown"
            checked={shown.every((r) => selected!.has(r.handle))}
            onChange={(e) => onSelect!(shown.map((r) => r.handle), e.target.checked)} /></th>}
          <th><button className="link" onClick={() => setOldestFirst(!oldestFirst)}
            title="Change the order">Date {oldestFirst ? '↑' : '↓'}</button></th>
          <th>Benchmark</th><th>Memory system</th><th>Model</th><th>Label</th>
          {hiddenList ? <th>Why hidden</th> : <><th>Correct</th><th>Status</th></>}<th>Job</th>
        </tr></thead><tbody>
          {shown.map((r) => (
            <tr key={r.handle} tabIndex={0} onClick={() => act(r.handle)} className={selected?.has(r.handle) ? 'picked' : undefined}
              onKeyDown={(e) => { if (e.key === 'Enter' || (picking && e.key === ' ')) { e.preventDefault(); act(r.handle) } }}>
              {picking && <td className="pick"><input type="checkbox" tabIndex={-1} readOnly checked={selected!.has(r.handle)} /></td>}
              <td className="nowrap">{r.date} {r.time}</td>
              <td className="nowrap">{benchmarkName(r.workload)}</td>
              <td>{systemsOf(r).join(', ')}</td>
              <td className="nowrap">{modelOf(r)}</td>
              <td className="muted">{labelOf(r) || '–'}</td>
              {hiddenList ? <td className="muted" title={r.hidden}>{hiddenWhy(r)}</td> : <>
              <td className="num">{r.steps.length ? `${correct(r)} / ${r.steps.length}` : '–'}</td>
              <td className={`nowrap ${failed(r) ? 'bad' : 'ok'}`}>{failed(r) ? r.status : 'finished'}</td></>}
              <td className="muted nowrap">{r.job ?? '–'}{!r.views.length && !hiddenList && <> <span className="chip" title="no graph or resource view">no views</span></>}</td>
            </tr>
          ))}
        </tbody></table></div>
      )}
    </div></div>
  )
}
