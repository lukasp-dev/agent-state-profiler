import { useEffect, useMemo, useState } from 'react'
import { Run, SiteData } from './data'
import Login from './components/Login'
import RunPicker from './components/RunPicker'
import Summary from './components/Summary'
import HtmlView from './components/HtmlView'
import ReportView from './components/ReportView'
import TurnsView from './components/TurnsView'
import Mem0View from './components/Mem0View'

export const VIEWS = [
  ['summary', 'Summary'],
  ['turns', 'Turns'],
  ['mem0', 'Memory ops'],
  ['graph', 'State graph'],
  ['resources', 'Resources'],
  ['report', 'Report'],
] as const
export type View = (typeof VIEWS)[number][0]

// #run=<handle>&view=<view> keeps the selection in the link
function readHash() {
  const p = new URLSearchParams(location.hash.slice(1))
  return { run: p.get('run'), view: (p.get('view') as View | null) ?? null }
}

export default function App() {
  const [site, setSite] = useState<SiteData | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [unlocked, setUnlocked] = useState(false)
  const [runs, setRuns] = useState<Run[] | null>(null)
  const [handle, setHandle] = useState<string | null>(null)
  const [view, setView] = useState<View>('summary')

  useEffect(() => {
    SiteData.load()
      .then(async (s) => {
        setSite(s)
        if (!s.cfg.encrypted || (await s.resume())) setUnlocked(true)
      })
      .catch((e) => setError(String(e.message ?? e)))
  }, [])

  useEffect(() => {
    if (!site || !unlocked) return
    site.runs()
      .then((rs) => {
        setRuns(rs)
        const h = readHash()
        const first = rs.find((r) => r.views.length) ?? rs[0]
        setHandle(rs.some((r) => r.handle === h.run) ? h.run : first?.handle ?? null)
        if (h.view) setView(h.view)
      })
      .catch((e) => setError(String(e.message ?? e)))
  }, [site, unlocked])

  useEffect(() => {
    const onHash = () => {
      const h = readHash()
      if (h.run) setHandle(h.run)
      if (h.view) setView(h.view)
    }
    addEventListener('hashchange', onHash)
    return () => removeEventListener('hashchange', onHash)
  }, [])

  const run = useMemo(() => runs?.find((r) => r.handle === handle) ?? null, [runs, handle])
  const shown: View = run && (view === 'summary' || run.views.includes(view)) ? view : 'summary'

  useEffect(() => {
    if (run) history.replaceState(null, '', `#run=${encodeURIComponent(run.handle)}&view=${shown}`)
  }, [run, shown])

  if (error) return <p className="empty">Could not load the site: {error}</p>
  if (!site) return <p className="empty">Loading…</p>
  if (!unlocked) return <Login site={site} onUnlock={() => setUnlocked(true)} />
  if (!runs) return <p className="empty">Decrypting run list…</p>
  if (!run) return <p className="empty">No runs.</p>

  return (
    <div className="app">
      <header>
        <h1>Agent state runs</h1>
        <RunPicker runs={runs} value={run.handle} onChange={setHandle} />
        <nav className="tabs" role="tablist">
          {VIEWS.map(([k, label]) => (
            <button key={k} role="tab" aria-selected={k === shown}
              disabled={k !== 'summary' && !run.views.includes(k)} onClick={() => setView(k)}>
              {label}
            </button>
          ))}
        </nav>
        {site.cfg.encrypted && (
          <button className="lock" onClick={() => { site.lock(); setUnlocked(false); setRuns(null) }}>Lock</button>
        )}
      </header>
      <main>
        {shown === 'summary' && <Summary run={run} runs={runs} />}
        {(shown === 'graph' || shown === 'resources') && (
          <HtmlView key={run.handle + shown} site={site} path={run.files[shown]} title={shown} />
        )}
        {shown === 'report' && <ReportView key={run.handle} site={site} path={run.files.report} />}
        {shown === 'turns' && <TurnsView key={run.handle} site={site} path={run.files.turns} hw={run.hardware} />}
        {shown === 'mem0' && <Mem0View key={run.handle} site={site} path={run.files.mem0} />}
      </main>
    </div>
  )
}
