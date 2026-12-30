import { useEffect, useMemo, useState } from 'react'
import { Run, SiteData } from './data'
import Login from './components/Login'
import RunBrowser, { runTitle } from './components/RunBrowser'
import Summary from './components/Summary'
import HtmlView from './components/HtmlView'
import ReportView from './components/ReportView'
import TurnsView from './components/TurnsView'
import Mem0View from './components/Mem0View'
import Launch from './components/Launch'
import Manage from './components/Manage'

export const VIEWS = [
  ['summary', 'Summary'],
  ['turns', 'Turns'],
  ['mem0', 'Memory ops'],
  ['graph', 'State graph'],
  ['resources', 'Resources'],
  ['report', 'Report'],
] as const
export type View = (typeof VIEWS)[number][0]

// #run=<handle>&view=<view> keeps the selection in the link; #new, #manage the tools; else the run list
type Tool = 'launch' | 'manage'
const TOOL_HASH: Record<Tool, string> = { launch: '#new', manage: '#manage' }
function readHash() {
  const p = new URLSearchParams(location.hash.slice(1))
  const tool = (Object.keys(TOOL_HASH) as Tool[]).find((t) => location.hash === TOOL_HASH[t]) ?? null
  return { run: p.get('run'), view: (p.get('view') as View | null) ?? null, tool }
}

export default function App() {
  const [site, setSite] = useState<SiteData | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [unlocked, setUnlocked] = useState(false)
  const [runs, setRuns] = useState<Run[] | null>(null)
  const [handle, setHandle] = useState<string | null>(null)
  const [view, setView] = useState<View>('summary')
  // 'launch': the New runs command builder; 'manage': hide / trash runs; null: runs
  const [tool, setTool] = useState<Tool | null>(null)
  const launching = tool !== null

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
        setHandle(rs.some((r) => r.handle === h.run) ? h.run : null)   // no run in the link: the run list
        if (h.view) setView(h.view)
        setTool(h.tool)
      })
      .catch((e) => setError(String(e.message ?? e)))
  }, [site, unlocked])

  useEffect(() => {
    const onHash = () => {
      const h = readHash()
      setHandle(h.run)
      if (h.view) setView(h.view)
      setTool(h.tool)
    }
    addEventListener('hashchange', onHash)
    return () => removeEventListener('hashchange', onHash)
  }, [])

  const run = useMemo(() => runs?.find((r) => r.handle === handle) ?? null, [runs, handle])
  const shown: View = run && (view === 'summary' || run.views.includes(view)) ? view : 'summary'

  useEffect(() => {
    if (!runs) return
    const hash = tool ? TOOL_HASH[tool] : run ? `#run=${encodeURIComponent(run.handle)}&view=${shown}` : '#runs'
    if (location.hash !== hash) history.pushState(null, '', hash)   // Back returns to the list
  }, [run, shown, tool, runs])

  const open = (h: string | null) => { setHandle(h); setTool(null); if (h) setView('summary') }

  if (error) return <p className="empty">Could not load the site: {error}</p>
  if (!site) return <p className="empty">Loading…</p>
  if (!unlocked) return <Login site={site} onUnlock={() => setUnlocked(true)} />
  if (!runs) return <p className="empty">Decrypting run list…</p>

  return (
    <div className="app">
      <header>
        <h1><button className="home" onClick={() => open(null)}>Agent state runs</button></h1>
        {run && !launching && <>
          <button className="back" onClick={() => open(null)}>← All runs</button>
          <span className="runtitle" title={run.handle}>{runTitle(run)}{run.label ? <span className="muted"> · {run.label}</span> : null}</span>
          <nav className="tabs" role="tablist">
            {VIEWS.map(([k, label]) => (
              <button key={k} role="tab" aria-selected={k === shown}
                disabled={k !== 'summary' && !run.views.includes(k)} onClick={() => setView(k)}>
                {label}
              </button>
            ))}
          </nav>
        </>}
        {launching && <button className="back" onClick={() => setTool(null)}>← Runs</button>}
        <nav className="tabs tools">
          <button aria-selected={tool === 'launch'} onClick={() => setTool(tool === 'launch' ? null : 'launch')}>New runs</button>
          <button aria-selected={tool === 'manage'} onClick={() => setTool(tool === 'manage' ? null : 'manage')}>Manage</button>
        </nav>
        {site.cfg.encrypted && (
          <button className="lock" onClick={() => { site.lock(); setUnlocked(false); setRuns(null) }}>Lock</button>
        )}
      </header>
      <main>
        {tool === 'launch' && <Launch />}
        {tool === 'manage' && <Manage site={site} runs={runs} />}
        {!launching && !run && (runs.length ? <RunBrowser runs={runs} onOpen={open} /> : <p className="empty">No runs yet.</p>)}
        {!launching && run && <>
        {shown === 'summary' && <Summary run={run} runs={runs} />}
        {(shown === 'graph' || shown === 'resources') && (
          <HtmlView key={run.handle + shown} site={site} path={run.files[shown]} title={shown} />
        )}
        {shown === 'report' && <ReportView key={run.handle} site={site} path={run.files.report} />}
        {shown === 'turns' && <TurnsView key={run.handle} site={site} path={run.files.turns} hw={run.hardware} />}
        {shown === 'mem0' && <Mem0View key={run.handle} site={site} path={run.files.mem0} />}
        </>}
      </main>
    </div>
  )
}
