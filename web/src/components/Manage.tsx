import { useEffect, useMemo, useState } from 'react'
import { Run, SiteData } from '../data'
import RunBrowser from './RunBrowser'

// Manage the run list: pick runs, choose what happens to them, paste the command it writes on a
// login node. The site is static files, so it changes nothing itself (no route into the cluster);
// scripts/site/manage_runs.sh does it there and redeploys the site.

type Tab = 'site' | 'hidden'
type Action = 'hide' | 'show' | 'trash'
const ACTIONS: Record<Tab, Action[]> = { site: ['hide', 'trash'], hidden: ['show', 'trash'] }
const ACTION: Record<Action, { label: string; does: string; danger?: boolean }> = {
  hide: { label: 'Hide from the site', does: 'Takes the runs off the site. Their run directories stay as they are; Hidden → Show puts them back.' },
  show: { label: 'Show on the site', does: 'Puts the runs back on the site.' },
  trash: { label: 'Move to trash', danger: true,
    does: 'Moves the run directories to asp-runs/.trash (off the site). Nothing is deleted: "restore" brings a run back, "purge --older-than 30" deletes trash older than 30 days for good.' },
}
const SCRIPT = 'bash scripts/site/manage_runs.sh'
const SAFE = /^[0-9]{8}-[0-9]{6}_[A-Za-z0-9._-]+$/   // run directory names only: nothing to escape

/** The lines to paste: one command (it takes many runs), split over lines for reading. */
export function manageCommand(action: Action, handles: string[]) {
  const bad = handles.filter((h) => !SAFE.test(h))
  if (bad.length) throw new Error(`not a run name: ${bad.join(', ')}`)
  return [`cd /storage/scratch1/4/jpark3147/agent-state-profiler`,
    `${SCRIPT} ${action} \\\n  ${handles.join(' \\\n  ')}`].join('\n')
}

export default function Manage({ site, runs }: { site: SiteData; runs: Run[] }) {
  const [tab, setTab] = useState<Tab>('site')
  const [hidden, setHidden] = useState<Run[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [action, setAction] = useState<Action | null>(null)
  const [copied, setCopied] = useState(false)

  useEffect(() => { site.hiddenRuns().then(setHidden).catch((e) => setError(String(e.message ?? e))) }, [site])
  useEffect(() => { setSelected(new Set()); setAction(null) }, [tab])
  useEffect(() => setCopied(false), [selected, action])

  const list = tab === 'site' ? runs : hidden ?? []
  const picked = useMemo(() => list.filter((r) => selected.has(r.handle)), [list, selected])
  const select = (hs: string[], on: boolean) => setSelected((p) => {
    const n = new Set(p); hs.forEach((h) => (on ? n.add(h) : n.delete(h))); return n
  })
  const cmd = action && picked.length ? manageCommand(action, picked.map((r) => r.handle)) : null

  return (
    <div className="manage">
      <div className="page"><div className="wrap browser">
        <h2>Manage runs</h2>
        <p className="muted intro">Pick runs, choose an action, and paste the command on a login node. The site
          changes when the update job it queues ends (a few minutes). Every action is logged in asp-runs/.manage.log.</p>
        <nav className="tabs" role="tablist">
          <button role="tab" aria-selected={tab === 'site'} onClick={() => setTab('site')}>On the site <span className="n">{runs.length}</span></button>
          <button role="tab" aria-selected={tab === 'hidden'} onClick={() => setTab('hidden')}>
            Hidden <span className="n">{hidden ? hidden.length : '…'}</span></button>
        </nav>
        {error && <p className="bad">Could not load the hidden runs: {error}</p>}
        {tab === 'hidden' && hidden && !hidden.length && <p className="empty">No hidden runs.</p>}
      </div></div>
      {list.length > 0 && <RunBrowser key={tab} runs={list} selected={selected} onSelect={select}
        storageKey={`asp-manage-filters-${tab}`} />}

      {picked.length > 0 && (
        <div className="actionbar"><div className="wrap">
          <div className="row">
            <b>{picked.length} selected</b>
            {ACTIONS[tab].map((a) => (
              <button key={a} className={`act${ACTION[a].danger ? ' danger' : ''}`} aria-pressed={action === a}
                onClick={() => setAction(action === a ? null : a)}>{ACTION[a].label}</button>
            ))}
            <button className="link" onClick={() => setSelected(new Set())}>Clear selection</button>
          </div>
          {action && cmd && <>
            <p className={`note${ACTION[action].danger ? ' bad' : ''}`}>{ACTION[action].does}</p>
            <pre className="cmds">{cmd}</pre>
            <button className="primary" onClick={() => navigator.clipboard.writeText(cmd).then(() => setCopied(true))}>
              {copied ? 'Copied' : 'Copy command'}</button>
          </>}
        </div></div>
      )}
    </div>
  )
}
