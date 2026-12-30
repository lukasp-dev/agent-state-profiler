import { useMemo, useState } from 'react'

/**
 * Command builder for new runs. The site cannot reach the cluster, so it does not submit
 * anything: pick a benchmark, baselines and settings, copy the commands, and paste them into
 * a shell on the cluster (from the repository root). Each command is one Slurm job through
 * scripts/slurm/submit.sh, running scripts/run/matrix.sh for one baseline (ONLY=...).
 */

type Benchmark = 'shopping' | 'physics' | 'ama-bench' | 'beam'

/** The five baselines of the paper, under each benchmark's own method name. */
const BASELINES: { label: string; names: Record<Benchmark, string> }[] = [
  { label: 'Long Context', names: { shopping: 'long_context', physics: 'long_context', 'ama-bench': 'longcontext', beam: 'longcontext' } },
  { label: 'Mem0', names: { shopping: 'mem0', physics: 'mem0', 'ama-bench': 'mem0', beam: 'mem0' } },
  { label: 'MemGPT (Letta)', names: { shopping: 'letta', physics: 'letta', 'ama-bench': 'memgpt', beam: 'memgpt' } },
  { label: 'MemoRAG', names: { shopping: 'memorag', physics: 'memorag', 'ama-bench': 'memorag', beam: 'memorag' } },
  { label: 'HippoRAG2', names: { shopping: 'hipporag', physics: 'hipporag', 'ama-bench': 'hipporag2', beam: 'hipporag2' } },
]

const BENCHMARKS: { id: Benchmark; label: string; what: string }[] = [
  { id: 'shopping', label: 'MemoryArena shopping', what: 'one bundled shopping task (6 steps)' },
  { id: 'physics', label: 'MemoryArena physics', what: 'formal_reasoning_phys, one paper (Pass E)' },
  { id: 'ama-bench', label: 'AMA-Bench', what: 'open-ended QA over long agent trajectories' },
  { id: 'beam', label: 'BEAM', what: 'probing questions over long chats' },
]

/** Models with a preset in scripts/slurm/submit.sh (thinking cap and output limits come from it). */
const MODELS = ['qwen3.8-27b-fp8', 'qwen3-32b-fp8', 'gpt-oss-120b']

/** Default time limits (hours): a test run (SMOKE=1) and a full run. */
const HOURS: Record<Benchmark, { smoke: number; full: number }> = {
  shopping: { smoke: 2, full: 4 },
  physics: { smoke: 4, full: 16 },
  'ama-bench': { smoke: 2, full: 8 },
  beam: { smoke: 2, full: 8 },
}

type Placement = 'shared' | 'one-chip' | 'exclusive'

interface Settings {
  benchmark: Benchmark
  baselines: string[]            // labels from BASELINES
  model: string
  smoke: boolean
  publish: boolean
  qos: 'inferno' | 'embers'
  hours: number
  placement: Placement
  label: string
  amaSamples: string             // AMA-Bench: episodes (empty = all)
  beamSize: string               // BEAM: 100K / 500K / 1M / 10M
  beamChats: string              // BEAM: conversation ids
  beamQuestions: string          // BEAM: questions per type (empty = all)
}

export const DEFAULTS: Settings = {
  benchmark: 'shopping', baselines: BASELINES.map((b) => b.label), model: MODELS[0],
  smoke: true, publish: false, qos: 'inferno', hours: HOURS.shopping.smoke, placement: 'shared',
  label: '', amaSamples: '1', beamSize: '100K', beamChats: '1', beamQuestions: '1',
}

const SAFE = /^[A-Za-z0-9._,-]*$/

/** One `bash scripts/slurm/submit.sh matrix ...` line per baseline. */
export function commands(s: Settings): string[] {
  return s.baselines.map((label) => {
    const method = BASELINES.find((b) => b.label === label)!.names[s.benchmark]
    const env = [`MATRIX=${s.benchmark}`, `ONLY=${method}`]
    if (s.smoke) env.push('SMOKE=1')
    else if (!s.publish) env.push('ASP_SITE_UPDATE=0')
    if (s.label) env.push(`RUN_LABEL=${s.label}`)
    if (s.placement === 'one-chip') env.push('ASP_ONE_CHIP=1')
    if (s.placement === 'exclusive') env.push('ASP_EXCLUSIVE=1')
    if (s.benchmark === 'ama-bench' && s.amaSamples) env.push(`SAMPLES=${s.amaSamples}`)
    if (s.benchmark === 'beam') {
      env.push(`SIZE=${s.beamSize}`, `CHATS=${s.beamChats || '1'}`)
      if (s.beamQuestions) env.push(`ASP_BEAM_MAX_QUESTIONS=${s.beamQuestions}`)
    }
    const hh = String(Math.max(1, Math.round(s.hours))).padStart(2, '0')
    const name = `asp-${s.smoke ? 'smoke' : 'run'}-${s.benchmark}-${method}`
    return `${env.join(' ')} bash scripts/slurm/submit.sh matrix --model ${s.model} -q ${s.qos} --time=${hh}:00:00 --job-name=${name}`
  })
}

function problems(s: Settings): string[] {
  const out: string[] = []
  if (!s.baselines.length) out.push('Pick at least one baseline.')
  for (const [k, v] of Object.entries({ label: s.label, episodes: s.amaSamples, chats: s.beamChats, questions: s.beamQuestions }))
    if (!SAFE.test(v)) out.push(`${k}: only letters, digits, "." "_" "," "-".`)
  if (s.qos === 'embers') out.push('embers jobs can be stopped at any time when the owners need the GPUs (one was stopped after 1 h 20 min). Keep them short.')
  if (s.smoke && s.publish) out.push('Test runs (SMOKE=1) are never published to this site.')
  return out
}

export default function Launch() {
  const [s, setS] = useState<Settings>(DEFAULTS)
  const [copied, setCopied] = useState(false)
  const set = (patch: Partial<Settings>) => { setCopied(false); setS((old) => ({ ...old, ...patch })) }
  const setBenchmark = (b: Benchmark) => set({ benchmark: b, hours: s.smoke ? HOURS[b].smoke : HOURS[b].full })
  const setSmoke = (smoke: boolean) => set({ smoke, publish: smoke ? false : s.publish, hours: smoke ? HOURS[s.benchmark].smoke : HOURS[s.benchmark].full })
  const toggle = (label: string) =>
    set({ baselines: s.baselines.includes(label) ? s.baselines.filter((x) => x !== label) : BASELINES.map((b) => b.label).filter((l) => l === label || s.baselines.includes(l)) })

  const issues = problems(s)
  const blocking = issues.filter((i) => i.startsWith('Pick') || i.includes('only letters'))
  const lines = useMemo(() => (blocking.length ? [] : commands(s)), [s, blocking.length])
  const text = lines.join('\n')
  const copy = async () => { await navigator.clipboard.writeText(text); setCopied(true) }

  return (
    <div className="page"><div className="wrap launch">
      <h2>New runs</h2>
      <p className="muted">This page only writes the commands; nothing is sent anywhere. Paste them into a shell
        on the cluster, in the repository root. One Slurm job per baseline.</p>

      <section><h3>Benchmark</h3>
        <div className="choices">
          {BENCHMARKS.map((b) => (
            <label key={b.id} className={s.benchmark === b.id ? 'sel' : ''}>
              <input type="radio" checked={s.benchmark === b.id} onChange={() => setBenchmark(b.id)} />
              <b>{b.label}</b> <span className="muted">{b.what}</span>
            </label>))}
        </div>
      </section>

      <section><h3>Baselines</h3>
        <div className="choices row">
          {BASELINES.map((b) => (
            <label key={b.label} className={s.baselines.includes(b.label) ? 'sel' : ''}>
              <input type="checkbox" checked={s.baselines.includes(b.label)} onChange={() => toggle(b.label)} />
              {b.label} <code className="muted">{b.names[s.benchmark]}</code>
            </label>))}
        </div>
      </section>

      <section><h3>Size</h3>
        <div className="choices row">
          <label className={s.smoke ? 'sel' : ''}><input type="radio" checked={s.smoke} onChange={() => setSmoke(true)} />
            Test (SMOKE=1) <span className="muted">smallest input, kept off this site</span></label>
          <label className={!s.smoke ? 'sel' : ''}><input type="radio" checked={!s.smoke} onChange={() => setSmoke(false)} />
            Full run</label>
        </div>
        {s.benchmark === 'ama-bench' && (
          <div className="fields"><label>Episodes (SAMPLES) <input value={s.amaSamples} onChange={(e) => set({ amaSamples: e.target.value })} placeholder="all" /></label></div>)}
        {s.benchmark === 'beam' && (
          <div className="fields">
            <label>Chat length <select value={s.beamSize} onChange={(e) => set({ beamSize: e.target.value })}>
              {['100K', '500K', '1M', '10M'].map((x) => <option key={x}>{x}</option>)}</select></label>
            <label>Chats <input value={s.beamChats} onChange={(e) => set({ beamChats: e.target.value })} placeholder="1,2,3" /></label>
            <label>Questions per type <input value={s.beamQuestions} onChange={(e) => set({ beamQuestions: e.target.value })} placeholder="all" /></label>
          </div>)}
        {(s.benchmark === 'shopping' || s.benchmark === 'physics') && s.smoke && (
          <p className="muted note">Shopping and physics have no smaller unit than their one task / one paper, so a test run is a whole run kept off the site.</p>)}
      </section>

      <section><h3>Job</h3>
        <div className="fields">
          <label>Model <select value={s.model} onChange={(e) => set({ model: e.target.value })}>
            {MODELS.map((m) => <option key={m}>{m}</option>)}</select></label>
          <label>Queue <select value={s.qos} onChange={(e) => set({ qos: e.target.value as Settings['qos'] })}>
            <option value="inferno">inferno (normal)</option><option value="embers">embers (backfill, can be stopped)</option></select></label>
          <label>Time limit (h) <input type="number" min={1} max={168} value={s.hours} onChange={(e) => set({ hours: Number(e.target.value) || 1 })} /></label>
          <label>Placement <select value={s.placement} onChange={(e) => set({ placement: e.target.value as Placement })}>
            <option value="shared">shared node (fastest to start)</option>
            <option value="one-chip">one CPU chip (4 GPUs + 32 cores)</option>
            <option value="exclusive">whole node (for latency numbers)</option></select></label>
          <label>Label <input value={s.label} onChange={(e) => set({ label: e.target.value })} placeholder="optional, in the run name" /></label>
          <label className="check"><input type="checkbox" checked={s.publish} disabled={s.smoke} onChange={(e) => set({ publish: e.target.checked })} />
            Publish to this site when done</label>
        </div>
      </section>

      {issues.length > 0 && <ul className="issues">{issues.map((i) => <li key={i} className={blocking.includes(i) ? 'bad' : ''}>{i}</li>)}</ul>}

      <section><h3>Commands <span className="muted">({lines.length} job{lines.length === 1 ? '' : 's'})</span></h3>
        <pre className="cmds">{text || '–'}</pre>
        <button className="primary" disabled={!text} onClick={copy}>{copied ? 'Copied' : 'Copy'}</button>
        <p className="muted note">Check them in the queue with <code>squeue -u $USER</code>. Each run gets its own directory
          under the runs directory; full runs with "Publish" on appear here when they finish.</p>
      </section>
    </div></div>
  )
}
