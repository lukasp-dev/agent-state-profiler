import { Run } from '../data'

export function runLabel(r: Run) {
  const ok = r.steps.filter((s) => s.reward).length
  return [
    `${r.date} ${r.time}`,
    r.label || null,
    r.job ? `job ${r.job}` : null,
    r.steps.length ? `${ok}/${r.steps.length} correct` : null,
    r.status !== 'finished' ? r.status : null,
  ].filter(Boolean).join(' · ')
}

/** Drop-down of runs grouped by workload; the value is the run handle (run directory name). */
export default function RunPicker({ runs, value, onChange }: { runs: Run[]; value: string; onChange: (h: string) => void }) {
  const groups = new Map<string, Run[]>()
  for (const r of runs) groups.set(r.workload, [...(groups.get(r.workload) ?? []), r])
  return (
    <select aria-label="Run" value={value} onChange={(e) => onChange(e.target.value)}>
      {[...groups].map(([workload, rs]) => (
        <optgroup key={workload} label={workload}>
          {rs.map((r) => <option key={r.handle} value={r.handle}>{runLabel(r)}</option>)}
        </optgroup>
      ))}
    </select>
  )
}
