import { MemorySplit, Run, gib } from '../data'

const mins = (s: number) => `${(s / 60).toFixed(1)} min`
const pct = (s: number, of: number) => (of ? `${Math.round((100 * s) / of)}%` : '')

/** Episode time by who was working: the agent's own LLM calls, the memory system, the environment. */
function MemoryTiles({ m }: { m: MemorySplit }) {
  const be = m.backend ?? 'memory system'
  return <>
    <Tile k="Episode time: agent LLM / memory system / env" v={`${pct(m.agent_llm_s, m.episode_s)} / ${pct(m.memory_s, m.episode_s)} / ${pct(m.env_s, m.episode_s)}`} />
    <Tile k={`${be}: updates / retrievals / LLM calls`} v={`${m.memory_updates} / ${m.memory_retrievals} / ${m.memory_llm_calls}`} />
    <Tile k={`${be}: time per update`} v={m.memory_updates ? `${(m.memory_update_s / m.memory_updates).toFixed(1)} s` : '–'} />
  </>
}

/** The same numbers for every run of this workload that has a trace, so baselines compare. */
function Compare({ runs, current }: { runs: Run[]; current: Run }) {
  const rows = runs.filter((r) => r.workload === current.workload && r.memory && r.memory.episodes)
  if (rows.length < 2) return null
  return (
    <section><h3>Runs of this workload compared <span className="muted">(episode time by who was working; the current run is bold)</span></h3>
      <div className="tablewrap"><table><thead><tr>
        <th>Run</th><th>Memory</th><th>Correct</th><th>Episodes</th><th>Agent LLM</th><th>Memory system</th><th>its LLM calls</th><th>Generated tokens: agent / memory</th><th>Per update</th><th>Env</th>
      </tr></thead><tbody>
        {rows.map((r) => { const m = r.memory!; const me = r.handle === current.handle
          return (
            <tr key={r.handle} style={me ? { fontWeight: 600 } : undefined}>
              <td>{r.date} {r.time}{r.label ? ` · ${r.label}` : ''}{r.job ? ` · ${r.job}` : ''}</td>
              <td>{m.backend ?? '–'}</td>
              <td>{r.steps.length ? `${r.steps.filter((s) => s.reward).length} / ${r.steps.length}` : '–'}</td>
              <td>{m.episodes} · {mins(m.episode_s)}</td>
              <td>{mins(m.agent_llm_s)} ({pct(m.agent_llm_s, m.episode_s)})</td>
              <td className={m.memory_s > m.agent_llm_s ? 'bad' : ''}>{mins(m.memory_s)} ({pct(m.memory_s, m.episode_s)})</td>
              <td>{m.memory_llm_calls} · {mins(m.memory_llm_s)}</td>
              <td>{(m.agent_gen_tok / 1e3).toFixed(1)}k / {(m.memory_gen_tok / 1e3).toFixed(1)}k</td>
              <td>{m.memory_updates ? `${(m.memory_update_s / m.memory_updates).toFixed(1)} s` : '–'}</td>
              <td>{m.env_s.toFixed(0)} s</td>
            </tr>)
        })}
      </tbody></table></div>
    </section>
  )
}

function Tile({ k, v }: { k: string; v: string }) {
  return <div className="tile"><div className="k">{k}</div><div className="v">{v}</div></div>
}

export default function Summary({ run: r, runs }: { run: Run; runs: Run[] }) {
  const ok = r.steps.filter((s) => s.reward).length
  const d = r.labeler?.label_delay_ms
  const hw = r.hardware
  return (
    <div className="page"><div className="wrap">
      <div className="handle">{r.handle}</div>
      <h2>{r.workload} {r.label}</h2>
      <div>
        <span className="chip">{r.date} {r.time}</span>
        {r.job && <span className="chip">job {r.job}</span>}
        {r.host && <span className="chip">{r.host}</span>}
        <span className="chip">{r.status}</span>
      </div>
      {hw?.text && <p className="hwline"><b>Hardware:</b> {hw.text}</p>}
      <div className="grid">
        {r.steps.length > 0 && <Tile k="Steps correct" v={`${ok} / ${r.steps.length}`} />}
        {r.states != null && <Tile k="States" v={r.states.toLocaleString()} />}
        {r.actions != null && <Tile k="Actions with state access" v={r.actions.toLocaleString()} />}
        {r.os_requests && <Tile k="OS requests (create / update / access)"
          v={`${r.os_requests.create} / ${r.os_requests.update} / ${r.os_requests.access}`} />}
        {r.labeler?.segments_asked != null && <Tile k="Labeler segments (failed)"
          v={`${r.labeler.segments_asked} (${r.labeler.segments_failed ?? 0})`} />}
        {d && <Tile k="Label delay p50 / p90" v={`${(d.p50 / 1e3).toFixed(1)} / ${(d.p90 / 1e3).toFixed(1)} s`} />}
        {r.memory && r.memory.episodes > 0 && <MemoryTiles m={r.memory} />}
      </div>
      <Compare runs={runs} current={r} />
      {r.steps.length > 0 && (
        <section><h3>Steps</h3>
          <table><thead><tr><th>Step</th><th>Turns</th><th>Result</th></tr></thead><tbody>
            {r.steps.map((s) => (
              <tr key={s.step}><td>{s.step}</td><td>{s.turns}</td>
                <td className={s.reward ? 'ok' : 'bad'}>{s.reward ? 'correct' : 'wrong'}</td></tr>
            ))}
          </tbody></table>
        </section>
      )}
      {hw && (hw.gpus.length > 0 || hw.cpu.node_cores || hw.memory.node_total) && (
        <section><h3>Machine</h3>
          <table className="hwtable"><tbody>
            {hw.gpus.map((g) => (
              <tr key={g.index}><td>GPU {g.index}</td><td>{g.name ?? 'GPU'}
                {g.mem_total ? `, ${gib(g.mem_total)}` : ''}{g.power_limit_w ? `, power cap ${Math.round(g.power_limit_w)} W` : ''}
                {g.max_sm_mhz ? `, SM up to ${g.max_sm_mhz} MHz` : ''}{g.numa != null ? `, NUMA node ${g.numa}` : ''}</td></tr>
            ))}
            {(hw.cpu.job_cores || hw.cpu.node_cores) && (
              <tr><td>CPU</td><td>{hw.cpu.job_cores && hw.cpu.node_cores ? `${hw.cpu.job_cores} of the node's ${hw.cpu.node_cores} cores allocated to the job`
                : `${hw.cpu.job_cores ?? hw.cpu.node_cores} cores`}{hw.cpu.model ? ` · ${hw.cpu.model}` : ''}{hw.cpu.numa_nodes ? ` · ${hw.cpu.numa_nodes} NUMA nodes` : ''}</td></tr>
            )}
            {(hw.memory.cgroup_limit || hw.memory.node_total) && (
              <tr><td>Memory</td><td>{hw.memory.cgroup_limit ? `${gib(hw.memory.cgroup_limit)} job limit` : ''}
                {hw.memory.cgroup_limit && hw.memory.node_total ? ' of ' : ''}{hw.memory.node_total ? `${gib(hw.memory.node_total)} on the node` : ''}
                {hw.memory.swap_total ? ` · swap ${gib(hw.memory.swap_total)}` : ''}</td></tr>
            )}
            {Object.entries(hw.servers ?? {}).map(([name, s]) => (
              <tr key={name}><td>vLLM {name}</td><td>{s.model ?? ''}{s.max_model_len ? ` · ${s.max_model_len.toLocaleString()}-token context` : ''}
                {s.kv_cache_tokens ? ` · KV cache ${s.kv_cache_tokens.toLocaleString()} tokens${s.kv_cache_gib ? ` (${s.kv_cache_gib.toPrecision(3)} GiB)` : ''}` : ''}
                {s.max_concurrency ? ` · ${s.max_concurrency.toPrecision(3)} full-length requests fit` : ''}{s.weights_gib ? ` · weights ${s.weights_gib.toPrecision(3)} GiB` : ''}</td></tr>
            ))}
          </tbody></table>
        </section>
      )}
      {r.gpu_check && (
        <section><h3>GPU check before the run ({r.gpu_check.ok ? 'passed' : 'failed'})</h3>
          <table><thead><tr><th>GPU</th><th>SM clock under load</th><th>Max temp</th><th>bf16 TFLOP/s</th><th /></tr></thead><tbody>
            {r.gpu_check.gpus.map((g) => (
              <tr key={g.i}><td>{g.i}</td><td>{g.clock} / {g.max_clock} MHz</td><td>{g.temp} °C</td>
                <td>{g.tflops}</td><td className={g.ok ? 'ok' : 'bad'}>{g.ok ? 'ok' : 'fail'}</td></tr>
            ))}
          </tbody></table>
        </section>
      )}
      {r.views.length === 0 && <p className="empty">No views for this run (rebuild the site data with --build).</p>}
    </div></div>
  )
}
