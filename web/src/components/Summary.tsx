import { Run, gib } from '../data'

function Tile({ k, v }: { k: string; v: string }) {
  return <div className="tile"><div className="k">{k}</div><div className="v">{v}</div></div>
}

export default function Summary({ run: r }: { run: Run }) {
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
      </div>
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
