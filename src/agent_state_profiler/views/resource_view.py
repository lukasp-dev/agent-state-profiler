"""Monitoring-style view of a run's resource samples and trace: one self-contained HTML file
(no network; data embedded gzip-compressed), to open in any browser.

    python -m agent_state_profiler.views.resource_view <run dir> [--out FILE]

Used by the run website: views/site.py --build makes it for every run that has
resources.jsonl but no resource_view.html (scripts/slurm/update_site.sh runs that after a job).

Reads, from the run directory:
  resources.jsonl          1 s cumulative counters (monitor/resources.py), turned into rates
  trace-*.jsonl            actions, LLM calls (with vLLM counters), episodes
                           (trace.jsonl when there are no per-process files)
Output: <run dir>/resource_view.html.

The page: a filter row (time range / episode, sections, process groups, GPUs, network
interfaces, vLLM servers, overlays), stat tiles for the selected range, an event timeline
(episodes, LLM calls, memory system ops and their internals, root actions per process group,
GPU throttling), then time-series
charts per section (CPU, memory, storage, network, GPU, vLLM, sampler) with a synced
crosshair, and a table of actions in the range. Drag on any chart or the timeline to zoom,
double-click to reset, click a legend entry to hide that series, click a timeline bar to
zoom to it.

Rates are differences of consecutive samples divided by their interval; per-process
counters are diffed per pid (a process seen for the first time contributes from its
second sample). Node-wide values (vmstat, /proc/net/dev, meminfo) include other jobs on
the node.

The pieces: resource_series.py (samples -> series), resource_panels.py (charts, capacities,
shared-node marks), resource_trace.py (actions, episodes, LLM calls), resource_view.html
(the page; __DATA__ and {{RUN}} are filled in here).
"""
import argparse
import base64
import gzip
import json
from pathlib import Path

from agent_state_profiler.analysis.hardware import hardware
from agent_state_profiler.analysis.memory_split import backend_of
from agent_state_profiler.views.resource_panels import annotate, dimensions, make_panels, shared_node
from agent_state_profiler.views.resource_series import series_from_samples
from agent_state_profiler.views.resource_trace import compact, read_trace

TEMPLATE = Path(__file__).with_name('resource_view.html')
NS_PER_S = 1e9
DEFAULT_CLK_TCK = 100           # USER_HZ when the sampler did not record it
DEFAULT_PERIOD_S = 1.0
GZIP_LEVEL = 6


def load_samples(run):
    """(res_meta record, res_sample records sorted by time) of resources.jsonl."""
    meta, samples = {}, []
    with open(run / 'resources.jsonl') as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get('kind') == 'res_meta' and not meta:
                meta = r
            elif r.get('kind') == 'res_sample':
                samples.append(r)
    samples.sort(key=lambda r: r['mono_ns'])
    return meta, samples


def _host(run):
    return (run / 'host.txt').read_text().split()[0] if (run / 'host.txt').exists() else ''


def build(run):
    """Everything the page shows, as one JSON-able dict."""
    meta, samples = load_samples(run)
    if not samples:
        raise SystemExit(f'no res_sample records in {run / "resources.jsonl"}')
    t0 = samples[0]['mono_ns']
    times = [round((s['mono_ns'] - t0) / NS_PER_S, 3) for s in samples]
    hw = hardware(run)
    series, pid_group = series_from_samples(samples, meta.get('clk_tck', DEFAULT_CLK_TCK), hw)
    dims = dimensions(series)
    panels = make_panels(series, dims)
    annotate(panels, hw)
    series = {k: [compact(v) for v in a] for k, a in series.items()}

    actions, episodes, _, llm = read_trace(run, t0, pid_group)
    gaps = [[times[i], s['gap_s']] for i, s in enumerate(samples) if s.get('gap_s')]
    return dict(run=run.name, host=_host(run), wall0_ns=samples[0]['time_ns'],
                period=meta.get('period_s', DEFAULT_PERIOD_S),
                t=times, dims=dims, panels=panels, series=series, actions=actions, episodes=episodes,
                gaps=gaps, hw=meta.get('hw'), cgroup=meta.get('cgroup'), n_samples=len(samples),
                llm=llm,
                memory_backend=backend_of(a[2] for a in actions if a[3] == 'memory'),
                hardware=hw, hardware_text=hw.get('text') or '', shared_node=shared_node(hw))


def render(data):
    """The HTML page with the data embedded (gzip + base64; the page inflates it)."""
    raw = gzip.compress(json.dumps(data, separators=(',', ':')).encode(), GZIP_LEVEL, mtime=0)  # no time stamp: same run, same file
    html = TEMPLATE.read_text(encoding='utf-8')
    return html.replace('__DATA__', base64.b64encode(raw).decode()).replace('{{RUN}}', data['run'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    data = build(a.run)
    out = a.out or a.run / 'resource_view.html'
    out.write_text(render(data), encoding='utf-8')
    print(f'{data["n_samples"]} samples, {len(data["panels"])} charts, {len(data["actions"])} actions, '
          f'{len(data["episodes"])} episodes -> {out} ({out.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
