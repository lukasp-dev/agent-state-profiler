"""The capacities behind a run's percentages: what the machine had, so "GPU memory 73 GB" or
"CPU 110 %" can be read against the whole.

    python -m agent_state_profiler.analysis.hardware <run dir>     # prints the summary

Read by mem0_ops.py, views/resource_view.py and views/site.py, so every page shows the same
capacities next to its percentages.

    hardware(run) -> dict
      host        node name
      gpus        one per visible GPU: index, name, mem_total (bytes), power_limit_w,
                  max_sm_mhz, max_mem_mhz, bus_id, numa (NUMA node of the device, when known)
      netns       True when the run had its own network namespace (lo = this job's IPC only),
                  False when it shared the node's; absent for runs before 2026-12-22
      cpu         node_cores (logical CPUs of the node), job_cores (CPUs the job may use),
                  model, numa_nodes, cpu_quota_cores (cgroup cpu.max, when limited)
      memory      node_total, swap_total, cgroup_limit (bytes)
      servers     per vLLM server (llm, embed, labeler): model, served_name, max_model_len,
                  gpu_memory_utilization, weights_gib (model loading), kv_cache_gib,
                  kv_cache_tokens, max_concurrency (full-length requests that fit the cache)
      sources     which files the values came from
    describe(hw) -> one line for a page header
    hw['text']   the describe() line, so every reader shows the same summary

Sources, in order of preference:
  resources.jsonl   res_meta.capacity, written by monitor/resources.py (runs from 2026-12-22):
                    NVML totals and limits, CPU count and affinity, /proc/meminfo, cgroup limits
  gpu-info.txt      nvidia-smi at job start (every run): name, memory total, power cap, max clocks
  placement.txt     the job's CPU list and the NUMA node of each GPU (runs from 2026-12-21)
  resources.jsonl   the first sample's meminfo (MemTotal, SwapTotal) and cgroup max
  vllm*.log         the servers' own start-up lines (max_model_len, KV cache size, weights)
  host.txt          node name
"""
import ast
import json
import re
import sys
from pathlib import Path

GIB = 2 ** 30
VLLM_LOG_LINES_READ = 4000     # the start-up lines that hold the server's settings come first
RES_HEADER_LINES = 3           # res_meta and the first res_sample are among the first lines
# vllm.log -> llm, vllm-embed.log -> embed, vllm-labeler.log -> labeler, vllm-<x>.log -> x
_LOG = re.compile(r'^vllm(?:-(.+))?\.log$')


def _fill(d, key, value):
    """Set d[key] when it is missing or None (an earlier source had no value)."""
    if d.get(key) is None and value is not None:
        d[key] = value


def _json_lines(path, limit=None):
    """Records of the first `limit` lines of a JSON-lines file (none when it cannot be read)."""
    try:
        with open(path) as f:
            for i, line in enumerate(f):
                if limit is not None and i >= limit:
                    return
                try:
                    yield json.loads(line)
                except ValueError:
                    continue
    except OSError:
        return


def _from_meta(run, hw):
    """res_meta.capacity and the first sample of resources.jsonl."""
    meta, first = None, None
    for r in _json_lines(run / 'resources.jsonl', limit=RES_HEADER_LINES):
        if r.get('kind') == 'res_meta' and meta is None:
            meta = r
        elif r.get('kind') == 'res_sample' and first is None:
            first = r
    cap = (meta or {}).get('capacity') or {}
    if cap:
        hw['sources'].append('resources.jsonl (res_meta.capacity)')
        for g in cap.get('gpus') or []:
            hw['gpus'].append({k: v for k, v in g.items() if v is not None and k in
                               ('index', 'name', 'mem_total', 'power_limit_w', 'max_sm_mhz', 'max_mem_mhz', 'bus_id', 'numa')})
        hw['cpu'].update({k: v for k, v in (cap.get('cpu') or {}).items() if v is not None})
        hw['memory'].update({k: v for k, v in (cap.get('memory') or {}).items() if v is not None})
        if cap.get('host'):
            hw['host'] = cap['host']
    if first:
        mi, cg = first.get('meminfo') or {}, first.get('cgroup') or {}
        _fill(hw['memory'], 'node_total', mi.get('MemTotal'))
        _fill(hw['memory'], 'swap_total', mi.get('SwapTotal'))
        if isinstance(cg.get('max'), int):
            _fill(hw['memory'], 'cgroup_limit', cg['max'])
        if 'resources.jsonl (res_meta.capacity)' not in hw['sources']:
            hw['sources'].append('resources.jsonl (first sample)')


# nvidia-smi table: "|   0  NVIDIA H200                    On  |   00000000:BB:00.0 Off |"
_SMI_HEAD = re.compile(r'^\|\s+(\d+)\s+(.*?)\s+(?:On|Off|N/A)\s+\|\s+([0-9A-Fa-f:.]+)\s')
# "| N/A   36C    P0             80W /  560W |       0MiB / 143771MiB |"
_SMI_BODY = re.compile(r'/\s*(\d+)W\s*\|\s*\d+MiB\s*/\s*(\d+)MiB')
# the --query-gpu csv line: index, name, power.limit, enforced, default, max, clocks.max.sm, clocks.max.memory
_SMI_CSV = re.compile(r'^(\d+), (.+?), ([\d.]+) W, ([\d.]+) W, ([\d.]+) W, ([\d.]+) W, (\d+) MHz, (\d+) MHz')


def _from_gpu_info(run, hw):
    """Name, memory, power cap, bus id and max clocks of each GPU from nvidia-smi's output."""
    try:
        lines = (run / 'gpu-info.txt').read_text(errors='replace').splitlines()
    except OSError:
        return
    by_idx = {g['index']: g for g in hw['gpus'] if g.get('index') is not None}
    found = False
    for i, line in enumerate(lines):
        m = _SMI_HEAD.match(line)
        if m and i + 1 < len(lines):
            b = _SMI_BODY.search(lines[i + 1])
            idx = int(m.group(1))
            g = by_idx.setdefault(idx, dict(index=idx))
            _fill(g, 'name', m.group(2).strip())
            _fill(g, 'bus_id', m.group(3))
            if b:
                _fill(g, 'power_limit_w', int(b.group(1)))
                _fill(g, 'mem_total', int(b.group(2)) * 2 ** 20)
            found = True
            continue
        m = _SMI_CSV.match(line)
        if m:
            idx = int(m.group(1))
            g = by_idx.setdefault(idx, dict(index=idx))
            _fill(g, 'name', m.group(2).strip())
            _fill(g, 'power_limit_w', int(float(m.group(4))))
            _fill(g, 'max_sm_mhz', int(m.group(7)))
            _fill(g, 'max_mem_mhz', int(m.group(8)))
            found = True
    if found:
        hw['gpus'] = [by_idx[k] for k in sorted(by_idx)]
        hw['sources'].append('gpu-info.txt')


def _cpulist(s):
    """Number of CPUs in a cpulist ('0-3,8,10-11' -> 7)."""
    n = 0
    for part in s.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-')
            n += int(b) - int(a) + 1
        else:
            n += 1
    return n


def _from_placement(run, hw):
    """Job / node cores, NUMA nodes, each GPU's NUMA node, network namespace."""
    try:
        txt = (run / 'placement.txt').read_text(errors='replace')
    except OSError:
        return
    m = re.search(r'^job cpus:\s*(\S+)', txt, re.M)
    if m:
        _fill(hw['cpu'], 'job_cores', _cpulist(m.group(1)))
    nodes = re.findall(r'^node(\d+): cpus (\S+)', txt, re.M)
    if nodes:
        _fill(hw['cpu'], 'numa_nodes', len(nodes))
        _fill(hw['cpu'], 'node_cores', sum(_cpulist(c) for _, c in nodes))
    numa = {int(i): int(n) for i, n in re.findall(r'^gpu (\d+) \([^)]*\): numa (\d+)', txt, re.M)}
    for g in hw['gpus']:
        if g.get('index') in numa:
            _fill(g, 'numa', numa[g['index']])
    m = re.search(r'^network namespace: (\w+)', txt, re.M)
    if m:
        hw['netns'] = m.group(1) == 'private'
    hw['sources'].append('placement.txt')


_ARGS = re.compile(r'non-default args: (\{.*\})')
_KV_GIB = re.compile(r'Available KV cache memory: ([\d.]+) GiB')
_KV_TOK = re.compile(r'GPU KV cache size: ([\d,]+) tokens')
_CONC = re.compile(r'Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x')
_LOAD = re.compile(r'Model loading took ([\d.]+) GiB')


def _from_vllm_logs(run, hw):
    """Settings and KV-cache size of each vLLM server, from its start-up log lines."""
    for path in sorted(run.glob('vllm*.log')):
        m = _LOG.match(path.name)
        if not m:
            continue
        name = m.group(1) or 'llm'
        srv = {}
        try:
            with open(path, errors='replace') as f:
                for i, line in enumerate(f):
                    if i > VLLM_LOG_LINES_READ:
                        break
                    if 'non-default args' in line and 'model' not in srv:
                        a = _ARGS.search(line)
                        if a:
                            try:
                                d = ast.literal_eval(a.group(1))
                            except (ValueError, SyntaxError):
                                d = {}
                            srv['model'] = Path(str(d.get('model', ''))).name or None
                            sn = d.get('served_model_name')
                            srv['served_name'] = sn[0] if isinstance(sn, list) and sn else sn
                            srv['max_model_len'] = d.get('max_model_len')
                            srv['gpu_memory_utilization'] = d.get('gpu_memory_utilization')
                            srv['role'] = 'embedding' if d.get('runner') == 'pooling' else 'chat'
                            # a fixed KV size (--kv-cache-memory-bytes, ASP_LLM_KV_BYTES) skips vLLM's
                            # "Available KV cache memory" line; without it the KV charts had no size
                            if d.get('kv_cache_memory_bytes'):
                                srv['kv_cache_gib'] = int(d['kv_cache_memory_bytes']) / 2**30
                    elif 'kv_cache_gib' not in srv and (k := _KV_GIB.search(line)):
                        srv['kv_cache_gib'] = float(k.group(1))
                    elif 'kv_cache_tokens' not in srv and (k := _KV_TOK.search(line)):
                        srv['kv_cache_tokens'] = int(k.group(1).replace(',', ''))
                    elif 'max_concurrency' not in srv and (k := _CONC.search(line)):
                        srv['max_concurrency'] = float(k.group(2))
                        srv.setdefault('max_model_len', int(k.group(1).replace(',', '')))
                    elif 'weights_gib' not in srv and (k := _LOAD.search(line)):
                        srv['weights_gib'] = float(k.group(1))
        except OSError:
            continue
        if srv:
            hw['servers'][name] = srv
            hw['sources'].append(path.name)


def hardware(run):
    """The machine of a run (module doc), from every source the run directory has."""
    run = Path(run)
    hw = dict(host=None, gpus=[], cpu={}, memory={}, servers={}, sources=[])
    _from_meta(run, hw)
    _from_gpu_info(run, hw)
    _from_placement(run, hw)
    _from_vllm_logs(run, hw)
    if not hw['host'] and (run / 'host.txt').exists():
        hw['host'] = ((run / 'host.txt').read_text().split() or [None])[0]
    hw['text'] = describe(hw)
    return hw


def gib(b, digits=0):
    """Bytes as '140 GiB' ('2 TiB' from 1024 GiB on); None stays None."""
    if b is None:
        return None
    v = b / GIB
    if v >= 1024:
        return f'{v / 1024:.2g} TiB'
    return f'{v:.{digits}f} GiB' if digits else f'{v:.0f} GiB'


def gpu_summary(hw):
    """'2× NVIDIA H200, 140 GiB each' (grouped by model)."""
    groups = {}
    for g in hw.get('gpus') or []:
        key = (g.get('name') or 'GPU', g.get('mem_total'))
        groups[key] = groups.get(key, 0) + 1
    return ', '.join((f'{n}× {name}' if n > 1 else name) + (f', {gib(mem)}{" each" if n > 1 else ""}' if mem else '')
                     for (name, mem), n in groups.items())


def describe(hw):
    """One line for a page header: GPUs, cores, RAM, each vLLM server's KV cache."""
    parts = []
    if hw.get('gpus'):
        parts.append(gpu_summary(hw))
    cpu = hw.get('cpu') or {}
    if cpu.get('job_cores') and cpu.get('node_cores'):
        parts.append(f"{cpu['job_cores']} of {cpu['node_cores']} CPU cores" + (f" ({cpu['model']})" if cpu.get('model') else ''))
    elif cpu.get('job_cores') or cpu.get('node_cores'):
        parts.append(f"{cpu.get('job_cores') or cpu.get('node_cores')} CPU cores")
    mem = hw.get('memory') or {}
    if mem.get('cgroup_limit') and mem.get('node_total'):
        parts.append(f"{gib(mem['cgroup_limit'])} RAM limit of {gib(mem['node_total'])} on the node")
    elif mem.get('node_total'):
        parts.append(f"{gib(mem['node_total'])} RAM")
    for name, s in (hw.get('servers') or {}).items():
        bits = []
        if s.get('kv_cache_tokens'):
            bits.append(f"KV cache {s['kv_cache_tokens']:,} tokens" + (f" ({s['kv_cache_gib']:.3g} GiB)" if s.get('kv_cache_gib') else ''))
        if s.get('max_model_len'):
            bits.append(f"{s['max_model_len']:,}-token context")
        if s.get('weights_gib'):
            bits.append(f"{s['weights_gib']:.3g} GiB weights")
        if bits:
            parts.append(f"vLLM {name}: " + ', '.join(bits))
    return ' · '.join(parts)


def main():
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if not run or not run.is_dir():
        raise SystemExit(__doc__)
    hw = hardware(run)
    print(hw['text'] or 'no hardware information in this run')
    print(json.dumps(hw, indent=1))


if __name__ == '__main__':
    main()
