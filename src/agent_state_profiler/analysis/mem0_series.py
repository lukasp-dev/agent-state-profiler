"""Resource samples around one Mem0 operation, as rates (used by mem0_ops.py).

    samples(run)                       (res_sample records, the res_meta record) of resources.jsonl
    pid_groups(samples)                {pid: process group} over the whole run
    llm_gpu_index(samples)             index of the GPU that runs the 'llm' process group
    series(samples, i0, i1, clk, gpu_index, t_ref)
                                       one row per sample i0..i1: rates from the sample before
"""
from pathlib import Path

from agent_state_profiler.analysis.run_files import read_json_lines

GROUPS = ('memory', 'llm', 'embed', 'runner')
GB, MB = 2 ** 30, 1e6
KB = 1024                      # NVML reports PCIe throughput in KiB/s
NS_PER_S = 1e9


def samples(run):
    """(res_sample records, the last res_meta record) of the run's resources.jsonl."""
    path = Path(run) / 'resources.jsonl'
    out, meta = [], {}
    if not path.exists():
        return out, meta
    for r in read_json_lines(path):
        if r.get('kind') == 'res_sample':
            out.append(r)
        elif r.get('kind') == 'res_meta':
            meta = r
    return out, meta


def pid_groups(S):
    """{pid (str): process group} from every sample."""
    groups = {}
    for r in S:
        for pid, proc in (r.get('procs') or {}).items():
            if proc.get('group'):
                groups[str(pid)] = proc['group']
    return groups


def llm_gpu_index(S):
    """Index of the GPU holding memory of an 'llm' process, from the first sample that shows one."""
    for r in S:
        llm_pids = {str(pid) for pid, proc in (r.get('procs') or {}).items() if proc.get('group') == 'llm'}
        for g in r.get('gpu') or []:
            if llm_pids & {str(k) for k in (g.get('procs') or {})}:
                if g['index'] is not None:
                    return g['index']
                break
    return None


def _pcie_mbs(kbps):
    return round((kbps or 0) * KB / MB, 1) if kbps is not None else None


def _gpu_row(r, g):
    """Utilization, memory, power, clock and PCIe of GPU g, plus its memory per process group."""
    pids_by_group = {}
    for pid, proc in (r.get('procs') or {}).items():
        pids_by_group.setdefault(proc.get('group'), set()).add(str(pid))
    gpu_mem_by_pid = {str(k): v for k, v in (g.get('procs') or {}).items()}
    return dict(util=g.get('util'), mem_util=g.get('mem_util'),
                mem_gb=round((g.get('mem_used') or 0) / GB, 2),
                power_w=round((g.get('power_mw') or 0) / 1e3), sm_mhz=g.get('sm_clock'),
                pcie_rx_mbs=_pcie_mbs(g.get('pcie_rx_kbps')),
                pcie_tx_mbs=_pcie_mbs(g.get('pcie_tx_kbps')),
                by_group_gb={group: round(sum(gpu_mem_by_pid.get(pid, 0) for pid in pids) / GB, 2)
                             for group, pids in pids_by_group.items() if any(pid in gpu_mem_by_pid for pid in pids)})


def _vllm_row(r):
    v = (r.get('vllm') or {}).get('llm') or {}
    return dict(running=v.get('num_requests_running'), waiting=v.get('num_requests_waiting'),
                kv_pct=round(100 * (v.get('kv_cache_usage_perc') or 0), 2))


def _rate(now, prev, field, dt):
    """Per-second increase of a counter summed over the processes present in both samples."""
    return sum(max(0, now[k].get(field, 0) - prev[k].get(field, 0)) for k in now if k in prev) / dt


def _group_rows(r, p, dt, clk):
    """Per process group: CPU %, RSS / PSS, page-fault rates, IPC and approximate DRAM traffic."""
    rows = {}
    for name in GROUPS:
        current = [proc for proc in (r.get('procs') or {}).values() if proc.get('group') == name]
        if not current:
            continue
        prev = {pid: proc for pid, proc in (p.get('procs') or {}).items() if proc.get('group') == name}
        now = {pid: proc for pid, proc in (r.get('procs') or {}).items() if proc.get('group') == name}
        hw = (r.get('hw') or {}).get(name) or {}
        rows[name] = dict(cpu_pct=round(100 * (_rate(now, prev, 'utime', dt) + _rate(now, prev, 'stime', dt)) / clk, 1),
                          rss_gb=round(sum(x.get('rss', 0) for x in current) / GB, 2),
                          pss_gb=round(sum(x.get('pss', 0) for x in current) / GB, 2) if any('pss' in x for x in current) else None,
                          minflt_s=round(_rate(now, prev, 'minflt', dt)), majflt_s=round(_rate(now, prev, 'majflt', dt)),
                          ipc=hw.get('ipc'),
                          dram_mbs=round(hw.get('approx_llc_miss_bytes', 0) / dt / MB, 1) if hw else None)
    return rows


def _node_row(r):
    meminfo, cgroup = r.get('meminfo') or {}, r.get('cgroup') or {}
    return dict(avail_gb=round(meminfo.get('MemAvailable', 0) / GB, 1), cached_gb=round(meminfo.get('Cached', 0) / GB, 1),
                cgroup_gb=round((cgroup.get('current') or 0) / GB, 2))


def series(S, i0, i1, clk, gpu_idx, t_ref):
    """Rates from consecutive samples S[i0-1..i1], times relative to t_ref (ns)."""
    rows = []
    for i in range(max(1, i0), min(len(S), i1 + 1)):
        r, p = S[i], S[i - 1]
        dt = (r['mono_ns'] - p['mono_ns']) / NS_PER_S or 1.0
        row = dict(t=round((r['mono_ns'] - t_ref) / NS_PER_S, 2))
        g = next((x for x in r.get('gpu') or [] if x.get('index') == gpu_idx), None)
        if g:
            row['gpu'] = _gpu_row(r, g)
        row['vllm'] = _vllm_row(r)
        row['groups'] = _group_rows(r, p, dt, clk)
        row['node'] = _node_row(r)
        rows.append(row)
    return rows
