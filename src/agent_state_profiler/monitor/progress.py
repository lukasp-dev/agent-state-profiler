"""Live, human-readable progress log for a run: $ASP_OUT/progress.log.

trace-*.jsonl is complete but only readable after the run. progress.log answers
"what exactly is the job doing at this moment?" while it runs, at a fixed cadence.

Two kinds of lines:

  event lines  one line when each traced action starts (>) / ends (<) / fails (!),
               written by the process that ran it (runner, memory, env), with
               step/turn, duration, and for LLM calls tokens, tok/s, finish reason.

  tick blocks  every ASP_TICK_S seconds (default 10), from job start to teardown,
               written by `progress sample`. Each tick is a snapshot of that moment:
                 now   what every traced process is inside right now (its action stack,
                       outermost > innermost, with time spent so far), or, before any
                       traced process exists, the job phase and the last vLLM log line;
                 llm   vLLM running/waiting requests, generation and prefill tok/s over
                       the last tick, KV-cache use; GPU util / memory / power;
                 proc  CPU% per job process group over the last tick, process states,
                       and for any process blocked in the kernel (state D: usually disk
                       or shared-filesystem I/O) the kernel function it waits in;
                 hw    GPU temperature, SM/memory clocks, memory-controller busy %, PCIe
                       rx/tx and active clock-throttle reasons; job cgroup memory, node
                       available memory and swap; RSS and file I/O (read/write MB/s,
                       all filesystems incl. network ones) per process group; node CPU
                       usr/sys/iowait % and busy cores; local block-device and network
                       interface throughput. Anything unavailable on the node is omitted.

Every traced process keeps its current action stack in $ASP_NOW_DIR/<pid>.json
(default $ASP_OUT/.now), rewritten at most once a second when it changes; the
sampler reads those files at each tick.

    tail -f <run dir>/progress.log
    grep ' now ' <run dir>/progress.log        # one line per tick: what was running
"""
import json, os, sys, time, threading
from pathlib import Path

TICK = float(os.environ.get('ASP_TICK_S', '10'))
_lock = threading.Lock()
_inflight = {}          # action_id -> dict(t0, op, where, parent, detail)
_dirty = threading.Event()
_thread = None
# Frequent or nested operations: no start line, and an end line only when slow (>= 5 s).
# They still appear in the tick snapshot while they run.
# Short names for the tick snapshot.
ALIAS = {'LLM.chat.completions.create': 'LLM', 'agent.generate_action': 'agent',
         'environment.http': 'env.http', 'webshop.runtime.step': 'runtime.step'}
QUIET = ('qdrant.', 'embedding.', 'mem0.embed', 'webshop.runtime.', 'agent.retain_turn', 'mem0._add_to_vector_store')


def _out():
    out = os.environ.get('ASP_OUT')
    return Path(out) if out else None


def _now_dir():
    d = os.environ.get('ASP_NOW_DIR')
    if d:
        return Path(d)
    out = _out()
    return out / '.now' if out else None


def write(role, text, when=None):
    out = _out()
    if out is None:
        return
    stamp = time.strftime('%m-%d %H:%M:%S', time.localtime(when))
    lines = ''.join(f"{stamp} {role:<6} {t}\n" for t in text.split('\n'))
    try:
        with _lock, (out / 'progress.log').open('a') as f:
            f.write(lines)
    except OSError:
        pass


def _role():
    return os.environ.get('ASP_PROC') or Path(sys.argv[0]).stem[:6] or 'py'


def _where(ctx):
    if not isinstance(ctx, dict):
        return ''
    s, t = ctx.get('episode_step'), ctx.get('turn_idx')
    if s is None and t is None:
        return ''
    return f"s{s}" + (f"/t{t}" if t is not None else '') + ' '


def _short(v, n=60):
    v = ' '.join(str(v).split())
    return v if len(v) <= n else v[:n - 1] + '…'


def _brief(op, rec):
    """Few-word detail shown in the tick snapshot."""
    args, kw = rec.get('args') or [], rec.get('kwargs') or {}
    if op.startswith('LLM.'):
        msgs = kw.get('messages') or []
        chars = sum(len(str(m.get('content', ''))) for m in msgs if isinstance(m, dict))
        return f"~{chars // 4}tok in"
    if op in ('memory.http', 'environment.http') and args:
        return str(args[0]).rsplit('/', 1)[-1]
    if op == 'webshop.step' and args:
        return _short(args[0], 30)
    return ''


def _start_detail(op, rec):
    args, kw = rec.get('args') or [], rec.get('kwargs') or {}
    if op.startswith('LLM.'):
        msgs = kw.get('messages') or []
        chars = sum(len(str(m.get('content', ''))) for m in msgs if isinstance(m, dict))
        return f"model={kw.get('model')} msgs={len(msgs)} prompt~{chars // 4}tok max={kw.get('max_tokens')}"
    if op in ('memory.http', 'environment.http') and args:
        return f"{args[0]}"
    if op == 'webshop.step' and args:
        return _short(args[0])
    if op == 'mem0.add':
        msgs = kw.get('messages') or []
        return f"msgs={len(msgs) if isinstance(msgs, list) else 1} chars={len(str(msgs))}"
    return ''


def _end_detail(op, rec, dt):
    res = rec.get('result')
    if op.startswith('LLM.') and isinstance(res, dict):
        u = res.get('usage') or {}
        ch = (res.get('choices') or [{}])[0]
        gen = u.get('completion_tokens') or 0
        return (f"prompt={u.get('prompt_tokens')} gen={gen} {gen / dt if dt else 0:.1f}tok/s "
                f"finish={ch.get('finish_reason')}")
    if op == 'agent.generate_action' and res is not None:
        return 'action=' + _short(res.get('action') if isinstance(res, dict) else res)
    return ''


def on_event(rec):
    """Called by trace.event() with the record it just wrote."""
    try:
        kind = rec.get('kind')
        when = rec.get('time_ns', time.time_ns()) / 1e9
        if kind == 'action_start':
            op = rec.get('operation', '?')
            where = _where(rec.get('context'))
            detail = _start_detail(op, rec)
            _inflight[rec['action_id']] = dict(aid=rec['action_id'], t0=when, op=op, where=where.strip(),
                                               parent=rec.get('parent_action_id'), detail=_brief(op, rec))
            _mark_dirty()
            if not op.startswith(QUIET):
                write(_role(), f"> {where}{op} {detail}".rstrip(), when)
        elif kind in ('action_end', 'action_error'):
            st = _inflight.pop(rec.get('action_id'), None)
            if st is None:
                return
            _mark_dirty()
            op, where, dt = st['op'], st['where'] + ' ' if st['where'] else '', when - st['t0']
            if kind == 'action_error':
                write(_role(), f"! {where}{op} {dt:.1f}s ERROR {_short(rec.get('error'), 160)}", when)
            elif not op.startswith(QUIET) or dt >= 5:
                write(_role(), f"< {where}{op} {dt:.1f}s {_end_detail(op, rec, dt)}".rstrip(), when)
        elif kind in ('session_start', 'session_end', 'episode_start', 'episode_end', 'episode_error'):
            extra = rec.get('step') if 'step' in rec else rec.get('status') or rec.get('error') or ''
            write(_role(), f"= {kind} {_short(extra, 120)}".rstrip(), when)
    except Exception as e:      # progress output must never break a run
        write(_role(), f"progress hook error: {e!r}")


# ------------------------------------------------- per-process "now" state file
def _mark_dirty():
    global _thread
    _dirty.set()
    if _thread is None:
        _thread = threading.Thread(target=_state_writer, name='asp-progress', daemon=True)
        _thread.start()


def _state_writer():
    d = _now_dir()
    if d is None:
        return
    d.mkdir(parents=True, exist_ok=True)
    path, tmp = d / f'{os.getpid()}.json', d / f'.{os.getpid()}.tmp'
    while True:
        _dirty.wait()
        _dirty.clear()
        state = {'role': _role(), 'pid': os.getpid(), 'actions': list(_inflight.values())}
        try:
            tmp.write_text(json.dumps(state))
            os.replace(tmp, path)
        except OSError:
            pass
        time.sleep(1.0)         # at most one rewrite a second


def _stack_text(actions, now):
    """Action stack(s) of one process, outermost > innermost, with time so far."""
    if not actions:
        return 'idle'
    ids = {a['aid'] for a in actions}
    kids = {}
    for a in actions:
        kids.setdefault(a.get('parent'), []).append(a)
    # One chain per root (an action whose parent is not in flight here, e.g. one request
    # thread of a server), followed down through the most recently started child.
    chains = []
    for root in sorted((a for a in actions if a.get('parent') not in ids), key=lambda a: a['t0']):
        ch = [root]
        while kids.get(ch[-1]['aid']):
            ch.append(max(kids[ch[-1]['aid']], key=lambda a: a['t0']))
        chains.append(ch)
    out = []
    for ch in chains:
        where = next((a['where'] for a in ch if a.get('where')), '')
        parts = [f"{ALIAS.get(a['op'], a['op'])}{' ' + a['detail'] if a.get('detail') else ''} {now - a['t0']:.0f}s"
                 for a in ch]
        out.append((where + ' ' if where else '') + ' > '.join(parts))
    return ' ; '.join(out)


# ---------------------------------------------------------------- sampler
def _metrics(url):
    import urllib.request
    vals = {}
    with urllib.request.urlopen(url, timeout=3) as r:
        for line in r.read().decode().splitlines():
            if line.startswith('#') or ' ' not in line:
                continue
            name, val = line.rsplit(' ', 1)
            base = name.split('{', 1)[0]
            try:
                vals[base] = vals.get(base, 0.0) + float(val)
            except ValueError:
                pass
    return vals


def _gpu():
    import subprocess
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5).stdout
        return ' '.join(f"gpu{i} {u.strip()}% {float(m) / 1024:.0f}GiB {float(p):.0f}W"
                        for i, (u, m, p) in enumerate(l.split(',') for l in out.strip().splitlines()))
    except Exception:
        return 'gpu ?'


_PAGE = os.sysconf('SC_PAGE_SIZE')
# NVML clocks-event (throttle) reason bits; 0x1 (idle) and 0x2 (app clocks) are not throttling.
_THROTTLE = {0x4: 'sw-power', 0x8: 'hw-slowdown', 0x10: 'sync-boost', 0x20: 'sw-thermal',
             0x40: 'hw-thermal', 0x80: 'power-brake', 0x100: 'display-clock'}


class _HW:
    """Hardware counters for the `hw` tick line; rates are over the last tick."""

    def __init__(self):
        self.prev = {}
        self.nvml = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nvml = pynvml
        except Exception:
            pass

    def _rate(self, key, value, dt):
        old = self.prev.get(key)
        self.prev[key] = value
        return None if old is None or value < old else (value - old) / dt

    def gpu(self, dt):
        nv = self.nvml
        if nv is None:
            return self._gpu_smi()
        parts = []
        try:
            n = nv.nvmlDeviceGetCount()
        except Exception:
            return None
        for i in range(n):
            try:
                h = nv.nvmlDeviceGetHandleByIndex(i)
                f = [f"gpu{i}"]
                for fn in (lambda: f"{nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)}C",
                           lambda: f"sm {nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)}MHz",
                           lambda: f"mem {nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM)}MHz",
                           lambda: f"membusy {nv.nvmlDeviceGetUtilizationRates(h).memory}%",
                           lambda: (f"pcie rx {nv.nvmlDeviceGetPcieThroughput(h, nv.NVML_PCIE_UTIL_RX_BYTES) / 1024:.0f}"
                                    f" tx {nv.nvmlDeviceGetPcieThroughput(h, nv.NVML_PCIE_UTIL_TX_BYTES) / 1024:.0f}MB/s")):
                    try:
                        f.append(fn())
                    except Exception:
                        pass
                try:
                    get = getattr(nv, 'nvmlDeviceGetCurrentClocksEventReasons', None) or \
                        nv.nvmlDeviceGetCurrentClocksThrottleReasons
                    bits = get(h)
                    why = [name for b, name in _THROTTLE.items() if bits & b]
                    f.append('throttle=' + (','.join(why) or 'none'))
                except Exception:
                    pass
                parts.append(' '.join(f))
            except Exception:
                parts.append(f"gpu{i} ?")
        return ' '.join(parts)

    def _gpu_smi(self):
        import subprocess
        try:
            out = subprocess.run(['nvidia-smi', '--query-gpu=temperature.gpu,clocks.sm,clocks.mem,utilization.memory',
                                  '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5).stdout
            return ' '.join(f"gpu{i} {t.strip()}C sm {s.strip()}MHz mem {m.strip()}MHz membusy {u.strip()}%"
                            for i, (t, s, m, u) in enumerate(l.split(',') for l in out.strip().splitlines()))
        except Exception:
            return None

    def mem(self):
        f = []
        try:
            cg = open('/proc/self/cgroup').read().splitlines()
            path = next(l.split(':', 2)[2] for l in cg if l.startswith('0::'))
            base = Path('/sys/fs/cgroup') / path.lstrip('/')
            # walk up to the first ancestor with a memory limit (the Slurm job/step cgroup)
            for d in [base, *base.parents]:
                mx, cur = d / 'memory.max', d / 'memory.current'
                if mx.exists() and cur.exists() and mx.read_text().strip() != 'max':
                    f.append(f"cgroup {int(cur.read_text()) / 2**30:.1f}/{int(mx.read_text()) / 2**30:.0f}GiB")
                    break
                if d == Path('/sys/fs/cgroup'):
                    break
        except Exception:
            pass
        try:
            mi = {l.split(':')[0]: int(l.split()[1]) for l in open('/proc/meminfo')}
            f.append(f"node avail {mi['MemAvailable'] / 2**20:.0f}GiB")
            f.append(f"swap {(mi['SwapTotal'] - mi['SwapFree']) / 2**20:.1f}GiB")
        except Exception:
            pass
        return ' '.join(f) or None

    def cpu(self, dt):
        try:
            lines = [l.split() for l in open('/proc/stat') if l.startswith('cpu')]
        except OSError:
            return None
        out, busy = None, 0
        for l in lines:
            v = [int(x) for x in l[1:9]]
            tot, idle = sum(v), v[3] + v[4]
            old = self.prev.get(('cpu', l[0]))
            self.prev[('cpu', l[0])] = v
            if old is None or tot <= sum(old):
                continue
            d = [a - b for a, b in zip(v, old)]
            T = sum(d)
            if l[0] == 'cpu':
                out = f"cpu usr {(d[0] + d[1]) / T * 100:.0f}% sys {(d[2] + d[5] + d[6]) / T * 100:.0f}% iowait {d[4] / T * 100:.0f}%"
                if d[7]:
                    out += f" steal {d[7] / T * 100:.0f}%"
            elif (T - d[3] - d[4]) / T > 0.9:
                busy += 1
        if out:
            out += f" busy-cores {busy}/{len(lines) - 1}"
        return out

    def disk(self, dt):
        f = []
        try:
            for l in open('/proc/diskstats'):
                x = l.split()
                dev = x[2]
                if dev.startswith(('loop', 'ram', 'zram', 'sr')):
                    continue
                if not os.path.exists(f'/sys/block/{dev}'):      # skip partitions
                    continue
                r = self._rate(('dr', dev), int(x[5]) * 512, dt)
                w = self._rate(('dw', dev), int(x[9]) * 512, dt)
                if r is not None and (r + w) >= 0.1 * 2**20:
                    f.append(f"{dev} r {r / 2**20:.1f} w {w / 2**20:.1f}MB/s")
        except OSError:
            return None
        return 'disk ' + (' '.join(f) if f else 'idle')

    def net(self, dt):
        f = []
        try:
            for l in list(open('/proc/net/dev'))[2:]:
                name, data = l.split(':', 1)
                name, x = name.strip(), data.split()
                if name == 'lo':
                    continue
                r = self._rate(('nr', name), int(x[0]), dt)
                t = self._rate(('nt', name), int(x[8]), dt)
                if r is not None and (r + t) >= 0.1 * 2**20:
                    f.append(f"{name} rx {r / 2**20:.1f} tx {t / 2**20:.1f}MB/s")
        except OSError:
            return None
        return 'net ' + (' '.join(f) if f else 'idle')

    def proc_io(self, pids_by_group, dt):
        """Per group: RSS, and read/write MB/s from /proc/<pid>/io read_bytes/write_bytes
        (bytes that reached storage: local disks and shared filesystems; page-cache hits
        and socket/pipe traffic are not counted)."""
        f = []
        for g, (pids, rss) in pids_by_group.items():
            rb = wb = 0
            for pid in pids:
                try:
                    io = dict(l.split(': ') for l in open(f'/proc/{pid}/io').read().splitlines())
                    rb += int(io['read_bytes'])
                    wb += int(io['write_bytes'])
                except (OSError, ValueError, KeyError):
                    pass
            # per-group counters drop when a process exits; _rate treats that as unknown
            r = self._rate(('pr', g), rb, dt)
            w = self._rate(('pw', g), wb, dt)
            s = f"{g} {rss / 2**30:.1f}G"
            if r is not None and (r + w) >= 0.1 * 2**20:
                s += f" io r {r / 2**20:.1f} w {w / 2**20:.1f}MB/s"
            f.append(s)
        return ('rss ' + ' '.join(f)) if f else None


def _last_log_line(path, n=110):
    try:
        with open(path, 'rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 8192))
            lines = [l for l in f.read().decode(errors='replace').splitlines() if l.strip()]
    except OSError:
        return None
    if not lines:
        return None
    line = lines[-1]
    # drop "(EngineCore pid=123) INFO 11-20 12:02:23 [file.py:12] "
    import re
    line = re.sub(r'^\(\w+ pid=\d+\)\s*', '', line)
    line = re.sub(r'^(INFO|WARNING|ERROR|DEBUG)\s+\d\d-\d\d \d\d:\d\d:\d\d\s+\[[^\]]+\]\s*', r'\1 ', line)
    return _short(line, n)


def _proc_tree(root):
    """pid -> [ppid, cmdline, state, utime+stime ticks, rss bytes] for root and its descendants."""
    procs = {}
    for p in os.listdir('/proc'):
        if not p.isdigit():
            continue
        try:
            stat = open(f'/proc/{p}/stat').read()
            rest = stat[stat.rindex(')') + 2:].split()
            state, ppid, cpu = rest[0], int(rest[1]), int(rest[11]) + int(rest[12])
            procs[int(p)] = [ppid, None, state, cpu, int(rest[21]) * _PAGE]
        except (OSError, ValueError, IndexError):
            pass
    children = {}
    for pid, (ppid, *_r) in procs.items():
        children.setdefault(ppid, []).append(pid)
    tree, todo = {}, [root]
    while todo:
        pid = todo.pop()
        if pid not in procs:
            continue
        tree[pid] = procs[pid]
        todo.extend(children.get(pid, []))
    for pid, v in tree.items():
        try:
            v[1] = open(f'/proc/{pid}/cmdline', 'rb').read().replace(b'\0', b' ').decode(errors='replace')
        except OSError:
            v[1] = ''
    return tree


def _label(pid, cmd, llm_port, embed_port):
    if 'progress' in cmd and 'sample' in cmd:
        return 'sample'
    if 'vllm' in cmd and 'asp-labeler/' in cmd:     # run-time taxonomy labeler (lib.sh start_labeler)
        return 'labeler'
    if 'vllm' in cmd and f'--port {embed_port}' in cmd:
        return 'embed'
    if 'vllm' in cmd and f'--port {llm_port}' in cmd:
        return 'llm'
    for key, name in (('launch_lite', 'webshop'), ('java', 'java'), ('trace_shopping', 'runner'),
                      ('shopping.run', 'runner'), ('ama_bench', 'runner'),
                      ('service_entry.py memory', 'memory'), ('services memory', 'memory'),
                      ('service_entry.py env', 'env'), ('services env', 'env')):
        if key in cmd:
            return name
    try:        # otherwise the role the job script gave it (inherited by its children)
        for kv in open(f'/proc/{pid}/environ', 'rb').read().split(b'\0'):
            if kv.startswith(b'ASP_PROC='):
                return kv[9:].decode()
    except OSError:
        pass
    return None


def sample(llm_port, embed_port, root_pid):
    os.environ.setdefault('ASP_PROC', 'tick')
    out = _out()
    hz = os.sysconf('SC_CLK_TCK')
    prev_m = prev_cpu = None
    prev_t = time.time()
    hwc = _HW()
    while True:
        t = time.time()
        dt = max(1e-3, t - prev_t)
        lines = []
        # --- now: what each traced process is inside
        states = []
        d = _now_dir()
        if d and d.is_dir():
            for f in d.glob('*.json'):
                try:
                    s = json.loads(f.read_text())
                    os.kill(s['pid'], 0)
                    states.append(s)
                except ProcessLookupError:
                    f.unlink(missing_ok=True)       # process exited
                except (OSError, ValueError, KeyError):
                    pass
        if states:
            order = {'runner': 0, 'memory': 1, 'env': 2}
            parts = [f"{s['role']}: {_stack_text(s['actions'], t)}"
                     for s in sorted(states, key=lambda s: order.get(s['role'], 9))]
            lines.append('now  ' + ' | '.join(parts))
        else:
            ph = None       # latest job-phase line written by the job script
            try:
                for l in reversed((out / 'progress.log').read_text().splitlines()[-200:]):
                    if l[15:21].strip() == 'job':
                        ph = l[22:]
                        break
            except (OSError, AttributeError, TypeError):
                pass
            lines.append('now  phase: ' + (ph or '?'))
            for name in ('vllm.log', 'vllm-embed.log'):
                last = _last_log_line(out / name) if out else None
                if last:
                    lines.append(f"     {name}: {last}")
        # --- llm + gpu
        try:
            m = _metrics(f'http://127.0.0.1:{llm_port}/metrics')
            g = lambda *names: next((m[n] for n in names if n in m), 0.0)
            gen, pre = g('vllm:generation_tokens_total'), g('vllm:prompt_tokens_total')
            rate = ''
            if prev_m:
                rate = f" gen {(gen - prev_m[0]) / dt:.1f}tok/s prefill {(pre - prev_m[1]) / dt:.0f}tok/s"
            prev_m = (gen, pre)
            kv = g('vllm:kv_cache_usage_perc', 'vllm:gpu_cache_usage_perc') * 100
            llm = (f"run={g('vllm:num_requests_running'):.0f} wait={g('vllm:num_requests_waiting'):.0f}"
                   f"{rate} kv={kv:.0f}%")
        except Exception:
            llm, prev_m = 'not serving', None
        lines.append(f"llm  {llm} | {_gpu()} | load {os.getloadavg()[0]:.1f}")
        # --- processes: cpu% per group, states, D-state wait channels
        if root_pid:
            tree = _proc_tree(root_pid)
            groups, labels = {}, {}

            def label_of(pid):
                if pid in labels:
                    return labels[pid]
                ppid, cmd = tree[pid][0], tree[pid][1]
                lab = _label(pid, cmd, llm_port, embed_port)
                if lab is None:
                    lab = label_of(ppid) if ppid in tree and ppid != root_pid else 'job'
                labels[pid] = lab
                return lab

            cpu_now = {pid: v[3] for pid, v in tree.items()}
            blocked = []
            io_groups = {}
            for pid, (ppid, cmd, state, cpu, rss) in tree.items():
                lab = label_of(pid)
                if lab == 'sample':
                    continue
                ig = io_groups.setdefault(lab, [[], 0])
                ig[0].append(pid)
                ig[1] += rss
                gr = groups.setdefault(lab, [0.0, set()])
                if prev_cpu and pid in prev_cpu:
                    gr[0] += (cpu - prev_cpu[pid]) / hz / dt * 100
                gr[1].add(state)
                if state == 'D':
                    try:
                        wchan = open(f'/proc/{pid}/wchan').read().strip() or '?'
                    except OSError:
                        wchan = '?'
                    blocked.append(f"{lab}:{pid}@{wchan}")
            prev_cpu = cpu_now
            order = ['llm', 'embed', 'runner', 'memory', 'env', 'webshop', 'java', 'job']
            parts = [f"{k} {groups[k][0]:.0f}%{''.join(sorted(groups[k][1] - {'S'}))}"
                     for k in sorted(groups, key=lambda k: order.index(k) if k in order else 99)]
            proc = 'proc ' + ' '.join(parts)
            if blocked:
                proc += ' | D(blocked): ' + ' '.join(blocked[:6])
            lines.append(proc)
        else:
            io_groups = {}
        order = ['llm', 'embed', 'runner', 'memory', 'env', 'webshop', 'java', 'job']
        io_groups = dict(sorted(io_groups.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else 99))
        hw = []
        for fn in (lambda: hwc.gpu(dt), hwc.mem, lambda: hwc.proc_io(io_groups, dt),
                   lambda: hwc.cpu(dt), lambda: hwc.disk(dt), lambda: hwc.net(dt)):
            try:
                v = fn()
            except Exception:
                v = None
            if v:
                hw.append(v)
        if hw:
            lines.append('hw   ' + ' | '.join(hw))
        prev_t = t
        write('tick', '\n'.join(lines), t)
        time.sleep(max(0.5, TICK - (time.time() - t)))


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sample', help='write a tick block every ASP_TICK_S s')
    s.add_argument('--port', type=int, default=int(os.environ.get('ASP_LLM_PORT', '18080')), help='LLM vLLM port')
    s.add_argument('--embed-port', type=int, default=int(os.environ.get('ASP_EMBED_PORT', '18081')))
    s.add_argument('--root-pid', type=int, default=os.getppid(),
                   help='job shell pid; its process tree is reported (default: parent)')
    a = ap.parse_args()
    sample(a.port, a.embed_port, a.root_pid)


if __name__ == '__main__':
    main()
