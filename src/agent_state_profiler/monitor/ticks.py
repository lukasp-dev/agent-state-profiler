"""The tick blocks of progress.log: every ASP_TICK_S seconds, a snapshot of the job.

Runs as its own process beside the job, from job start to teardown (scripts/lib.sh):

    python -m agent_state_profiler.monitor.progress sample --port 18080 --root-pid <job shell pid>

A tick block (see progress.py for what each line holds):

    12-24 10:31:02 tick   now  runner: s2/t5 agent 12s > LLM ~9000tok in 12s | memory: idle
    12-24 10:31:02 tick   llm  run=1 wait=0 gen 41.2tok/s prefill 0tok/s kv=3% | gpu0 97% 120GiB 650W | load 3.1
    12-24 10:31:02 tick   proc llm 101% runner 2% memory 0% job 0%
    12-24 10:31:02 tick   hw   gpu0 61C sm 1980MHz ... | cgroup 80.1/500GiB node avail 1700GiB swap 0.0GiB | ...
"""
import json
import os
import re
import subprocess
import time

from agent_state_profiler.monitor import progress
from agent_state_profiler.monitor.processes import ProcessGroups, full_scan_tree, group_rank
from agent_state_profiler.monitor.prometheus import scrape
from agent_state_profiler.monitor.tick_hardware import TickHardware

METRICS_TIMEOUT_S = 3
MIN_SLEEP_S = 0.5
MAX_BLOCKED_SHOWN = 6
ROLE_ORDER = {'runner': 0, 'memory': 1, 'env': 2}
VLLM_LOGS = ('vllm.log', 'vllm-embed.log')
LOG_TAIL_BYTES = 8192
PHASE_LOOKBACK_LINES = 200


# ----------------------------------------------------------------------------- now
def stack_text(actions, now):
    """Action stack(s) of one process, outermost > innermost, with time so far."""
    if not actions:
        return 'idle'
    in_flight = {a['aid'] for a in actions}
    children = {}
    for action in actions:
        children.setdefault(action.get('parent'), []).append(action)
    # One chain per root (an action whose parent is not in flight here, e.g. one request
    # thread of a server), followed down through the most recently started child.
    chains = []
    roots = sorted((a for a in actions if a.get('parent') not in in_flight), key=lambda a: a['t0'])
    for root in roots:
        chain = [root]
        while children.get(chain[-1]['aid']):
            chain.append(max(children[chain[-1]['aid']], key=lambda a: a['t0']))
        chains.append(chain)
    texts = []
    for chain in chains:
        where = next((a['where'] for a in chain if a.get('where')), '')
        steps = [f"{progress.ALIAS.get(a['op'], a['op'])}{' ' + a['detail'] if a.get('detail') else ''} "
                 f"{now - a['t0']:.0f}s" for a in chain]
        texts.append((where + ' ' if where else '') + ' > '.join(steps))
    return ' ; '.join(texts)


def _live_process_states():
    """The "now" files of traced processes that still run (files of exited ones are removed)."""
    states = []
    directory = progress.now_dir()
    if not (directory and directory.is_dir()):
        return states
    for path in directory.glob('*.json'):
        try:
            state = json.loads(path.read_text())
            os.kill(state['pid'], 0)
            states.append(state)
        except ProcessLookupError:
            path.unlink(missing_ok=True)       # process exited
        except (OSError, ValueError, KeyError):
            pass
    return states


def _job_phase(out):
    """Latest job-phase line the job script wrote into progress.log (role 'job')."""
    try:
        for line in reversed((out / 'progress.log').read_text().splitlines()[-PHASE_LOOKBACK_LINES:]):
            if line[15:21].strip() == 'job':
                return line[22:]
    except (OSError, AttributeError, TypeError):
        pass
    return None


def last_log_line(path, limit=110):
    """Last non-empty line of a log file, without vLLM's process / level / source prefix."""
    try:
        with open(path, 'rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - LOG_TAIL_BYTES))
            lines = [line for line in f.read().decode(errors='replace').splitlines() if line.strip()]
    except OSError:
        return None
    if not lines:
        return None
    line = lines[-1]
    # drop "(EngineCore pid=123) INFO 11-20 12:02:23 [file.py:12] "
    line = re.sub(r'^\(\w+ pid=\d+\)\s*', '', line)
    line = re.sub(r'^(INFO|WARNING|ERROR|DEBUG)\s+\d\d-\d\d \d\d:\d\d:\d\d\s+\[[^\]]+\]\s*', r'\1 ', line)
    return progress.short(line, limit)


def now_lines(out, now):
    states = _live_process_states()
    if states:
        parts = [f"{state['role']}: {stack_text(state['actions'], now)}"
                 for state in sorted(states, key=lambda s: ROLE_ORDER.get(s['role'], 9))]
        return ['now  ' + ' | '.join(parts)]
    lines = ['now  phase: ' + (_job_phase(out) or '?')]
    for name in VLLM_LOGS:
        last = last_log_line(out / name) if out else None
        if last:
            lines.append(f"     {name}: {last}")
    return lines


# ----------------------------------------------------------------------------- llm
def gpu_summary():
    """'gpu<i> <util>% <mem>GiB <power>W' for every GPU, from nvidia-smi."""
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5).stdout
        rows = [line.split(',') for line in out.strip().splitlines()]
        return ' '.join(f"gpu{i} {util.strip()}% {float(mem) / 1024:.0f}GiB {float(power):.0f}W"
                        for i, (util, mem, power) in enumerate(rows))
    except Exception:
        return 'gpu ?'


class LlmLine:
    """vLLM request counts, token rates over the last tick and KV-cache use."""

    def __init__(self, llm_port):
        self.url = f'http://127.0.0.1:{llm_port}/metrics'
        self.previous_tokens = None          # (generated, prompt) at the last tick

    def text(self, dt):
        try:
            metrics = scrape(self.url, METRICS_TIMEOUT_S)

            def value(*names):
                return next((metrics[n] for n in names if n in metrics), 0.0)
            generated, prompt = value('vllm:generation_tokens_total'), value('vllm:prompt_tokens_total')
            rate = ''
            if self.previous_tokens:
                rate = (f" gen {(generated - self.previous_tokens[0]) / dt:.1f}tok/s"
                        f" prefill {(prompt - self.previous_tokens[1]) / dt:.0f}tok/s")
            self.previous_tokens = (generated, prompt)
            kv_cache = value('vllm:kv_cache_usage_perc', 'vllm:gpu_cache_usage_perc') * 100
            llm = (f"run={value('vllm:num_requests_running'):.0f} wait={value('vllm:num_requests_waiting'):.0f}"
                   f"{rate} kv={kv_cache:.0f}%")
        except Exception:
            llm, self.previous_tokens = 'not serving', None
        return f"llm  {llm} | {gpu_summary()} | load {os.getloadavg()[0]:.1f}"


# ---------------------------------------------------------------------------- proc
class ProcLine:
    """CPU% per process group over the last tick, process states, blocked processes."""

    def __init__(self, root_pid, llm_port, embed_port):
        self.root_pid, self.llm_port, self.embed_port = root_pid, llm_port, embed_port
        self.ticks_per_s = os.sysconf('SC_CLK_TCK')
        self.previous_cpu = None             # pid -> utime+stime ticks at the last tick

    def text(self, dt):
        """(proc line, {group: [pids, rss bytes]} for the hw line's per-group I/O)."""
        tree = full_scan_tree(self.root_pid)
        groups_of = ProcessGroups(tree, self.root_pid, self.llm_port, self.embed_port)
        cpu_and_states, io_groups, blocked = {}, {}, []
        for pid, (ppid, cmd, state, cpu_ticks, rss) in tree.items():
            group = groups_of.of(pid)
            if group == 'sample':
                continue
            io_group = io_groups.setdefault(group, [[], 0])
            io_group[0].append(pid)
            io_group[1] += rss
            usage = cpu_and_states.setdefault(group, [0.0, set()])
            if self.previous_cpu and pid in self.previous_cpu:
                usage[0] += (cpu_ticks - self.previous_cpu[pid]) / self.ticks_per_s / dt * 100
            usage[1].add(state)
            if state == 'D':
                blocked.append(f"{group}:{pid}@{_wait_channel(pid)}")
        self.previous_cpu = {pid: info[3] for pid, info in tree.items()}
        parts = [f"{group} {cpu_and_states[group][0]:.0f}%{''.join(sorted(cpu_and_states[group][1] - {'S'}))}"
                 for group in sorted(cpu_and_states, key=group_rank)]
        line = 'proc ' + ' '.join(parts)
        if blocked:
            line += ' | D(blocked): ' + ' '.join(blocked[:MAX_BLOCKED_SHOWN])
        return line, io_groups


def _wait_channel(pid):
    """Kernel function a blocked process waits in."""
    try:
        with open(f'/proc/{pid}/wchan') as f:
            return f.read().strip() or '?'
    except OSError:
        return '?'


# ------------------------------------------------------------------------------ hw
def hw_line(hardware, io_groups, dt):
    readers = (lambda: hardware.gpu(dt), hardware.mem, lambda: hardware.proc_io(io_groups, dt),
               lambda: hardware.cpu(dt), lambda: hardware.disk(dt), lambda: hardware.net(dt))
    parts = []
    for read in readers:
        try:
            text = read()
        except Exception:
            text = None
        if text:
            parts.append(text)
    return ('hw   ' + ' | '.join(parts)) if parts else None


# --------------------------------------------------------------------------- loop
def sample(llm_port, embed_port, root_pid):
    """Write one tick block every progress.TICK seconds, forever."""
    os.environ.setdefault('ASP_PROC', 'tick')
    out = progress.out_dir()
    llm = LlmLine(llm_port)
    proc = ProcLine(root_pid, llm_port, embed_port) if root_pid else None
    hardware = TickHardware()
    previous_t = time.time()
    while True:
        t = time.time()
        dt = max(1e-3, t - previous_t)
        lines = now_lines(out, t)
        lines.append(llm.text(dt))
        io_groups = {}
        if proc:
            proc_text, io_groups = proc.text(dt)
            lines.append(proc_text)
        io_groups = dict(sorted(io_groups.items(), key=lambda item: group_rank(item[0])))
        hw = hw_line(hardware, io_groups, dt)
        if hw:
            lines.append(hw)
        previous_t = t
        progress.write('tick', '\n'.join(lines), t)
        time.sleep(max(MIN_SLEEP_S, progress.TICK - (time.time() - t)))
