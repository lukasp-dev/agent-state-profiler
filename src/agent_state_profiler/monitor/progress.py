"""Live, human-readable progress log for a run: $ASP_OUT/progress.log.

trace-*.jsonl is complete but only readable after the run. progress.log answers
"what exactly is the job doing at this moment?" while it runs, at a fixed cadence.

Two kinds of lines:

  event lines  one line when each traced action starts (>) / ends (<) / fails (!),
               written by the process that ran it (runner, memory, env), with
               step/turn, duration, and for LLM calls tokens, tok/s, finish reason.
               trace.event() calls on_event() below in every traced process.

  tick blocks  every ASP_TICK_S seconds (default 10), from job start to teardown,
               written by `progress sample` (ticks.py; started by scripts/lib.sh beside
               the job). Each tick is a snapshot of that moment:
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

    python -m agent_state_profiler.monitor.progress sample --port 18080 --root-pid <job shell pid>
    tail -f <run dir>/progress.log
    grep ' now ' <run dir>/progress.log        # one line per tick: what was running
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

TICK = float(os.environ.get('ASP_TICK_S', '10'))
SLOW_QUIET_ACTION_S = 5           # a quiet operation still gets an end line when this slow
STATE_REWRITE_S = 1.0             # the "now" file is rewritten at most once a second
EPISODE_EVENTS = ('session_start', 'session_end', 'episode_start', 'episode_end', 'episode_error')

# Short names for the tick snapshot.
ALIAS = {'LLM.chat.completions.create': 'LLM', 'agent.generate_action': 'agent',
         'environment.http': 'env.http', 'webshop.runtime.step': 'runtime.step'}
# Frequent or nested operations: no start line, and an end line only when slow. They still
# appear in the tick snapshot while they run.
QUIET = ('qdrant.', 'embedding.', 'mem0.embed', 'webshop.runtime.', 'agent.retain_turn', 'mem0._add_to_vector_store')

_log_lock = threading.Lock()
_inflight = {}          # action_id -> dict(aid, t0, op, where, parent, detail)
_dirty = threading.Event()
_state_writer_thread = None


def out_dir():
    """The run directory, or None outside a run."""
    out = os.environ.get('ASP_OUT')
    return Path(out) if out else None


def now_dir():
    """Directory of the per-process "now" files."""
    configured = os.environ.get('ASP_NOW_DIR')
    if configured:
        return Path(configured)
    out = out_dir()
    return out / '.now' if out else None


def write(role, text, when=None):
    """Append text to progress.log, each line stamped with the time and role."""
    out = out_dir()
    if out is None:
        return
    stamp = time.strftime('%m-%d %H:%M:%S', time.localtime(when))
    lines = ''.join(f"{stamp} {role:<6} {line}\n" for line in text.split('\n'))
    try:
        with _log_lock, (out / 'progress.log').open('a') as f:
            f.write(lines)
    except OSError:
        pass


def short(value, limit=60):
    """value on one line, cut to limit characters."""
    value = ' '.join(str(value).split())
    return value if len(value) <= limit else value[:limit - 1] + '…'


def _role():
    return os.environ.get('ASP_PROC') or Path(sys.argv[0]).stem[:6] or 'py'


# ---------------------------------------------------------------------- event lines
def _where(context):
    """'s<step>/t<turn> ' of an action's episode context, '' outside an episode."""
    if not isinstance(context, dict):
        return ''
    step, turn = context.get('episode_step'), context.get('turn_idx')
    if step is None and turn is None:
        return ''
    return f"s{step}" + (f"/t{turn}" if turn is not None else '') + ' '


def _prompt_chars(kwargs):
    messages = kwargs.get('messages') or []
    return sum(len(str(m.get('content', ''))) for m in messages if isinstance(m, dict))


def _brief(op, record):
    """Few-word detail shown in the tick snapshot."""
    args, kwargs = record.get('args') or [], record.get('kwargs') or {}
    if op.startswith('LLM.'):
        return f"~{_prompt_chars(kwargs) // 4}tok in"
    if op in ('memory.http', 'environment.http') and args:
        return str(args[0]).rsplit('/', 1)[-1]
    if op == 'webshop.step' and args:
        return short(args[0], 30)
    return ''


def _start_detail(op, record):
    args, kwargs = record.get('args') or [], record.get('kwargs') or {}
    if op.startswith('LLM.'):
        messages = kwargs.get('messages') or []
        return (f"model={kwargs.get('model')} msgs={len(messages)} prompt~{_prompt_chars(kwargs) // 4}tok "
                f"max={kwargs.get('max_tokens')}")
    if op in ('memory.http', 'environment.http') and args:
        return f"{args[0]}"
    if op == 'webshop.step' and args:
        return short(args[0])
    if op == 'mem0.add':
        messages = kwargs.get('messages') or []
        return f"msgs={len(messages) if isinstance(messages, list) else 1} chars={len(str(messages))}"
    return ''


def _end_detail(op, record, seconds):
    result = record.get('result')
    if op.startswith('LLM.') and isinstance(result, dict):
        usage = result.get('usage') or {}
        choice = (result.get('choices') or [{}])[0]
        generated = usage.get('completion_tokens') or 0
        rate = generated / seconds if seconds else 0
        return (f"prompt={usage.get('prompt_tokens')} gen={generated} {rate:.1f}tok/s "
                f"finish={choice.get('finish_reason')}")
    if op == 'agent.generate_action' and result is not None:
        return 'action=' + short(result.get('action') if isinstance(result, dict) else result)
    return ''


def _on_action_start(record, when):
    op = record.get('operation', '?')
    where = _where(record.get('context'))
    _inflight[record['action_id']] = dict(aid=record['action_id'], t0=when, op=op, where=where.strip(),
                                          parent=record.get('parent_action_id'), detail=_brief(op, record))
    _mark_dirty()
    if not op.startswith(QUIET):
        write(_role(), f"> {where}{op} {_start_detail(op, record)}".rstrip(), when)


def _on_action_finished(kind, record, when):
    started = _inflight.pop(record.get('action_id'), None)
    if started is None:
        return
    _mark_dirty()
    op = started['op']
    where = started['where'] + ' ' if started['where'] else ''
    seconds = when - started['t0']
    if kind == 'action_error':
        write(_role(), f"! {where}{op} {seconds:.1f}s ERROR {short(record.get('error'), 160)}", when)
    elif not op.startswith(QUIET) or seconds >= SLOW_QUIET_ACTION_S:
        write(_role(), f"< {where}{op} {seconds:.1f}s {_end_detail(op, record, seconds)}".rstrip(), when)


def on_event(record):
    """Called by trace.event() with the record it just wrote."""
    try:
        kind = record.get('kind')
        when = record.get('time_ns', time.time_ns()) / 1e9
        if kind == 'action_start':
            _on_action_start(record, when)
        elif kind in ('action_end', 'action_error'):
            _on_action_finished(kind, record, when)
        elif kind in EPISODE_EVENTS:
            extra = record.get('step') if 'step' in record else record.get('status') or record.get('error') or ''
            write(_role(), f"= {kind} {short(extra, 120)}".rstrip(), when)
    except Exception as e:      # progress output must never break a run
        write(_role(), f"progress hook error: {e!r}")


# ------------------------------------------------------ per-process "now" state file
def _mark_dirty():
    global _state_writer_thread
    _dirty.set()
    if _state_writer_thread is None:
        _state_writer_thread = threading.Thread(target=_write_state_forever, name='asp-progress', daemon=True)
        _state_writer_thread.start()


def _write_state_forever():
    """Keep <now dir>/<pid>.json = this process's role, pid and in-flight actions."""
    directory = now_dir()
    if directory is None:
        return
    directory.mkdir(parents=True, exist_ok=True)
    path, tmp = directory / f'{os.getpid()}.json', directory / f'.{os.getpid()}.tmp'
    while True:
        _dirty.wait()
        _dirty.clear()
        state = {'role': _role(), 'pid': os.getpid(), 'actions': list(_inflight.values())}
        try:
            tmp.write_text(json.dumps(state))
            os.replace(tmp, path)
        except OSError:
            pass
        time.sleep(STATE_REWRITE_S)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='cmd', required=True)
    sample_cmd = commands.add_parser('sample', help='write a tick block every ASP_TICK_S s')
    sample_cmd.add_argument('--port', type=int, default=int(os.environ.get('ASP_LLM_PORT', '18080')),
                            help='LLM vLLM port')
    sample_cmd.add_argument('--embed-port', type=int, default=int(os.environ.get('ASP_EMBED_PORT', '18081')))
    sample_cmd.add_argument('--root-pid', type=int, default=os.getppid(),
                            help='job shell pid; its process tree is reported (default: parent)')
    args = parser.parse_args()
    from agent_state_profiler.monitor.ticks import sample
    sample(args.port, args.embed_port, args.root_pid)


if __name__ == '__main__':
    main()
