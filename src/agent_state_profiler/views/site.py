"""Data for the run website (web/: React + Vite): pick a run (by its run directory name, the run
handle) from the filterable run list and see its views - the state graph (graph_view.py), the resource
monitor (resource_view.py), the report and a summary - as they were for that run.

    python -m agent_state_profiler.views.site <runs dir> [--out web/public/site-data] \
        [--build] [--only GLOB] [--password-env VAR]
    cd web && npm run build          # -> web/dist, a static site (GitHub Pages, any host)

scripts/slurm/update_site.sh runs it with --build after a job.

Reads every run directory under <runs dir> (one with progress.log or run_manifest.json) and
writes, in --out:

  site.json        where the run list is; encryption parameters when encrypted
  hidden.json      runs with the .site-exclude marker: name, setup and reason (Manage page)
  runs.json        one record per run (handle, date, workload, model, memory systems, label, job, status, step
                   results, counts, hardware (analysis/hardware.py), which views exist and
                   the file of each)
  runs/<handle>/{graph,resources}.html, report.md, turns.json   copies of the run's views

--build first makes the views a run is missing, where its data allows it: state_graph.json
(from its trace), then state_graph_view.html and resource_view.html. Without --build only
views that already exist are copied. A page link keeps the selection: #run=<handle>&view=graph.

Run views embed state text (prompts, task text, product data, memory records). Publishing the
output directory publishes that text, unless it is encrypted:

--password-env VAR (the password is read from the environment variable VAR, never from the
command line): every data file is gzip-compressed and encrypted with AES-256-GCM
under a key derived from the password (PBKDF2-SHA256, 600,000 iterations, random salt), and
stored as enc/<random id>.enc, so neither the content nor the run names can be read from the
published files. The web page asks for the password and decrypts in the browser (WebCrypto).
A static host cannot check a password; a login screen alone would leave the files readable by
anyone who fetches them, which is why the files themselves are encrypted.
"""
import argparse
import base64
import fnmatch
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from agent_state_profiler.analysis.hardware import hardware
from agent_state_profiler.analysis.memory_split import split as memory_split
from agent_state_profiler.paths import REPO_ROOT

VIEWS = {'graph': 'state_graph_view.html', 'resources': 'resource_view.html'}
# other run files the page shows: view name -> file in the run directory
EXTRA_FILES = [('report', 'report.md'), ('turns', 'turn_table.json'), ('mem0', 'mem0_ops.json')]
# run directory name: <yyyymmdd>-<hhmmss>_<workload>[-<label>][_<slurm job id>]
NAME = re.compile(r'^(\d{8})-(\d{6})_(.+?)(?:_(\d+))?$')
# a step result line of the shopping report.md ('제품 단계' = product step)
STEP_RESULT = re.compile(r'^- 제품 단계 (\d+): turns=(\d+), done=(\w+), reward=(\w+)')
BUILD_TIMEOUT_S = 3600
LOG_TIME_CHARS = 14             # 'MM-DD HH:MM:SS' at the start of a progress.log line
DEFAULT_OUT = REPO_ROOT / 'web' / 'public' / 'site-data'

# Markers a run directory can hold:
EXCLUDE_MARK = '.site-exclude'              # test runs (SMOKE=1, ASP_SITE_UPDATE=0): never published
# a view that cannot be made from this run's data; remembered so later updates do not try again
NO_STATE_GRAPH_MARK = '.site-no-state-graph'
NO_TURNS_MARK = '.site-no-turns'
NO_MEM0_MARK = '.site-no-mem0'


def run_dirs(root, only=None):
    """Run directories under root, newest first."""
    for d in sorted(Path(root).iterdir(), reverse=True):
        if not d.is_dir() or not NAME.match(d.name):
            continue
        if only and not fnmatch.fnmatch(d.name, only):
            continue
        if (d / EXCLUDE_MARK).exists():
            continue
        if (d / 'progress.log').exists() or (d / 'run_manifest.json').exists():
            yield d


def hidden_dirs(root):
    """Run directories under root that carry the .site-exclude marker (test runs, and runs hidden
    from the Manage page), newest first."""
    for d in sorted(Path(root).iterdir(), reverse=True):
        if d.is_dir() and NAME.match(d.name) and (d / EXCLUDE_MARK).exists():
            yield d


def _json(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def _missing_views(d):
    """[(output file, module that makes it)] for the views run d lacks, in build order."""
    has_trace = any(d.glob('trace*.jsonl'))
    steps = []
    if has_trace and not (d / 'state_graph.json').exists() and not (d / NO_STATE_GRAPH_MARK).exists():
        steps.append(('state_graph.json', 'agent_state_profiler.analysis.state_graph'))
    if not (d / VIEWS['graph']).exists():
        steps.append((VIEWS['graph'], 'agent_state_profiler.views.graph_view'))
    if not (d / VIEWS['resources']).exists() and (d / 'resources.jsonl').exists():
        steps.append((VIEWS['resources'], 'agent_state_profiler.views.resource_view'))
    if has_trace and not (d / 'turn_table.json').exists() and not (d / NO_TURNS_MARK).exists():
        steps.append(('turn_table.json', 'agent_state_profiler.analysis.turn_table'))
    if has_trace and not (d / 'mem0_ops.json').exists() and not (d / NO_MEM0_MARK).exists():
        steps.append(('mem0_ops.json', 'agent_state_profiler.analysis.mem0_ops'))
    return steps


def _mark_unbuildable(d, out, result):
    """Leave a marker when a view failed for a reason a retry will not fix."""
    if out == 'mem0_ops.json' and result.returncode != 0:
        (d / NO_MEM0_MARK).write_text((result.stderr.strip().splitlines() or ['failed'])[-1] + '\n')
    if out == 'turn_table.json' and result.returncode != 0:
        (d / NO_TURNS_MARK).write_text((result.stderr.strip().splitlines() or ['failed'])[-1] + '\n')
    if out == 'state_graph.json' and result.returncode != 0 and 'no state_access events' in result.stderr:
        (d / NO_STATE_GRAPH_MARK).write_text(result.stderr.strip().splitlines()[-1] + '\n')


def build(d):
    """Make missing views of run d; returns the list of what was built or why not."""
    done = []
    for out, module in _missing_views(d):
        if out == VIEWS['graph'] and not (d / 'state_graph.json').exists():
            continue
        r = subprocess.run([sys.executable, '-m', module, str(d)], capture_output=True, text=True,
                           timeout=BUILD_TIMEOUT_S)
        _mark_unbuildable(d, out, r)
        done.append(f'{out}: ' + ('built' if r.returncode == 0 else f'failed ({r.stderr.strip().splitlines()[-1:]})'))
    return done


def _name_fields(d):
    """handle, date, time, workload, label and job, from the run directory's name."""
    m = NAME.match(d.name)
    date, time_, rest, job = m.group(1), m.group(2), m.group(3), m.group(4)
    # ama-bench is the one workload name with a dash
    workload = 'ama-bench' if rest.startswith('ama-bench') else rest.split('-', 1)[0]
    return dict(handle=d.name, date=f'{date[:4]}-{date[4:6]}-{date[6:]}', time=f'{time_[:2]}:{time_[2:4]}',
                workload=workload, label=rest[len(workload) + 1:] if '-' in rest else '', job=job)


def _host(d):
    host = (_json(d / 'run_manifest.json') or {}).get('host')
    if not host and (d / 'host.txt').exists():
        host = ((d / 'host.txt').read_text().split() or [None])[0]
    return host


def _progress(d):
    """status, first_log, last_log from progress.log's job lines (runner start / exit, failures)."""
    status, first, last = 'unknown', None, None
    try:
        log = (d / 'progress.log').read_text(errors='replace').splitlines()
        lines = [line for line in log if line[LOG_TIME_CHARS:].lstrip().startswith('job ')]
        if lines:
            first, last = lines[0][:LOG_TIME_CHARS], lines[-1][:LOG_TIME_CHARS]
        txt = '\n'.join(lines)
        # Every workload's runner logs '= session_start' and '= session_end <reason>'; only the
        # shopping/physics job script also logs 'runner start' / 'runner exited'.
        ends = [line.split('= session_end', 1)[1].split()[:1] for line in log if '= session_end' in line]
        started = any('= session_start' in line for line in log)
        if ends and all(e == ['runner_returned'] for e in ends):
            status = 'finished'
        elif ends:
            status = 'error in run'
        elif 'runner exited' in txt:
            status = 'finished'
        elif started or 'runner start' in txt:
            status = 'stopped during run'
        else:
            status = 'stopped before run'
        if 'gpu check failed' in txt.lower():
            status = 'gpu check failed'
    except OSError:
        pass
    return dict(status=status, first_log=first, last_log=last)


def _step_results(d):
    """[{step, turns, reward}] from the shopping report.md; [] for other workloads."""
    steps = []
    try:
        for line in (d / 'report.md').read_text(errors='replace').splitlines():
            m = STEP_RESULT.match(line)
            if m:
                steps.append(dict(step=int(m.group(1)), turns=int(m.group(2)), reward=m.group(4) == 'True'))
    except OSError:
        pass
    return steps


def _labeler_stats(adapter_stats):
    # 'classifier': the key in adapter_stats.json of runs before the labeler rename
    lab = adapter_stats.get('runtime_labeler') or adapter_stats.get('classifier') or {}
    return {k: lab.get(k) for k in ('segments_asked', 'segments_failed', 'label_delay_ms')} if lab else None


def _memory(d):
    """analysis/memory_split.py: episode time by agent / memory system / env."""
    try:
        return memory_split(d)
    except Exception as exc:   # a broken trace must not hide the run
        print(f'{d.name}: memory split failed: {exc}', file=sys.stderr)
        return None


def _gpu_check(d):
    gc = _json(d / 'gpu_check.json')
    if gc is None:
        return None
    return dict(ok=gc.get('ok'), gpus=[
        dict(i=x['device'], clock=x['sm_clock_mhz'], max_clock=x['max_sm_clock_mhz'], temp=x['max_temp_c'],
             tflops=x['bf16_tflops'], ok=x['ok']) for x in gc.get('gpus', [])])


# memory system names of the run scripts -> the baseline names of the experiment plan
BASELINE = {'long_context': 'Long Context', 'longcontext': 'Long Context', 'server-longcontext': 'Long Context',
            'mem0': 'Mem0', 'letta': 'MemGPT (Letta)', 'memgpt': 'MemGPT (Letta)', 'memorag': 'MemoRAG',
            'hipporag': 'HippoRAG2', 'hipporag2': 'HippoRAG2', 'bm25': 'BM25', 'server-bm25': 'BM25',
            'rag': 'BEAM RAG', 'light': 'BEAM LIGHT'}


def _setup(d, workload):
    """model and memory systems (baseline names) from run_manifest.json; runs from before the
    manifest named them fall back to the run name: shopping ran Mem0 only until 2026-12-29."""
    m = _json(d / 'run_manifest.json') or {}
    llm = m.get('llm') or ''
    model = re.split(r' \(|,', llm)[0].strip().lower() or None   # 'Qwen3-32B-FP8 (no-think)' -> qwen3-32b-fp8
    names = m.get('memory_system') or m.get('method') or m.get('backends')
    if isinstance(names, str):
        names = [names]
    if not names and workload == 'shopping':
        names = ['mem0']
    if not names:   # name-only runs (no manifest): a known memory system in the run name
        names = [w for w in d.name.split('-') if w in BASELINE][:1]
    return dict(model=model, memory_systems=[BASELINE.get(n, n) for n in names or []])


def summary(d):
    """The runs.json record of run d (without its views and files)."""
    rec = _name_fields(d)
    rec.update(_setup(d, rec['workload']))
    rec['host'] = _host(d)
    rec.update(_progress(d))
    rec['steps'] = _step_results(d)
    graph = (_json(d / 'state_graph.json') or {}).get('graph') or {}
    rec['states'] = len(graph.get('states') or []) or None
    rec['actions'] = len(graph.get('actions') or []) or None
    adapter_stats = _json(d / 'adapter_stats.json') or {}
    rec['os_requests'] = adapter_stats.get('requests')
    rec['labeler'] = _labeler_stats(adapter_stats)
    hw = hardware(d)
    rec['hardware'] = hw if hw.get('text') else None
    rec['memory'] = _memory(d)
    rec['gpu_check'] = _gpu_check(d)
    return rec


class Vault:
    """Writes files encrypted under one password (see the module doc); plain copies otherwise."""
    ITER = 600_000              # PBKDF2 iterations
    SALT_BYTES = 16
    KEY_BYTES = 32              # AES-256
    IV_BYTES = 12
    FILE_ID_BYTES = 12
    GZIP_LEVEL = 6

    def __init__(self, out, password=None):
        self.out = out
        self.key = None
        if password:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
            self.salt = os.urandom(self.SALT_BYTES)
            self.key = hashlib.pbkdf2_hmac('sha256', password.encode(), self.salt, self.ITER, self.KEY_BYTES)
            self.aes = AESGCM(self.key)

    def put(self, rel, data):
        """Store bytes under the logical path rel; returns where the page fetches it."""
        if self.key is None:
            dest = self.out / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return rel
        fid = os.urandom(self.FILE_ID_BYTES).hex()
        iv = os.urandom(self.IV_BYTES)
        blob = iv + self.aes.encrypt(iv, gzip.compress(data, self.GZIP_LEVEL), None)
        (self.out / 'enc').mkdir(parents=True, exist_ok=True)
        (self.out / 'enc' / f'{fid}.enc').write_bytes(blob)
        return f'enc/{fid}.enc'

    def finish(self):
        """Write site.json with the encryption parameters and a known file to check the password."""
        if self.key is None:
            return
        check = self.put('check', b'asp-site-ok')
        (self.out / 'site.json').write_text(json.dumps(dict(
            encrypted=True, kdf='PBKDF2-SHA256', iterations=self.ITER,
            salt=base64.b64encode(self.salt).decode(), cipher='AES-256-GCM, 12-byte IV prefix, gzip inside',
            check=check)))


def _clean(out):
    """Start clean: no plain copy may survive next to encrypted data."""
    if out.exists():
        for sub in ('runs', 'data', 'enc'):
            shutil.rmtree(out / sub, ignore_errors=True)
        for f in ('runs.json', 'site.json', 'index.html'):
            (out / f).unlink(missing_ok=True)
    out.mkdir(parents=True, exist_ok=True)


def _publish_views(d, rec, vault):
    """Copy the views run d has into the site; records them in rec['views'] / rec['files']."""
    rec['views'], rec['files'] = [], {}
    for view, fname in list(VIEWS.items()) + EXTRA_FILES:
        if (d / fname).exists():
            ext = fname.rsplit('.', 1)[1]
            rec['files'][view] = vault.put(f'runs/{d.name}/{view}.{ext}', (d / fname).read_bytes())
            rec['views'].append(view)


def _write_site_json(out, vault, manifest, hidden):
    if vault.key is None:
        (out / 'site.json').write_text(json.dumps(dict(encrypted=False, runs=manifest, hidden=hidden)))
    else:
        cfg = json.loads((out / 'site.json').read_text())
        cfg['runs'] = manifest
        cfg['hidden'] = hidden
        (out / 'site.json').write_text(json.dumps(cfg))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', type=Path)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--build', action='store_true', help='make missing views first')
    ap.add_argument('--only', help='only run directories matching this glob')
    ap.add_argument('--password-env', help='encrypt the site with the password in this environment variable')
    a = ap.parse_args()
    out = a.out
    password = None
    if a.password_env:
        password = os.environ.get(a.password_env)
        if not password:
            sys.exit(f'--password-env {a.password_env}: the variable is empty or unset')
    _clean(out)
    vault = Vault(out, password)
    recs = []
    for d in run_dirs(a.runs, a.only):
        if a.build:
            for msg in build(d):
                print(f'{d.name}: {msg}', flush=True)
        rec = summary(d)
        _publish_views(d, rec, vault)
        recs.append(rec)
    manifest = vault.put('runs.json', json.dumps(recs, indent=1, ensure_ascii=False).encode())
    # hidden runs: name, setup and why, no views - so the Manage page can put them back
    hidden = []
    for d in hidden_dirs(a.runs):
        rec = _name_fields(d)
        rec.update(_setup(d, rec['workload']))
        rec['hidden'] = (d / EXCLUDE_MARK).read_text(errors='replace').strip()
        hidden.append(rec)
    hidden_file = vault.put('hidden.json', json.dumps(hidden, indent=1, ensure_ascii=False).encode())
    vault.finish()
    _write_site_json(out, vault, manifest, hidden_file)
    n = sum(1 for r in recs if r['views'])
    print(f'{len(recs)} runs ({n} with a view) -> {out}'
          + (' (encrypted)' if vault.key is not None else ''), flush=True)


if __name__ == '__main__':
    main()
