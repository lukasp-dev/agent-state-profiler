"""Data for the run website (web/: React + Vite): pick a run (by its run directory name, the run
handle) from a drop-down and see its views - the state graph (graph_view.py), the resource
monitor (resource_view.py), the report and a summary - as they were for that run.

    python -m agent_state_profiler.analysis.site <runs dir> [--out web/public/site-data] \
        [--build] [--only GLOB] [--password-env VAR]
    cd web && npm run build          # -> web/dist, a static site (GitHub Pages, any host)

Reads every run directory under <runs dir> (one with progress.log or run_manifest.json) and
writes, in --out:

  site.json        where the run list is; encryption parameters when encrypted
  runs.json        one record per run (handle, date, workload, label, job, status, step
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

VIEWS = {'graph': 'state_graph_view.html', 'resources': 'resource_view.html'}
NAME = re.compile(r'^(\d{8})-(\d{6})_(.+?)(?:_(\d+))?$')


def run_dirs(root, only=None):
    for d in sorted(Path(root).iterdir(), reverse=True):
        if not d.is_dir() or not NAME.match(d.name):
            continue
        if only and not fnmatch.fnmatch(d.name, only):
            continue
        if (d / 'progress.log').exists() or (d / 'run_manifest.json').exists():
            yield d


def _json(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def build(d):
    """Make missing views of run d; returns the list of what was built or why not."""
    done, py = [], sys.executable
    has_trace = any(d.glob('trace*.jsonl'))
    steps = []
    # a run whose trace has no state events cannot get a state graph: remembered in
    # .site-no-state-graph so later updates do not try again
    if has_trace and not (d / 'state_graph.json').exists() and not (d / '.site-no-state-graph').exists():
        steps.append(('state_graph.json', 'agent_state_profiler.analysis.state_graph'))
    if not (d / VIEWS['graph']).exists():
        steps.append((VIEWS['graph'], 'agent_state_profiler.analysis.graph_view'))
    if not (d / VIEWS['resources']).exists() and (d / 'resources.jsonl').exists():
        steps.append((VIEWS['resources'], 'agent_state_profiler.analysis.resource_view'))
    if has_trace and not (d / 'turn_table.json').exists() and not (d / '.site-no-turns').exists():
        steps.append(('turn_table.json', 'agent_state_profiler.analysis.turn_table'))
    if has_trace and not (d / 'mem0_ops.json').exists() and not (d / '.site-no-mem0').exists():
        steps.append(('mem0_ops.json', 'agent_state_profiler.analysis.mem0_ops'))
    for out, mod in steps:
        if out == VIEWS['graph'] and not (d / 'state_graph.json').exists():
            continue
        r = subprocess.run([py, '-m', mod, str(d)], capture_output=True, text=True, timeout=3600)
        if out == 'mem0_ops.json' and r.returncode != 0:
            (d / '.site-no-mem0').write_text((r.stderr.strip().splitlines() or ['failed'])[-1] + '\n')
        if out == 'turn_table.json' and r.returncode != 0:
            (d / '.site-no-turns').write_text((r.stderr.strip().splitlines() or ['failed'])[-1] + '\n')
        if out == 'state_graph.json' and r.returncode != 0 and 'no state_access events' in r.stderr:
            (d / '.site-no-state-graph').write_text(r.stderr.strip().splitlines()[-1] + '\n')
        done.append(f'{out}: ' + ('built' if r.returncode == 0 else f'failed ({r.stderr.strip().splitlines()[-1:]})'))
    return done


def summary(d):
    m = NAME.match(d.name)
    date, time_, rest, job = m.group(1), m.group(2), m.group(3), m.group(4)
    workload = rest.split('-', 1)[0]
    rec = dict(handle=d.name, date=f'{date[:4]}-{date[4:6]}-{date[6:]}', time=f'{time_[:2]}:{time_[2:4]}',
               workload=workload, label=rest[len(workload) + 1:] if '-' in rest else '', job=job)
    man = _json(d / 'run_manifest.json') or {}
    host = man.get('host')
    if not host and (d / 'host.txt').exists():
        host = ((d / 'host.txt').read_text().split() or [None])[0]
    rec['host'] = host
    # progress.log: runner start / exit, failures
    status, first, last = 'unknown', None, None
    try:
        lines = [l for l in (d / 'progress.log').read_text(errors='replace').splitlines() if ' job ' in l]
        if lines:
            first, last = lines[0][:14], lines[-1][:14]
        txt = '\n'.join(lines)
        if 'runner exited' in txt:
            status = 'finished'
        elif 'runner start' in txt:
            status = 'stopped during run'
        else:
            status = 'stopped before run'
        if 'gpu check failed' in txt.lower():
            status = 'gpu check failed'
    except OSError:
        pass
    rec.update(status=status, first_log=first, last_log=last)
    # step results (shopping report.md)
    steps = []
    try:
        for l in (d / 'report.md').read_text(errors='replace').splitlines():
            mm = re.match(r'^- 제품 단계 (\d+): turns=(\d+), done=(\w+), reward=(\w+)', l)
            if mm:
                steps.append(dict(step=int(mm.group(1)), turns=int(mm.group(2)), reward=mm.group(4) == 'True'))
    except OSError:
        pass
    rec['steps'] = steps
    g = _json(d / 'state_graph.json') or {}
    gr = g.get('graph') or {}
    rec['states'] = len(gr.get('states') or []) or None
    rec['actions'] = len(gr.get('actions') or []) or None
    a = _json(d / 'adapter_stats.json') or {}
    rec['os_requests'] = a.get('requests')
    lab = a.get('runtime_labeler') or a.get('classifier') or {}
    rec['labeler'] = {k: lab.get(k) for k in ('segments_asked', 'segments_failed', 'label_delay_ms')} if lab else None
    hw = hardware(d)
    rec['hardware'] = hw if hw.get('text') else None
    try:                    # analysis/memory_split.py: episode time by agent / memory system / env
        rec['memory'] = memory_split(d)
    except Exception as exc:   # a broken trace must not hide the run
        print(f'{d.name}: memory split failed: {exc}', file=sys.stderr)
        rec['memory'] = None
    gc = _json(d / 'gpu_check.json')
    rec['gpu_check'] = None if gc is None else dict(ok=gc.get('ok'), gpus=[
        dict(i=x['device'], clock=x['sm_clock_mhz'], max_clock=x['max_sm_clock_mhz'], temp=x['max_temp_c'],
             tflops=x['bf16_tflops'], ok=x['ok']) for x in gc.get('gpus', [])])
    return rec


class Vault:
    """Writes files encrypted under one password (see the module doc); plain copies otherwise."""
    ITER = 600_000

    def __init__(self, out, password=None):
        self.out, self.files = out, {}
        self.key = None
        if password:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
            self.salt = os.urandom(16)
            self.key = hashlib.pbkdf2_hmac('sha256', password.encode(), self.salt, self.ITER, 32)
            self.aes = AESGCM(self.key)

    def put(self, rel, data):
        """Store bytes under the logical path rel; returns where the page fetches it."""
        if self.key is None:
            dest = self.out / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return rel
        fid = os.urandom(12).hex()
        iv = os.urandom(12)
        blob = iv + self.aes.encrypt(iv, gzip.compress(data, 6), None)
        (self.out / 'enc').mkdir(parents=True, exist_ok=True)
        (self.out / 'enc' / f'{fid}.enc').write_bytes(blob)
        return f'enc/{fid}.enc'

    def finish(self):
        if self.key is None:
            return
        check = self.put('check', b'asp-site-ok')
        (self.out / 'site.json').write_text(json.dumps(dict(
            encrypted=True, kdf='PBKDF2-SHA256', iterations=self.ITER,
            salt=base64.b64encode(self.salt).decode(), cipher='AES-256-GCM, 12-byte IV prefix, gzip inside',
            check=check)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', type=Path)
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[3] / 'web' / 'public' / 'site-data')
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
    if out.exists():                     # start clean: no plain copy may survive next to encrypted data
        for sub in ('runs', 'data', 'enc'):
            shutil.rmtree(out / sub, ignore_errors=True)
        for f in ('runs.json', 'site.json', 'index.html'):
            (out / f).unlink(missing_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    vault = Vault(out, password)
    recs = []
    for d in run_dirs(a.runs, a.only):
        if a.build:
            for msg in build(d):
                print(f'{d.name}: {msg}', flush=True)
        rec = summary(d)
        rec['views'], rec['files'] = [], {}
        for view, fname in list(VIEWS.items()) + [('report', 'report.md'), ('turns', 'turn_table.json'), ('mem0', 'mem0_ops.json')]:
            if (d / fname).exists():
                ext = fname.rsplit('.', 1)[1]
                rec['files'][view] = vault.put(f'runs/{d.name}/{view}.{ext}', (d / fname).read_bytes())
                rec['views'].append(view)
        recs.append(rec)
    manifest = vault.put('runs.json', json.dumps(recs, indent=1, ensure_ascii=False).encode())
    vault.finish()
    if vault.key is None:
        (out / 'site.json').write_text(json.dumps(dict(encrypted=False, runs=manifest)))
    else:
        cfg = json.loads((out / 'site.json').read_text())
        cfg['runs'] = manifest
        (out / 'site.json').write_text(json.dumps(cfg))
    n = sum(1 for r in recs if r['views'])
    print(f'{len(recs)} runs ({n} with a view) -> {out}'
          + (' (encrypted)' if vault.key is not None else ''), flush=True)


if __name__ == '__main__':
    main()
