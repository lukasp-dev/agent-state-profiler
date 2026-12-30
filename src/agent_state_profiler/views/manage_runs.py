"""Hide, show, trash and restore runs of the run website (the site's Manage page writes these
commands; scripts/site/manage_runs.sh runs them and redeploys the site).

    python -m agent_state_profiler.views.manage_runs hide    <handle>...   off the site, data kept
    python -m agent_state_profiler.views.manage_runs show    <handle>...   back on the site
    python -m agent_state_profiler.views.manage_runs trash   <handle>...   move to <runs dir>/.trash
    python -m agent_state_profiler.views.manage_runs restore <handle>...   back from .trash
    python -m agent_state_profiler.views.manage_runs list    [hidden|trash]
    python -m agent_state_profiler.views.manage_runs purge   --older-than DAYS   delete trash for good

A handle is a run directory name (20261229-121638_beam-100K-mem0-smoke_17854489). Hiding writes
the .site-exclude marker that test runs get (site.py leaves marked runs out); trash is a plain
move, so nothing is deleted until purge. Every action is appended to <runs dir>/.manage.log.
Runs dir: --runs or ASP_RUNS_DIR.
"""
import argparse
import datetime as dt
import os
import shutil
import sys
from pathlib import Path

from agent_state_profiler.views.site import EXCLUDE_MARK, NAME

TRASH = '.trash'
LOG = '.manage.log'


def _now():
    return dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def _log(root, line):
    with open(root / LOG, 'a') as f:
        f.write(f'{_now()} {os.environ.get("USER", "?")} {line}\n')


def _run_dir(base, handle):
    """base/handle if handle is a run directory name (no paths, no '..') that exists there."""
    if not NAME.match(handle) or '/' in handle or handle in ('.', '..'):
        raise SystemExit(f'not a run name: {handle!r}')
    d = base / handle
    if not d.is_dir():
        raise SystemExit(f'no such run in {base}: {handle}')
    return d


def hide(root, handles, reason):
    for h in handles:
        d = _run_dir(root, h)
        (d / EXCLUDE_MARK).write_text(f'hidden on the run site ({reason}, {_now()})\n')
        _log(root, f'hide {h}')
        print(f'hidden: {h}')


def show(root, handles):
    for h in handles:
        d = _run_dir(root, h)
        (d / EXCLUDE_MARK).unlink(missing_ok=True)
        _log(root, f'show {h}')
        print(f'shown: {h}')


def trash(root, handles):
    (root / TRASH).mkdir(exist_ok=True)
    for h in handles:
        d = _run_dir(root, h)
        dest = root / TRASH / h
        if dest.exists():
            raise SystemExit(f'already in trash: {h}')
        shutil.move(str(d), str(dest))
        (dest / '.trashed-at').write_text(_now() + '\n')
        _log(root, f'trash {h}')
        print(f'trashed: {h} -> {dest}')


def restore(root, handles):
    for h in handles:
        d = _run_dir(root / TRASH, h)
        if (root / h).exists():
            raise SystemExit(f'a run with this name exists already: {h}')
        (d / '.trashed-at').unlink(missing_ok=True)
        shutil.move(str(d), str(root / h))
        _log(root, f'restore {h}')
        print(f'restored: {h}')


def purge(root, older_than_days):
    cutoff = dt.datetime.now() - dt.timedelta(days=older_than_days)
    for d in sorted((root / TRASH).glob('*')):
        stamp = d / '.trashed-at'
        when = dt.datetime.strptime(stamp.read_text().strip(), '%Y-%m-%d %H:%M:%S') if stamp.exists() \
            else dt.datetime.fromtimestamp(d.stat().st_mtime)
        if when < cutoff:
            shutil.rmtree(d)
            _log(root, f'purge {d.name}')
            print(f'deleted for good: {d.name} (trashed {when:%Y-%m-%d})')


def list_runs(root, which):
    if which == 'trash':
        for d in sorted((root / TRASH).glob('*')):
            print(d.name)
        return
    for d in sorted(root.iterdir()):
        if d.is_dir() and NAME.match(d.name) and (d / EXCLUDE_MARK).exists():
            print(f'{d.name}\t{(d / EXCLUDE_MARK).read_text().strip()}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=['hide', 'show', 'trash', 'restore', 'list', 'purge'])
    ap.add_argument('handles', nargs='*')
    ap.add_argument('--runs', default=os.environ.get('ASP_RUNS_DIR'))
    ap.add_argument('--reason', default='hidden from the Manage page')
    ap.add_argument('--older-than', type=float, default=None, help='purge: days in trash')
    a = ap.parse_args(argv)
    if not a.runs:
        sys.exit('set --runs or ASP_RUNS_DIR')
    root = Path(a.runs)
    if a.action == 'list':
        return list_runs(root, (a.handles or ['hidden'])[0])
    if a.action == 'purge':
        if a.older_than is None:
            sys.exit('purge needs --older-than DAYS')
        return purge(root, a.older_than)
    if not a.handles:
        sys.exit(f'{a.action}: name at least one run')
    {'hide': lambda: hide(root, a.handles, a.reason), 'show': lambda: show(root, a.handles),
     'trash': lambda: trash(root, a.handles), 'restore': lambda: restore(root, a.handles)}[a.action]()


if __name__ == '__main__':
    main()
