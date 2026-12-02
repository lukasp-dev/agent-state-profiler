"""Replay a finished run through the adapter, in time order, and score its online hints.

    python -m agent_state_profiler.adapter.replay <run dir> [--policy rules|history]
        [--train RUN ...] [--taxonomy oracle|fixed] [--backend none|log|shm] [--layout full|pte3]

The trace events go through live.slim + live.apply, the same path as the live daemon, in
CLOCK_MONOTONIC order, so the adapter sees only the past at every step. Its hints are then
compared with what the run actually did (state_graph.json, built from the whole trace):

  reuse        hint at creation vs observed: in_task (read again in the creating task),
               later_task (only in later tasks), none (never read again)
               (the hint next_turn counts as in_task)
  priority     hint at creation, and final, vs criticality.level
  discardable  final hint vs observed rule; unsafe = uses after the hint first said discardable
  recon        final hint vs observed reconstructability
  overhead     requests to the OS, descriptor updates per state, adapter time per event

--taxonomy oracle gives the adapter the offline labels at creation (an ideal run-time
labeler, no delay); fixed gives only the kinds fixed by definition; live re-injects the
run-time labeler's labels from adapter_taxonomy_states.jsonl at the time they arrived in the live
run (Adapter.set_taxonomy_state at t_label), so replay and the live daemon see the same taxonomy states at the
same moments.
--policy history learns reuse / priority per (kind, taxonomy state, volatile) from --train runs.

Writes <run dir>/adapter_eval.json.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from agent_state_profiler.adapter import hints as H
from agent_state_profiler.adapter.backend import Backend, LogBackend, ShmBackend
from agent_state_profiler.adapter.core import Adapter
from agent_state_profiler.adapter.daemon import by_content_kinds, composite_kinds, fixed_taxonomy_states
from agent_state_profiler.adapter.live import FORWARD, apply, slim


def load_events(run):
    ev = []
    for f in sorted(run.glob('trace-*.jsonl')):
        for line in f.open():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get('kind') in FORWARD:
                ev.append(r)
    ev.sort(key=lambda r: r.get('mono_ns', r['time_ns']))
    return [slim(r) for r in ev]


def oracle_states(run):
    p = run / 'state_graph.json'
    if not p.exists():
        raise SystemExit(f'{p} missing: run python -m agent_state_profiler.analysis.state_graph {run} first')
    return {s['id']: s for s in json.loads(p.read_text())['graph']['states']}


def label_of(s):
    """(taxonomy state, volatile, mixed): the main taxonomy state of a mixed state, volatile when any part
    holds values the world can change (same test as state_graph's reconstructability)."""
    c, mixed = s.get('taxonomy_state', s.get('class')), False   # 'class': graphs built before 2026-12-02
    if not c and s.get('taxonomy_mix'):
        m = {k: v for k, v in s['taxonomy_mix'].items() if k in H.TAXONOMY_STATES}
        c, mixed = (max(m.items(), key=lambda kv: kv[1])[0] if m else None), len(m) > 1
    return c if c in H.TAXONOMY_STATES else 'Unknown', (s.get('volatile_frac') or 0) > 0, mixed


def observed_reuse(s):
    r = s.get('reuse') or {}
    if r.get('reads_same_task'):
        return 'in_task'
    if r.get('reads_later_tasks'):
        return 'later_task'
    return 'none'


def observed_recon(s):
    v = s.get('reconstructability')
    if v == 'possible':
        return 'exact' if s.get('reconstruction_deterministic') else 'inexact'
    return v or 'unknown'


def train_table(runs, taxonomy='oracle'):
    """(kind, taxonomy_state, volatile) -> most common observed reuse / priority in the training runs.
    taxonomy: what the adapter will know at run time - 'oracle' labels, or 'fixed' (only the
    kinds fixed by definition; every other state is Unknown, not volatile)."""
    fixed, _ = fixed_taxonomy_states()
    acc = defaultdict(lambda: dict(reuse=Counter(), priority=Counter()))
    for r in runs:
        for s in oracle_states(Path(r)).values():
            c, v, _ = label_of(s)
            if taxonomy == 'fixed':
                c, v = fixed.get(s['object'], 'Unknown'), False
            for key in ((s['object'], c, v), (s['object'], c, None)):
                acc[key]['reuse'][observed_reuse(s)] += 1
                acc[key]['priority'][(s.get('criticality') or {}).get('level', 'medium')] += 1
    return {k: dict(reuse=v['reuse'].most_common(1)[0][0], priority=v['priority'].most_common(1)[0][0])
            for k, v in acc.items()}


def score(pairs, weights=None):
    if not pairs:
        return None
    n = len(pairs)
    ok = sum(1 for p, o in pairs if p == o)
    out = dict(n=n, accuracy=round(ok / n, 3), confusion=Counter(f'{o}->{p}' for p, o in pairs).most_common())
    if weights:
        tot = sum(weights)
        out['byte_accuracy'] = round(sum(w for (p, o), w in zip(pairs, weights) if p == o) / tot, 3) if tot else None
    return out


def evaluate(run, a, oracle):
    first, last, disc_t = {}, {}, {}
    for t, h, w in a.history:
        f = H.unpack(w, H.FULL)
        first.setdefault(h, f)
        last[h] = f
        if f['discardable'] and h not in disc_t:
            disc_t[h] = t
    common = [h for h in oracle if h in first]
    W = [oracle[h].get('bytes') or 0 for h in common]
    reuse = [('in_task' if H.REUSE[first[h]['reuse']] == 'next_turn' else H.REUSE[first[h]['reuse']],
              observed_reuse(oracle[h])) for h in common]
    prio0 = [(H.PRIORITY[first[h]['priority']], oracle[h]['criticality']['level']) for h in common]
    prio1 = [(H.PRIORITY[last[h]['priority']], oracle[h]['criticality']['level']) for h in common]
    disc = [(bool(last[h]['discardable']), bool(oracle[h]['discardable'])) for h in common]
    recon = [(H.RECON[last[h]['recon']], observed_recon(oracle[h])) for h in common]
    unsafe, unsafe_kind = Counter(), Counter()
    for e in a.edges:
        t = disc_t.get(e.state_handle)
        if t is not None and e.t_ns is not None and e.t_ns > t and e.phase != 'planned':
            unsafe[e.access] += 1
            st = a.states.get(e.state_handle)
            unsafe_kind[f"{st.kind if st else '?'} {e.access}"] += 1
    by_kind = defaultdict(list)
    for h, p in zip(common, reuse):
        by_kind[oracle[h]['object']].append(p)
    return dict(
        states_scored=len(common), states_adapter=len(a.states), states_oracle=len(oracle),
        reuse_at_creation=score(reuse, W),
        reuse_by_kind={k: score(v) for k, v in by_kind.items()},
        priority_at_creation=score(prio0, W), priority_final=score(prio1, W),
        discardable_final=score(disc, W),
        unsafe_uses_after_discardable=dict(unsafe),
        unsafe_uses_by_kind=dict(unsafe_kind.most_common()),
        reconstructability_final=score(recon, W))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('--policy', choices=['rules', 'history'], default='rules')
    ap.add_argument('--train', nargs='*', default=[])
    ap.add_argument('--taxonomy', choices=['oracle', 'fixed', 'live'], default='oracle')
    ap.add_argument('--backend', choices=['none', 'log', 'shm'], default='log')
    ap.add_argument('--layout', choices=list(H.LAYOUTS), default='full')
    ap.add_argument('--out', type=Path)
    a_ = ap.parse_args()
    run = a_.run
    oracle = oracle_states(run)
    fixed, external = fixed_taxonomy_states()
    if a_.taxonomy == 'oracle':
        labels = {h: label_of(s) for h, s in oracle.items()}
        taxonomy_at_creation = lambda h, kind: labels.get(h) or ((fixed[kind], False) if kind in fixed else None)  # noqa: E731
    else:                        # fixed, and live (labels arrive later through set_taxonomy_state)
        taxonomy_at_creation = lambda h, kind: (fixed[kind], False) if kind in fixed else None  # noqa: E731
    policy = H.HistoryPolicy(train_table(a_.train, 'fixed' if a_.taxonomy == 'live' else a_.taxonomy)) if a_.policy == 'history' else H.RulesPolicy()
    layout = H.LAYOUTS[a_.layout]
    tag = f'{a_.policy}-{a_.taxonomy}'
    backend = {'none': lambda: Backend(layout),
               'log': lambda: LogBackend(run / f'adapter_replay_{tag}.jsonl', layout),
               'shm': lambda: ShmBackend(f'/dev/shm/asp-replay-{run.name[-8:]}', layout)}[a_.backend]()
    adapter = Adapter(backend, policy, layout, taxonomy_at_creation=taxonomy_at_creation, composite=composite_kinds())
    events = load_events(run)
    labels = []
    if a_.taxonomy == 'live':
        p = run / 'adapter_taxonomy_states.jsonl'
        if not p.exists() and (run / 'adapter_classes.jsonl').exists():    # runs before 2026-12-02
            p = run / 'adapter_classes.jsonl'
        if not p.exists():
            raise SystemExit(f'{p} missing: the live run had no run-time labeler')
        labels = sorted((json.loads(l) for l in p.open() if l.strip()), key=lambda r: r['t_label'])
        for r in labels:
            r.setdefault('taxonomy_state', r.get('cls'))
    i = 0
    for m in events:
        t = m.get('t') or 0
        while i < len(labels) and labels[i]['t_label'] <= t:      # labels that had arrived by now
            r = labels[i]
            adapter.set_taxonomy_state(r['handle'], r['taxonomy_state'], r['volatile'], r['mixed'], t=r['t_label'])
            i += 1
        apply(adapter, m, external)
    for r in labels[i:]:
        adapter.set_taxonomy_state(r['handle'], r['taxonomy_state'], r['volatile'], r['mixed'], t=r['t_label'])
    stats = adapter.close()
    out = dict(run=str(run), policy=a_.policy, train=a_.train, taxonomy_states=a_.taxonomy, layout=a_.layout,
               descriptor_bits=H.bits(layout), events=len(events), adapter=stats,
               label_timing=adapter.label_timing(by_content_kinds()) if labels else None, **evaluate(run, adapter, oracle))
    dest = a_.out or run / f'adapter_eval_{tag}.json'
    dest.write_text(json.dumps(out, indent=2, default=str))
    print(f"{run.name}: policy {a_.policy}, taxonomy states {a_.taxonomy}, {len(events)} events, "
          f"{out['states_scored']}/{out['states_oracle']} states scored")
    for k in ('reuse_at_creation', 'priority_at_creation', 'priority_final', 'discardable_final',
              'reconstructability_final'):
        s = out[k]
        if s:
            print(f"  {k:26s} acc {s['accuracy']:.3f}  bytes {s.get('byte_accuracy')}  top errors "
                  f"{[c for c in s['confusion'] if c[0].split('->')[0] != c[0].split('->')[1]][:3]}")
    print(f"  unsafe uses after discardable: {out['unsafe_uses_after_discardable']}"
          + (f" by kind {out['unsafe_uses_by_kind']}" if out.get('unsafe_uses_by_kind') else ''))
    ad = stats.get('adapter_us') or {}
    print(f"  OS requests {stats['requests']}, descriptor updates {stats['hint_updates']}, "
          f"adapter per event p50 {ad.get('p50')} us p99 {ad.get('p99')} us -> {dest.name}")


if __name__ == '__main__':
    main()
