"""Replay a finished run through the adapter, in time order, and score its online hints.

    python -m agent_state_profiler.adapter.replay <run dir> [--policy rules|history]
        [--train RUN ...] [--taxonomy oracle|fixed|live] [--backend none|log|shm] [--layout full|pte3]

The trace events go through live.slim + live.apply, the same path as the live daemon, in
CLOCK_MONOTONIC order, so the adapter sees only the past at every step. Its hints are then
compared with what the run actually did (state_graph.json, built from the whole trace):

  reuse        hint at creation vs observed: in_task (read again in the creating task),
               later_task (only in later tasks), none (never read again)
               (the hint next_turn counts as in_task)
  priority     hint at creation, and final, vs criticality.level
  discardable  final hint vs observed rule; unsafe = uses after the hint first said discardable
  recon        final hint vs observed reconstructability
  overhead     requests to the OS, hint word updates per state, adapter time per event

--taxonomy oracle gives the adapter the offline labels at creation (an ideal run-time
labeler, no delay); fixed gives only the kinds fixed by definition; live re-injects the
run-time labeler's labels from adapter_taxonomy_states.jsonl at the time they arrived in the
live run (Adapter.set_taxonomy_state at t_label), so replay and the live daemon see the same
taxonomy states at the same moments.
--policy history learns reuse / priority per (kind, taxonomy state, volatile) from --train runs.

Writes <run dir>/adapter_eval_<policy>-<taxonomy>.json (or --out), and with --backend log
<run dir>/adapter_replay_<policy>-<taxonomy>.jsonl.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from agent_state_profiler.adapter import hints as H
from agent_state_profiler.adapter.backend import Backend, LogBackend, ShmBackend
from agent_state_profiler.adapter.core import Adapter
from agent_state_profiler.adapter.daemon import by_content_kinds, composite_kinds, fixed_lookup, fixed_taxonomy_states
from agent_state_profiler.adapter.live import FORWARD, apply, slim

SCORED_FIELDS = ('reuse_at_creation', 'priority_at_creation', 'priority_final', 'discardable_final',
                 'reconstructability_final')
TOP_ERRORS = 3
SHM_SUFFIX_CHARS = 8              # /dev/shm/asp-replay-<last 8 characters of the run name>


# ---- inputs --------------------------------------------------------------------------------
def load_events(run):
    """The run's trace events the adapter uses, slimmed, in CLOCK_MONOTONIC order."""
    events = []
    for f in sorted(run.glob('trace-*.jsonl')):
        for line in f.open():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get('kind') in FORWARD:
                events.append(r)
    events.sort(key=lambda r: r.get('mono_ns', r['time_ns']))
    return [slim(r) for r in events]


def oracle_states(run):
    """state id -> state record of the run's state_graph.json (what actually happened)."""
    p = run / 'state_graph.json'
    if not p.exists():
        raise SystemExit(f'{p} missing: run python -m agent_state_profiler.analysis.state_graph {run} first')
    return {s['id']: s for s in json.loads(p.read_text())['graph']['states']}


def load_live_labels(run):
    """The live run-time labeler's per-state labels, in the order they arrived."""
    p = run / 'adapter_taxonomy_states.jsonl'
    if not p.exists() and (run / 'adapter_classes.jsonl').exists():    # runs before 2026-12-02
        p = run / 'adapter_classes.jsonl'
    if not p.exists():
        raise SystemExit(f'{p} missing: the live run had no run-time labeler')
    labels = sorted((json.loads(line) for line in p.open() if line.strip()), key=lambda r: r['t_label'])
    for r in labels:
        r.setdefault('taxonomy_state', r.get('cls'))
    return labels


# ---- observed values (the oracle) ------------------------------------------------------------
def label_of(s):
    """(taxonomy state, volatile, mixed) of an oracle state: the main taxonomy state of a mixed
    state, volatile when any part holds values the world can change (same test as
    state_graph's reconstructability)."""
    taxonomy_state = s.get('taxonomy_state', s.get('class'))   # 'class': graphs built before 2026-12-02
    mixed = False
    if not taxonomy_state and s.get('taxonomy_mix'):
        mix = {k: v for k, v in s['taxonomy_mix'].items() if k in H.TAXONOMY_STATES}
        taxonomy_state = max(mix.items(), key=lambda item: item[1])[0] if mix else None
        mixed = len(mix) > 1
    if taxonomy_state not in H.TAXONOMY_STATES:
        taxonomy_state = 'Unknown'
    volatile = (s.get('volatile_frac') or 0) > 0
    return taxonomy_state, volatile, mixed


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


def observed_priority(s):
    return (s.get('criticality') or {}).get('level', 'medium')


def train_table(runs, taxonomy='oracle'):
    """(kind, taxonomy_state, volatile) -> most common observed reuse / priority in the training runs.
    taxonomy: what the adapter will know at run time - 'oracle' labels, or 'fixed' (only the
    kinds fixed by definition; every other state is Unknown, not volatile). Each state also
    counts under volatile=None, the entry HistoryPolicy falls back to."""
    fixed, _ = fixed_taxonomy_states()
    counts = defaultdict(lambda: dict(reuse=Counter(), priority=Counter()))
    for run in runs:
        for s in oracle_states(Path(run)).values():
            taxonomy_state, volatile, _ = label_of(s)
            if taxonomy == 'fixed':
                taxonomy_state, volatile = fixed.get(s['object'], 'Unknown'), False
            for key in ((s['object'], taxonomy_state, volatile), (s['object'], taxonomy_state, None)):
                counts[key]['reuse'][observed_reuse(s)] += 1
                counts[key]['priority'][observed_priority(s)] += 1
    return {key: dict(reuse=c['reuse'].most_common(1)[0][0], priority=c['priority'].most_common(1)[0][0])
            for key, c in counts.items()}


# ---- scoring -------------------------------------------------------------------------------
def score(pairs, weights=None):
    """Accuracy of (predicted, observed) pairs, their confusion, and with weights (bytes) the
    weighted accuracy."""
    if not pairs:
        return None
    n = len(pairs)
    correct = sum(1 for predicted, observed in pairs if predicted == observed)
    out = dict(n=n, accuracy=round(correct / n, 3),
               confusion=Counter(f'{observed}->{predicted}' for predicted, observed in pairs).most_common())
    if weights:
        total = sum(weights)
        correct_weight = sum(w for (predicted, observed), w in zip(pairs, weights) if predicted == observed)
        out['byte_accuracy'] = round(correct_weight / total, 3) if total else None
    return out


def _hint_word_timeline(history):
    """From the adapter's (t, handle, word) history: the first and last unpacked word per
    state, and when each state was first hinted discardable."""
    first, last, discardable_since = {}, {}, {}
    for t, handle, word in history:
        fields = H.unpack(word, H.FULL)
        first.setdefault(handle, fields)
        last[handle] = fields
        if fields['discardable'] and handle not in discardable_since:
            discardable_since[handle] = t
    return first, last, discardable_since


def _reuse_hint(fields):
    """The reuse hint as scored: next_turn counts as in_task."""
    reuse = H.REUSE[fields['reuse']]
    return 'in_task' if reuse == 'next_turn' else reuse


def _unsafe_uses(adapter, discardable_since):
    """Completed uses of a state after the adapter first hinted it discardable."""
    by_access, by_kind = Counter(), Counter()
    for edge in adapter.edges:
        since = discardable_since.get(edge.state_handle)
        if since is None or edge.t_ns is None or edge.t_ns <= since or edge.phase == 'planned':
            continue
        by_access[edge.access] += 1
        state = adapter.states.get(edge.state_handle)
        by_kind[f"{state.kind if state else '?'} {edge.access}"] += 1
    return by_access, by_kind


def evaluate(adapter, oracle):
    """Score the adapter's hint words against the oracle, per state both know."""
    first, last, discardable_since = _hint_word_timeline(adapter.history)
    common = [h for h in oracle if h in first]
    weights = [oracle[h].get('bytes') or 0 for h in common]
    reuse = [(_reuse_hint(first[h]), observed_reuse(oracle[h])) for h in common]
    priority_at_creation = [(H.PRIORITY[first[h]['priority']], oracle[h]['criticality']['level']) for h in common]
    priority_final = [(H.PRIORITY[last[h]['priority']], oracle[h]['criticality']['level']) for h in common]
    discardable = [(bool(last[h]['discardable']), bool(oracle[h]['discardable'])) for h in common]
    recon = [(H.RECON[last[h]['recon']], observed_recon(oracle[h])) for h in common]
    unsafe, unsafe_by_kind = _unsafe_uses(adapter, discardable_since)
    reuse_by_kind = defaultdict(list)
    for handle, pair in zip(common, reuse):
        reuse_by_kind[oracle[handle]['object']].append(pair)
    return dict(
        states_scored=len(common), states_adapter=len(adapter.states), states_oracle=len(oracle),
        reuse_at_creation=score(reuse, weights),
        reuse_by_kind={k: score(v) for k, v in reuse_by_kind.items()},
        priority_at_creation=score(priority_at_creation, weights),
        priority_final=score(priority_final, weights),
        discardable_final=score(discardable, weights),
        unsafe_uses_after_discardable=dict(unsafe),
        unsafe_uses_by_kind=dict(unsafe_by_kind.most_common()),
        reconstructability_final=score(recon, weights))


# ---- the replay ----------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('--policy', choices=['rules', 'history'], default='rules')
    ap.add_argument('--train', nargs='*', default=[])
    ap.add_argument('--taxonomy', choices=['oracle', 'fixed', 'live'], default='oracle')
    ap.add_argument('--backend', choices=['none', 'log', 'shm'], default='log')
    ap.add_argument('--layout', choices=list(H.LAYOUTS), default='full')
    ap.add_argument('--out', type=Path)
    return ap.parse_args()


def make_policy(args):
    if args.policy != 'history':
        return H.RulesPolicy()
    # a live run knows only the fixed kinds at creation; its labels arrive later
    train_taxonomy = 'fixed' if args.taxonomy == 'live' else args.taxonomy
    return H.HistoryPolicy(train_table(args.train, train_taxonomy))


def make_backend(name, run, tag, layout):
    if name == 'log':
        return LogBackend(run / f'adapter_replay_{tag}.jsonl', layout)
    if name == 'shm':
        return ShmBackend(f'/dev/shm/asp-replay-{run.name[-SHM_SUFFIX_CHARS:]}', layout)
    return Backend(layout)


def replay(adapter, events, labels, external):
    """Apply the events in order; inject each live label once the replay clock reaches the
    time it arrived (t_label); labels that arrived after the last event come at the end."""
    next_label = 0
    for m in events:
        t = m.get('t') or 0
        while next_label < len(labels) and labels[next_label]['t_label'] <= t:
            _set_label(adapter, labels[next_label])
            next_label += 1
        apply(adapter, m, external)
    for r in labels[next_label:]:
        _set_label(adapter, r)


def _set_label(adapter, r):
    adapter.set_taxonomy_state(r['handle'], r['taxonomy_state'], r['volatile'], r['mixed'], t=r['t_label'])


def _top_errors(confusion):
    """The most common 'observed->predicted' pairs that disagree."""
    errors = []
    for pair in confusion:
        observed, predicted = pair[0].split('->')[0], pair[0].split('->')[1]
        if observed != predicted:
            errors.append(pair)
    return errors[:TOP_ERRORS]


def print_summary(run, args, events, out, stats, dest):
    print(f"{run.name}: policy {args.policy}, taxonomy states {args.taxonomy}, {len(events)} events, "
          f"{out['states_scored']}/{out['states_oracle']} states scored")
    for name in SCORED_FIELDS:
        s = out[name]
        if s:
            print(f"  {name:26s} acc {s['accuracy']:.3f}  bytes {s.get('byte_accuracy')}  top errors "
                  f"{_top_errors(s['confusion'])}")
    by_kind = f" by kind {out['unsafe_uses_by_kind']}" if out.get('unsafe_uses_by_kind') else ''
    print(f"  unsafe uses after discardable: {out['unsafe_uses_after_discardable']}" + by_kind)
    adapter_us = stats.get('adapter_us') or {}
    print(f"  OS requests {stats['requests']}, hint word updates {stats['hint_updates']}, "
          f"adapter per event p50 {adapter_us.get('p50')} us p99 {adapter_us.get('p99')} us -> {dest.name}")


def main():
    args = parse_args()
    run = args.run
    oracle = oracle_states(run)
    fixed, external = fixed_taxonomy_states()
    if args.taxonomy == 'oracle':
        oracle_labels = {h: label_of(s) for h, s in oracle.items()}
        fixed_at_creation = fixed_lookup(fixed)

        def taxonomy_at_creation(handle, kind):
            return oracle_labels.get(handle) or fixed_at_creation(handle, kind)
    else:                        # fixed, and live (labels arrive later through set_taxonomy_state)
        taxonomy_at_creation = fixed_lookup(fixed)
    policy = make_policy(args)
    layout = H.LAYOUTS[args.layout]
    tag = f'{args.policy}-{args.taxonomy}'
    backend = make_backend(args.backend, run, tag, layout)
    adapter = Adapter(backend, policy, layout, taxonomy_at_creation=taxonomy_at_creation,
                      composite=composite_kinds())
    events = load_events(run)
    live_labels = load_live_labels(run) if args.taxonomy == 'live' else []
    replay(adapter, events, live_labels, external)
    stats = adapter.close()

    label_timing = adapter.label_timing(by_content_kinds()) if live_labels else None
    out = dict(run=str(run), policy=args.policy, train=args.train, taxonomy_states=args.taxonomy,
               layout=args.layout, hint_word_bits=H.bits(layout), events=len(events), adapter=stats,
               label_timing=label_timing, **evaluate(adapter, oracle))
    dest = args.out or run / f'adapter_eval_{tag}.json'
    dest.write_text(json.dumps(out, indent=2, default=str))
    print_summary(run, args, events, out, stats, dest)


if __name__ == '__main__':
    main()
