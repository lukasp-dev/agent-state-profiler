"""Taxonomy states of the states in the Action-State graph (used by state_graph.py).

A state's taxonomy state (Semantic / Episodic / Procedural / Execution / Persona / Environment)
comes, in order of preference, from
  1. its own label: taxonomy_by_state in the mapping file (configs/taxonomy/
     kind_taxonomy_states.json, filled by the labeling step), or the logical segments it is made
     of when they all agree (state_units.json + state_labels.jsonl of taxonomy/offline_labeler.py)
  2. its object kind, when the mapping file fixes the kind's taxonomy state by definition
     ('by_content' and 'composite' kinds are not fixed)
  3. the state it is a COPY_OF (same content)
A composite state (a prompt, a memory context) gets instead a taxonomy state mix: the taxonomy
states of the states it CONTAINS, weighted by bytes.

    load_taxonomy_config(path)  -> (taxonomy state per object kind, per state, external object kinds)
    segment_view(run, sha)      -> (taxonomy state mix per state from its segments, duplication per taxonomy state)
    own_taxonomy_state(sid, ...), taxonomy_mix(sid, ...)
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

NOT_FIXED_BY_KIND = ('by_content', 'composite')


def load_taxonomy_config(path):
    """(taxonomy state per object kind, taxonomy state per state id, object kinds that are the
    external world) from the mapping file; all empty when there is none."""
    if not path or not Path(path).exists():
        return {}, {}, set()
    d = json.loads(Path(path).read_text())
    return dict(d.get('objects', {})), d.get('taxonomy_by_state', {}), set(d.get('external_objects', []))


def _segment_labels(path, sha):
    """({segment id: taxonomy state}, {volatile segment ids}) of the labels made with prompt `sha`."""
    from agent_state_profiler.taxonomy.offline_labeler import label_of
    labels, volatile = {}, set()
    for line in path.open():
        r = json.loads(line)
        if r.get('prompt_sha') == sha:
            labels[r['seg_id']] = label_of(r)
            if r.get('volatile'):
                volatile.add(r['seg_id'])
    return labels, volatile


def segment_view(run, sha=None):
    """Logical segments (offline_labeler.py): per-state taxonomy state mix by bytes, duplication
    per taxonomy state. (None, None) when the run has no segment labels."""
    units_path, labels_path = run / 'state_units.json', run / 'state_labels.jsonl'
    if not units_path.exists() or not labels_path.exists():
        return None, None
    units = json.loads(units_path.read_text())
    from agent_state_profiler.taxonomy.offline_labeler import load_prompt
    sha = sha or load_prompt()[2]
    labels, volatile = _segment_labels(labels_path, sha)
    mixes, copies, unique_segments, copy_bytes, volatile_bytes = {}, Counter(), {}, Counter(), {}
    for sid, parts in units.items():
        by_state = defaultdict(float)
        for seg, nbytes in parts:
            label = labels.get(seg, 'unlabeled')
            by_state[label] += nbytes
            copies[label] += 1
            copy_bytes[label] += nbytes
            unique_segments.setdefault(seg, (label, nbytes))
            if seg in volatile:
                volatile_bytes[sid] = volatile_bytes.get(sid, 0) + nbytes
        total = sum(by_state.values())
        if total:
            mixes[sid] = {k: round(v / total, 3) for k, v in by_state.items()}
            if volatile_bytes.get(sid):
                mixes[sid]['volatile_frac'] = round(volatile_bytes[sid] / total, 3)
    unique = Counter(label for label, _ in unique_segments.values())
    unique_volatile = Counter(label for seg, (label, _) in unique_segments.items() if seg in volatile)
    unique_bytes = Counter()
    for label, nbytes in unique_segments.values():
        unique_bytes[label] += nbytes
    duplication = {label: dict(unique_segments=unique[label], volatile_segments=unique_volatile[label],
                               copies=copies[label], dup_factor=round(copies[label] / unique[label], 2),
                               unique_bytes=unique_bytes[label], copy_bytes=copy_bytes[label])
                   for label in unique}
    return mixes, duplication


def own_taxonomy_state(sid, states, deriv, kind_taxonomy, state_taxonomy, seen=()):
    """The single taxonomy state of a state (see the module doc, steps 1-3), or None."""
    label = state_taxonomy.get(sid)
    if label is None:
        label = kind_taxonomy.get(states[sid]['object']) if sid in states else None
        label = None if label in NOT_FIXED_BY_KIND else label
    if label is None:
        for src, rel in deriv.get(sid, {}).items():
            if rel == 'COPY_OF' and src not in seen:
                label = own_taxonomy_state(src, states, deriv, kind_taxonomy, state_taxonomy, seen + (sid,))
                if label:
                    break
    return label


def taxonomy_mix(sid, states, deriv, kind_taxonomy, state_taxonomy, seen=()):
    """{taxonomy state: share of bytes} of the states sid CONTAINS (recursively through
    unlabeled composites; 'unlabeled' where nothing is known), or None."""
    out = defaultdict(float)
    for src, rel in deriv.get(sid, {}).items():
        if rel != 'CONTAINS' or src in seen or src not in states:
            continue
        weight = states[src].get('bytes') or 1
        label = own_taxonomy_state(src, states, deriv, kind_taxonomy, state_taxonomy)
        if label:
            out[label] += weight
        else:
            sub = taxonomy_mix(src, states, deriv, kind_taxonomy, state_taxonomy, seen + (sid,))
            for k, v in (sub or {'unlabeled': 1}).items():
                out[k] += v * weight
    total = sum(out.values())
    return {k: round(v / total, 3) for k, v in out.items()} if total else None
