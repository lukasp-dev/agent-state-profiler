"""Label state segments with the taxonomy (offline LLM labeler), export a review sample,
and measure agreement with human labels.

    # what would be labeled (no LLM)
    python -m agent_state_profiler.taxonomy.offline_labeler <run> stats
    # label every unique segment with an OpenAI-compatible server (e.g. the run's vLLM)
    python -m agent_state_profiler.taxonomy.offline_labeler <run> label --base-url http://127.0.0.1:18080/v1 \\
        --model Qwen/Qwen3-32B [--limit N]
    # stratified sample for a person to label (CSV with an empty human_taxonomy_state column)
    python -m agent_state_profiler.taxonomy.offline_labeler <run> review-sample --n 100 --out review.csv
    # agreement of LLM labels with the filled-in CSV
    python -m agent_state_profiler.taxonomy.offline_labeler <run> agreement review.csv

Input: state_content-*.jsonl (full text per state, written by state_access.py). For runs
recorded before that existed, --from-trace rebuilds the texts of runner chunks and Mem0
memories from the trace's arguments and results.

Each state is split into segments (segments.py); a segment is labeled once per prompt
version, however many states contain it (logical dedup). Output, in the run directory:
  state_units.json    state_id -> [[seg_id, bytes], ...] (the physical composition)
  state_labels.jsonl  seg_id, taxonomy state, mixed, confidence, reason, prompt_sha, model
The prompt is configs/taxonomy/label_prompt.md (between the ---PROMPT--- markers); labels made
with another prompt version are kept but not used.
"""
import argparse
import csv
import glob
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from agent_state_profiler.taxonomy.segments import split, split_messages
from agent_state_profiler.paths import REPO_ROOT

REPO = REPO_ROOT
PROMPT_FILE = REPO / 'configs' / 'taxonomy' / 'label_prompt.md'
# Function axis. The location axis (internal: held by the agent / external: the world itself)
# is not a taxonomy state; state_graph.py sets it from external_objects in kind_taxonomy_states.json.
TAXONOMY_STATES = ('Semantic', 'Episodic', 'Procedural', 'Execution', 'Persona')
TAXONOMY_STATES = TAXONOMY_STATES


def label_of(r):
    """The taxonomy state of a label record (runs labeled before 2026-12-02 wrote 'class')."""
    return r.get('taxonomy_state') or r.get('class')


def load_prompt(path=PROMPT_FILE):
    text = Path(path).read_text()
    # split only on marker lines (the file's own description mentions the marker inline)
    parts = re.split(r'^---PROMPT---[ \t]*$', text, flags=re.M)
    if len(parts) < 3:
        sys.exit(f'{path}: no ---PROMPT--- section')
    system = parts[1].strip()
    m = re.search(r'```\n(.*?)```', parts[2], re.S)
    user = m.group(1) if m else 'Context: {context}\nUnit:\n<<<\n{unit}\n>>>\n'
    sha = hashlib.sha256((system + '\0' + user).encode()).hexdigest()[:12]
    return system, user, sha


def states_from_content(run):
    latest, texts = {}, {}
    for f in sorted(run.glob('state_content-*.jsonl')):
        for line in f.open():
            r = json.loads(line)
            if 'text_md5' in r:                # a prompt message, shared by prompts
                texts[r['text_md5']] = r['text']
            else:
                latest[r['state_id']] = r      # last version written wins
    for r in latest.values():
        if 'parts' in r:
            r['parts'] = [(role, texts.get(h, '')) for role, h in r['parts']]
    return latest


def backfill_prompts(run):
    """Prompt texts for runs made before prompts were stored: the runner's OpenAI-SDK debug
    log has every request body, and its messages hash to the traced prompt id."""
    import ast

    def md5(t):     # same as state_access.md5 (importing state_access needs a live run's ASP_OUT)
        return hashlib.md5(t.encode('utf-8', 'replace')).hexdigest()

    def message_text(m):    # same as state_access.message_text
        c = m.get('content') if isinstance(m, dict) else None
        if isinstance(c, list):
            c = '\n'.join(x.get('text', '') for x in c if isinstance(x, dict))
        return c if isinstance(c, str) else ''
    log = run / 'runner.log'
    if not log.exists():
        sys.exit(f'no {log}')
    traced = set()
    for f in run.glob('trace-*.jsonl'):
        for line in f.open():
            if '"runner.llm_prompt"' in line:
                traced.add(json.loads(line)['state_id'])
    out, seen, n = run / 'state_content-prompts.jsonl', set(), 0
    with out.open('w') as f:
        for line in log.open(errors='replace'):
            if 'Request options: ' not in line or "'messages'" not in line:
                continue
            try:
                msgs = ast.literal_eval(line.split('Request options: ', 1)[1].strip())['json_data']['messages']
            except (ValueError, SyntaxError, KeyError, TypeError):
                continue
            sid = 'runner:prompt:' + md5(json.dumps(msgs, default=str))
            if sid not in traced or sid in seen:
                continue
            seen.add(sid)
            parts = []
            for m in msgs:
                t = message_text(m)
                h = md5(t)
                parts.append([m.get('role'), h])
                if h not in seen:
                    seen.add(h)
                    f.write(json.dumps({'text_md5': h, 'text': t}, ensure_ascii=False) + '\n')
            f.write(json.dumps({'state_id': sid, 'object': 'runner.llm_prompt', 'version': md5(json.dumps(parts)),
                                'parts': parts}) + '\n')
            n += 1
    print(f'{n} of {len(traced)} traced prompts recovered from {log.name} -> {out.name}')


def states_from_trace(run):
    out, starts = {}, {}
    for f in sorted(glob.glob(str(run / 'trace-*.jsonl'))):
        for line in open(f):
            e = json.loads(line)
            if e['kind'] == 'action_start':
                starts[e['action_id']] = e
                if e.get('operation') == 'memory.http':
                    a = e.get('args') or []
                    if a and str(a[0]).endswith('/add') and isinstance(a[1], dict) and a[1].get('chunk'):
                        t = a[1]['chunk']
                        sid = 'chunk:' + hashlib.md5(t.encode()).hexdigest()
                        out[sid] = dict(state_id=sid, object='runner.memory_chunk', text=t)
            elif e['kind'] == 'action_end' and starts.get(e['action_id'], {}).get('operation') == 'mem0.add':
                for r in ((e.get('result') or {}).get('results') or []):
                    if r.get('id') and r.get('memory') and r.get('event') in ('ADD', 'UPDATE'):
                        sid = f"mem0:memory:{r['id']}"
                        out[sid] = dict(state_id=sid, object='mem0.memory', text=r['memory'])
    return out


def build_units(run, from_trace):
    states = states_from_trace(run) if from_trace else states_from_content(run)
    if not states:
        sys.exit('no state texts: no state_content-*.jsonl (use --from-trace for older runs)')
    # kinds whose taxonomy state is fixed by definition (configs/taxonomy/kind_taxonomy_states.json) need no labels
    taxonomy_file = REPO_ROOT / 'configs' / 'taxonomy' / 'kind_taxonomy_states.json'
    fixed = {o for o, c in json.loads(taxonomy_file.read_text()).get('objects', {}).items()
             if c not in ('by_content', 'composite')} if taxonomy_file.exists() else set()
    units, segs = {}, {}
    for sid, r in states.items():
        if r['object'] in fixed:
            continue
        parts = split_messages(r['parts']) if 'parts' in r else split(r['object'], r['text'])
        units[sid] = [[s.seg_id, len(s.text.encode())] for s in parts]
        for s in parts:
            segs.setdefault(s.seg_id, dict(seg_id=s.seg_id, text=s.text, objects=Counter(), fields=Counter(), copies=0))
            g = segs[s.seg_id]
            g['objects'][r['object']] += 1
            g['fields'][f'{s.field}/{s.block}'] += 1
            g['copies'] += 1
    (run / 'state_units.json').write_text(json.dumps(units))
    return states, units, segs


def context_of(g):
    obj = g['objects'].most_common(1)[0][0]
    fb = g['fields'].most_common(1)[0][0]
    return f"object {obj}, part {fb}"


def cached(run, sha):
    out = {}
    p = run / 'state_labels.jsonl'
    if p.exists():
        for line in p.open():
            r = json.loads(line)
            if r.get('prompt_sha') == sha:
                out[r['seg_id']] = r
    return out


def parse(text):
    m = re.search(r'\{.*\}', text or '', re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except ValueError:
        return None
    c = str(d.get('class', '')).strip().capitalize()      # the prompt asks the LLM for "class"
    if c not in TAXONOMY_STATES:
        return None
    return dict(taxonomy_state=c, volatile=bool(d.get('volatile')), mixed=bool(d.get('mixed')),
                confidence=d.get('confidence'), reason=d.get('reason'))


def call(base_url, model, system, user, timeout=300, max_tokens=300, reasoning_effort=None):
    import requests
    body = {'model': model, 'temperature': 0, 'max_tokens': max_tokens,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
            'chat_template_kwargs': {'enable_thinking': False}}
    if reasoning_effort:     # gpt-oss always reasons; keep it short and leave room for the answer
        body['reasoning_effort'] = reasoning_effort
    r = requests.post(base_url.rstrip('/') + '/chat/completions', json=body, timeout=timeout,
                      headers={'Authorization': 'Bearer local-placeholder'})
    r.raise_for_status()
    return r.json()['choices'][0]['message'].get('content') or ''


def cmd_stats(run, segs, units, states):
    copies = sum(g['copies'] for g in segs.values())
    print(f"{len(states)} states -> {copies} segment copies, {len(segs)} unique segments "
          f"(duplication {copies / max(1, len(segs)):.2f})")
    by_obj = Counter()
    for sid, r in states.items():
        by_obj[r['object']] += 1
    print('states by object:', dict(by_obj))
    fb = Counter()
    for g in segs.values():
        fb[g['fields'].most_common(1)[0][0]] += 1
    print('unique segments by part:', dict(fb.most_common()))


def cmd_label(run, segs, a):
    system, user_t, sha = load_prompt(a.prompt)
    done = cached(run, sha)
    todo = [g for g in segs.values() if g['seg_id'] not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f'prompt {sha} ({len(system)} chars): {len(done)} cached, {len(todo)} to label with {a.model}')
    ok = bad = 0
    t0 = time.time()
    with (run / 'state_labels.jsonl').open('a') as f:
        for i, g in enumerate(todo):
            user = user_t.replace('{context}', context_of(g)).replace('{unit}', g['text'])
            res = raw = None
            for attempt in range(2):
                try:
                    res = parse(raw := call(a.base_url, a.model, system, user,
                                     max_tokens=a.max_tokens, reasoning_effort=a.reasoning_effort))
                except Exception as e:
                    print(f'  {g["seg_id"]}: {type(e).__name__}: {e}')
                if res:
                    break
            if not res:
                bad += 1
                if bad <= 3:    # show what came back, so a format problem is visible at once
                    print(f'  unparseable {g["seg_id"]}: {(raw or "")[:200]!r}')
                continue
            ok += 1
            f.write(json.dumps(dict(seg_id=g['seg_id'], taxonomy_state=res['taxonomy_state'], volatile=res['volatile'],
                                    mixed=res['mixed'],
                                    confidence=res['confidence'], reason=res['reason'],
                                    prompt_sha=sha, model=a.model)) + '\n')
            f.flush()
            if (i + 1) % 50 == 0:
                print(f'  {i + 1}/{len(todo)} ({(time.time() - t0) / (i + 1):.2f} s/segment)')
    print(f'labeled {ok}, unparseable {bad}')


def cmd_review(run, segs, a):
    _, _, sha = load_prompt(a.prompt)
    labels = cached(run, sha)
    pool = [g for g in segs.values() if g['seg_id'] in labels] or list(segs.values())
    rnd = random.Random(a.seed)
    by = defaultdict(list)
    for g in pool:
        by[label_of(labels.get(g['seg_id'], {})) or '?'].append(g)
    # stratified: equal share per predicted taxonomy state, rest at random
    per = max(1, a.n // max(1, len(by)))
    pick = []
    for c, gs in by.items():
        rnd.shuffle(gs)
        pick += gs[:per]
    rest = [g for g in pool if g not in pick]
    rnd.shuffle(rest)
    pick += rest[:max(0, a.n - len(pick))]
    rnd.shuffle(pick)
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seg_id', 'context', 'text', 'human_taxonomy_state', 'human_volatile', 'note'])
        for g in pick:
            w.writerow([g['seg_id'], context_of(g), g['text'], '', '', ''])
    print(f'{len(pick)} segments -> {a.out} (fill human_taxonomy_state with one of {", ".join(TAXONOMY_STATES)} '
          f'and human_volatile with yes/no; '
          f'LLM labels are not in the file, so the review is blind)')


def cmd_agreement(run, a):
    _, _, sha = load_prompt(a.prompt)
    labels = cached(run, sha)
    pairs = []
    for row in csv.DictReader(open(a.csv)):
        h = (row.get('human_taxonomy_state') or row.get('human_class') or '').strip().capitalize()
        if h in TAXONOMY_STATES and row['seg_id'] in labels:
            pairs.append((h, label_of(labels[row['seg_id']])))
    if not pairs:
        sys.exit('no rows with both a human_taxonomy_state and an LLM label (same prompt version)')
    n = len(pairs)
    acc = sum(h == m for h, m in pairs) / n
    ph, pm = Counter(h for h, _ in pairs), Counter(m for _, m in pairs)
    pe = sum(ph[c] * pm[c] for c in TAXONOMY_STATES) / n / n
    kappa = (acc - pe) / (1 - pe) if pe < 1 else 1.0
    print(f'{n} segments: accuracy {acc:.3f}, Cohen kappa {kappa:.3f} (prompt {sha})')
    print('confusion (rows human, columns LLM):')
    cols = [c[:5] for c in TAXONOMY_STATES]
    print(' ' * 12 + ''.join(f'{c:>7}' for c in cols))
    conf = Counter(pairs)
    for h in TAXONOMY_STATES:
        if ph[h] or pm[h]:
            print(f'{h:<12}' + ''.join(f'{conf[(h, m)]:>7}' for m in TAXONOMY_STATES))
    vol = []
    for row in csv.DictReader(open(a.csv)):
        hv = (row.get('human_volatile') or '').strip().lower()
        if hv in ('yes', 'no', 'true', 'false', 'y', 'n') and row['seg_id'] in labels:
            vol.append((hv in ('yes', 'true', 'y'), bool(labels[row['seg_id']].get('volatile'))))
    if vol:
        print(f'volatile: {len(vol)} segments, agreement {sum(h == m for h, m in vol) / len(vol):.3f}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('cmd', choices=['stats', 'label', 'review-sample', 'agreement', 'backfill-prompts'])
    ap.add_argument('csv', nargs='?', help='agreement: the reviewed CSV')
    ap.add_argument('--from-trace', action='store_true', help='rebuild texts from the trace (older runs)')
    ap.add_argument('--prompt', type=Path, default=PROMPT_FILE)
    ap.add_argument('--base-url', default='http://127.0.0.1:18080/v1')
    ap.add_argument('--model', default='Qwen/Qwen3-32B')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--max-tokens', type=int, default=300, help='answer cap (reasoning models need more)')
    ap.add_argument('--reasoning-effort', help='gpt-oss: low|medium|high')
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='review.csv')
    a = ap.parse_args()
    if a.cmd == 'agreement':
        cmd_agreement(a.run, a)
        return
    if a.cmd == 'backfill-prompts':
        backfill_prompts(a.run)
        return
    states, units, segs = build_units(a.run, a.from_trace)
    if a.cmd == 'stats':
        cmd_stats(a.run, segs, units, states)
    elif a.cmd == 'label':
        cmd_label(a.run, segs, a)
    else:
        cmd_review(a.run, segs, a)


if __name__ == '__main__':
    main()
