"""Label state segments with the taxonomy (offline LLM labeler), export a review sample,
and measure agreement with human labels.

The taxonomy state of a state is its label: Semantic / Episodic / Procedural / Execution /
Persona. This module labels the segments (labeling units, segments.py) of a finished run;
scripts/run/label.sh runs it after a run, and analysis/state_graph.py reads its output.

    # what would be labeled (no LLM)
    python -m agent_state_profiler.taxonomy.offline_labeler <run> stats
    # label every unique segment with an OpenAI-compatible server (e.g. the run's vLLM)
    python -m agent_state_profiler.taxonomy.offline_labeler <run> label --base-url http://127.0.0.1:18080/v1 \\
        --model Qwen/Qwen3-32B [--limit N]
    # stratified sample for a person to label (CSV with an empty human_taxonomy_state column)
    python -m agent_state_profiler.taxonomy.offline_labeler <run> review-sample --n 100 --out review.csv
    # agreement of LLM labels with the filled-in CSV
    python -m agent_state_profiler.taxonomy.offline_labeler <run> agreement review.csv
    # prompt texts of runs made before prompts were stored, from runner.log
    python -m agent_state_profiler.taxonomy.offline_labeler <run> backfill-prompts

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
import ast
import csv
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from agent_state_profiler.paths import REPO_ROOT
from agent_state_profiler.taxonomy.segments import split, split_messages

PROMPT_FILE = REPO_ROOT / 'configs' / 'taxonomy' / 'label_prompt.md'
KIND_TAXONOMY_FILE = REPO_ROOT / 'configs' / 'taxonomy' / 'kind_taxonomy_states.json'
# Function axis. The location axis (internal: held by the agent / external: the world itself)
# is not a taxonomy state; state_graph.py sets it from external_objects in kind_taxonomy_states.json.
TAXONOMY_STATES = ('Semantic', 'Episodic', 'Procedural', 'Execution', 'Persona')
DEFAULT_USER_TEMPLATE = 'Context: {context}\nUnit:\n<<<\n{unit}\n>>>\n'
PROMPT_SHA_CHARS = 12
LABEL_TRIES = 2
PRINTED_UNPARSEABLE = 3          # show what came back for the first few, so a format problem is visible
PROGRESS_EVERY = 50
YES = ('yes', 'true', 'y')
NO = ('no', 'false', 'n')


def label_of(r):
    """The taxonomy state of a label record (runs labeled before 2026-12-02 wrote 'class')."""
    return r.get('taxonomy_state') or r.get('class')


def load_prompt(path=PROMPT_FILE):
    """(system prompt, user template, prompt sha) from the ---PROMPT--- section of path."""
    text = Path(path).read_text()
    # split only on marker lines (the file's own description mentions the marker inline)
    parts = re.split(r'^---PROMPT---[ \t]*$', text, flags=re.M)
    if len(parts) < 3:
        sys.exit(f'{path}: no ---PROMPT--- section')
    system = parts[1].strip()
    template = re.search(r'```\n(.*?)```', parts[2], re.S)
    user = template.group(1) if template else DEFAULT_USER_TEMPLATE
    sha = hashlib.sha256((system + '\0' + user).encode()).hexdigest()[:PROMPT_SHA_CHARS]
    return system, user, sha


# ---- state texts ---------------------------------------------------------------------------
def states_from_content(run):
    """state_id -> its last state_content record; a prompt's parts as [(role, text)]."""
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


def _md5(text):
    """Same as state_access.md5 (importing state_access needs a live run's ASP_OUT)."""
    return hashlib.md5(text.encode('utf-8', 'replace')).hexdigest()


def _message_text(m):
    """Same as state_access.message_text."""
    content = m.get('content') if isinstance(m, dict) else None
    if isinstance(content, list):
        content = '\n'.join(x.get('text', '') for x in content if isinstance(x, dict))
    return content if isinstance(content, str) else ''


def _traced_prompt_ids(run):
    traced = set()
    for f in run.glob('trace-*.jsonl'):
        for line in f.open():
            if '"runner.llm_prompt"' in line:
                traced.add(json.loads(line)['state_id'])
    return traced


def _logged_requests(log):
    """The messages of every request body in the OpenAI SDK's debug log."""
    for line in log.open(errors='replace'):
        if 'Request options: ' not in line or "'messages'" not in line:
            continue
        try:
            options = ast.literal_eval(line.split('Request options: ', 1)[1].strip())
            yield options['json_data']['messages']
        except (ValueError, SyntaxError, KeyError, TypeError):
            continue


def backfill_prompts(run):
    """Prompt texts for runs made before prompts were stored: the runner's OpenAI-SDK debug
    log has every request body, and its messages hash to the traced prompt id."""
    log = run / 'runner.log'
    if not log.exists():
        sys.exit(f'no {log}')
    traced = _traced_prompt_ids(run)
    out, seen, n = run / 'state_content-prompts.jsonl', set(), 0
    with out.open('w') as f:
        for messages in _logged_requests(log):
            state_id = 'runner:prompt:' + _md5(json.dumps(messages, default=str))
            if state_id not in traced or state_id in seen:
                continue
            seen.add(state_id)
            parts = []
            for m in messages:
                text = _message_text(m)
                text_md5 = _md5(text)
                parts.append([m.get('role'), text_md5])
                if text_md5 not in seen:
                    seen.add(text_md5)
                    f.write(json.dumps({'text_md5': text_md5, 'text': text}, ensure_ascii=False) + '\n')
            f.write(json.dumps({'state_id': state_id, 'object': 'runner.llm_prompt',
                                'version': _md5(json.dumps(parts)), 'parts': parts}) + '\n')
            n += 1
    print(f'{n} of {len(traced)} traced prompts recovered from {log.name} -> {out.name}')


def _chunk_sent_to_memory(start):
    """The chunk text of a memory.http /add request, or None."""
    args = start.get('args') or []
    if args and str(args[0]).endswith('/add') and isinstance(args[1], dict) and args[1].get('chunk'):
        return args[1]['chunk']
    return None


def states_from_trace(run):
    """Texts of runner chunks and Mem0 memories rebuilt from the trace (older runs)."""
    out, starts = {}, {}
    for f in sorted(run.glob('trace-*.jsonl')):
        for line in open(f):
            e = json.loads(line)
            if e['kind'] == 'action_start':
                starts[e['action_id']] = e
                chunk = _chunk_sent_to_memory(e) if e.get('operation') == 'memory.http' else None
                if chunk:
                    state_id = 'chunk:' + hashlib.md5(chunk.encode()).hexdigest()
                    out[state_id] = dict(state_id=state_id, object='runner.memory_chunk', text=chunk)
            elif e['kind'] == 'action_end' and starts.get(e['action_id'], {}).get('operation') == 'mem0.add':
                for r in ((e.get('result') or {}).get('results') or []):
                    if r.get('id') and r.get('memory') and r.get('event') in ('ADD', 'UPDATE'):
                        state_id = f"mem0:memory:{r['id']}"
                        out[state_id] = dict(state_id=state_id, object='mem0.memory', text=r['memory'])
    return out


def _fixed_kinds():
    """Kinds whose taxonomy state is fixed by definition: they need no labels."""
    if not KIND_TAXONOMY_FILE.exists():
        return set()
    objects = json.loads(KIND_TAXONOMY_FILE.read_text()).get('objects', {})
    return {kind for kind, c in objects.items() if c not in ('by_content', 'composite')}


def build_units(run, from_trace):
    """Split every state to label into segments; write state_units.json.
    Returns (states, units, segs): segs is seg_id -> dict(text, objects, fields, copies)."""
    states = states_from_trace(run) if from_trace else states_from_content(run)
    if not states:
        sys.exit('no state texts: no state_content-*.jsonl (use --from-trace for older runs)')
    fixed = _fixed_kinds()
    units, segs = {}, {}
    for state_id, r in states.items():
        if r['object'] in fixed:
            continue
        parts = split_messages(r['parts']) if 'parts' in r else split(r['object'], r['text'])
        units[state_id] = [[s.seg_id, len(s.text.encode())] for s in parts]
        for s in parts:
            seg = segs.setdefault(s.seg_id, dict(seg_id=s.seg_id, text=s.text, objects=Counter(),
                                                 fields=Counter(), copies=0))
            seg['objects'][r['object']] += 1
            seg['fields'][f'{s.field}/{s.block}'] += 1
            seg['copies'] += 1
    (run / 'state_units.json').write_text(json.dumps(units))
    return states, units, segs


def context_of(seg):
    """The prompt's context line: the segment's most common object kind and part."""
    obj = seg['objects'].most_common(1)[0][0]
    field_block = seg['fields'].most_common(1)[0][0]
    return f"object {obj}, part {field_block}"


def cached(run, sha):
    """seg_id -> label record of state_labels.jsonl made with prompt version sha."""
    out = {}
    p = run / 'state_labels.jsonl'
    if p.exists():
        for line in p.open():
            r = json.loads(line)
            if r.get('prompt_sha') == sha:
                out[r['seg_id']] = r
    return out


# ---- the LLM -------------------------------------------------------------------------------
def parse(text):
    """The label in an LLM answer (the first {...} JSON object), or None."""
    found = re.search(r'\{.*\}', text or '', re.S)
    if not found:
        return None
    try:
        d = json.loads(found.group(0))
    except ValueError:
        return None
    taxonomy_state = str(d.get('class', '')).strip().capitalize()      # the prompt asks the LLM for "class"
    if taxonomy_state not in TAXONOMY_STATES:
        return None
    return dict(taxonomy_state=taxonomy_state, volatile=bool(d.get('volatile')), mixed=bool(d.get('mixed')),
                confidence=d.get('confidence'), reason=d.get('reason'))


def call(base_url, model, system, user, timeout=300, max_tokens=300, reasoning_effort=None):
    """One chat completion (no thinking); the answer text."""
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


# ---- commands ------------------------------------------------------------------------------
def cmd_stats(segs, states):
    copies = sum(seg['copies'] for seg in segs.values())
    print(f"{len(states)} states -> {copies} segment copies, {len(segs)} unique segments "
          f"(duplication {copies / max(1, len(segs)):.2f})")
    by_object = Counter(r['object'] for r in states.values())
    print('states by object:', dict(by_object))
    by_part = Counter(seg['fields'].most_common(1)[0][0] for seg in segs.values())
    print('unique segments by part:', dict(by_part.most_common()))


def _label_one(seg, system, user_template, a):
    """(parsed label or None, last raw answer) after up to LABEL_TRIES calls."""
    user = user_template.replace('{context}', context_of(seg)).replace('{unit}', seg['text'])
    result = raw = None
    for _ in range(LABEL_TRIES):
        try:
            raw = call(a.base_url, a.model, system, user, max_tokens=a.max_tokens,
                       reasoning_effort=a.reasoning_effort)
            result = parse(raw)
        except Exception as e:
            print(f'  {seg["seg_id"]}: {type(e).__name__}: {e}')
        if result:
            break
    return result, raw


def cmd_label(run, segs, a):
    system, user_template, sha = load_prompt(a.prompt)
    done = cached(run, sha)
    todo = [seg for seg in segs.values() if seg['seg_id'] not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f'prompt {sha} ({len(system)} chars): {len(done)} cached, {len(todo)} to label with {a.model}')
    ok = bad = 0
    t0 = time.time()
    with (run / 'state_labels.jsonl').open('a') as f:
        for i, seg in enumerate(todo):
            result, raw = _label_one(seg, system, user_template, a)
            if not result:
                bad += 1
                if bad <= PRINTED_UNPARSEABLE:
                    print(f'  unparseable {seg["seg_id"]}: {(raw or "")[:200]!r}')
                continue
            ok += 1
            f.write(json.dumps(dict(seg_id=seg['seg_id'], taxonomy_state=result['taxonomy_state'],
                                    volatile=result['volatile'], mixed=result['mixed'],
                                    confidence=result['confidence'], reason=result['reason'],
                                    prompt_sha=sha, model=a.model)) + '\n')
            f.flush()
            if (i + 1) % PROGRESS_EVERY == 0:
                print(f'  {i + 1}/{len(todo)} ({(time.time() - t0) / (i + 1):.2f} s/segment)')
    print(f'labeled {ok}, unparseable {bad}')


def _stratified_sample(pool, labels, n, rnd):
    """An equal share per predicted taxonomy state, the rest at random; shuffled."""
    by_label = defaultdict(list)
    for seg in pool:
        by_label[label_of(labels.get(seg['seg_id'], {})) or '?'].append(seg)
    per_label = max(1, n // max(1, len(by_label)))
    pick = []
    for segs in by_label.values():
        rnd.shuffle(segs)
        pick += segs[:per_label]
    rest = [seg for seg in pool if seg not in pick]
    rnd.shuffle(rest)
    pick += rest[:max(0, n - len(pick))]
    rnd.shuffle(pick)
    return pick


def cmd_review(run, segs, a):
    _, _, sha = load_prompt(a.prompt)
    labels = cached(run, sha)
    pool = [seg for seg in segs.values() if seg['seg_id'] in labels] or list(segs.values())
    pick = _stratified_sample(pool, labels, a.n, random.Random(a.seed))
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seg_id', 'context', 'text', 'human_taxonomy_state', 'human_volatile', 'note'])
        for seg in pick:
            w.writerow([seg['seg_id'], context_of(seg), seg['text'], '', '', ''])
    print(f'{len(pick)} segments -> {a.out} (fill human_taxonomy_state with one of {", ".join(TAXONOMY_STATES)} '
          f'and human_volatile with yes/no; '
          f'LLM labels are not in the file, so the review is blind)')


def cohen_kappa(pairs):
    """(accuracy, Cohen's kappa) of (human, LLM) pairs over TAXONOMY_STATES."""
    n = len(pairs)
    accuracy = sum(h == m for h, m in pairs) / n
    human, llm = Counter(h for h, _ in pairs), Counter(m for _, m in pairs)
    chance = sum(human[c] * llm[c] for c in TAXONOMY_STATES) / n / n
    kappa = (accuracy - chance) / (1 - chance) if chance < 1 else 1.0
    return accuracy, kappa


def _print_confusion(pairs):
    print('confusion (rows human, columns LLM):')
    print(' ' * 12 + ''.join(f'{c[:5]:>7}' for c in TAXONOMY_STATES))
    human, llm = Counter(h for h, _ in pairs), Counter(m for _, m in pairs)
    confusion = Counter(pairs)
    for h in TAXONOMY_STATES:
        if human[h] or llm[h]:
            print(f'{h:<12}' + ''.join(f'{confusion[(h, m)]:>7}' for m in TAXONOMY_STATES))


def cmd_agreement(run, a):
    _, _, sha = load_prompt(a.prompt)
    labels = cached(run, sha)
    pairs = []
    for row in csv.DictReader(open(a.csv)):
        human = (row.get('human_taxonomy_state') or row.get('human_class') or '').strip().capitalize()
        if human in TAXONOMY_STATES and row['seg_id'] in labels:
            pairs.append((human, label_of(labels[row['seg_id']])))
    if not pairs:
        sys.exit('no rows with both a human_taxonomy_state and an LLM label (same prompt version)')
    accuracy, kappa = cohen_kappa(pairs)
    print(f'{len(pairs)} segments: accuracy {accuracy:.3f}, Cohen kappa {kappa:.3f} (prompt {sha})')
    _print_confusion(pairs)
    volatile = []
    for row in csv.DictReader(open(a.csv)):
        human = (row.get('human_volatile') or '').strip().lower()
        if human in YES + NO and row['seg_id'] in labels:
            volatile.append((human in YES, bool(labels[row['seg_id']].get('volatile'))))
    if volatile:
        agreement = sum(h == m for h, m in volatile) / len(volatile)
        print(f'volatile: {len(volatile)} segments, agreement {agreement:.3f}')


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
    states, _, segs = build_units(a.run, a.from_trace)
    if a.cmd == 'stats':
        cmd_stats(segs, states)
    elif a.cmd == 'label':
        cmd_label(a.run, segs, a)
    else:
        cmd_review(a.run, segs, a)


if __name__ == '__main__':
    main()
