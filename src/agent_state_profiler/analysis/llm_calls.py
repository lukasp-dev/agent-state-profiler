"""What each LLM call was given and what it answered, for the resource view.

Calls of one kind start with the same instructions, and an agent's prompt repeats the whole
conversation so far, so the first words of a prompt do not tell calls apart. For each call this keeps
the full messages (each distinct text stored once), how much of the prompt is the same as in the
previous call of the same kind, and one line that says what the call was about.

views/resource_trace.py feeds every finished LLM call of a run to Calls(); the result is the
`llm` data of resource_view.html (the "What happened, in order" table opens a call's prompt
and answer from it).
"""
import json
import os
import re
from collections import Counter

# known instructions -> what the call is for; any other prompt is named by its first words
PURPOSE = [('you extract salient, self-contained facts', 'fact extraction'),
           ('you are a personal information organizer', 'fact extraction'),
           ('you are a smart memory manager', 'update decision'),
           ('your job is to summarize a history', 'conversation summary'),
           ('your task is to extract named entities', 'entity extraction'),
           ('your task is to construct an rdf', 'relation extraction')]
RECORD = re.compile(r'\bStep (\d+):.*?\bAgent Action:', re.S)   # a stored turn of the shopping agent
ABOUT_CHARS = 110                # length of the one-line summary
KEY_CHARS = 60                   # start of the first message that groups calls of one kind
EVENT = re.compile(r'"event"\s*:\s*"(ADD|UPDATE|DELETE|NONE)"')


def _text(content):
    if content is None:
        return ''
    return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)


def messages(kwargs):
    """[(role, text)] of a chat call; [] when the trace does not hold them."""
    out = []
    for m in (kwargs or {}).get('messages') or []:
        if not isinstance(m, dict):
            return []
        t = _text(m.get('content'))
        if m.get('tool_calls'):
            t += ('\n' if t else '') + 'tool_calls: ' + _text(m['tool_calls'])
        out.append((str(m.get('role') or '?'), t))
    return out


def answer(result):
    """(text, reasoning) of a call's recorded result: a response, a consumed stream, or a string."""
    if not isinstance(result, dict):
        return _text(result), ''
    if result.get('choices'):
        m = (result['choices'][0] or {}).get('message') or {}
        t = _text(m.get('content'))
        if m.get('tool_calls'):
            t += ('\n' if t else '') + 'tool_calls: ' + _text(m['tool_calls'])
        return t.strip(), _text(m.get('reasoning') or m.get('reasoning_content')).strip()
    return _text(result.get('content')).strip(), _text(result.get('reasoning')).strip()


def overlap(prev, cur):
    """(head, tail): characters of `cur` that repeat `prev`: from the start of the prompt, and, when
    the two differ inside the last message of both, at the end of that message."""
    head = 0
    for i, (role, text) in enumerate(cur):
        if i >= len(prev) or prev[i][0] != role:
            return head, 0
        old = prev[i][1]
        if old == text:
            head += len(text)
            continue
        n = len(os.path.commonprefix([old, text]))
        tail = 0
        if i == len(cur) - 1 == len(prev) - 1:
            tail = len(os.path.commonprefix([old[n:][::-1], text[n:][::-1]]))
        return head + n, tail
    return head, 0


def purpose(first):
    """What a call is for, from the start of its first message (PURPOSE), or None."""
    s = ' '.join(first.split())
    for k, v in PURPOSE:
        if s.lower().startswith(k):
            return v
    return None


def _line(text, n=ABOUT_CHARS):
    s = ' '.join(text.split())
    return s if len(s) <= n else s[:n] + '…'


def about(kind, out):
    """One line: what came out of the call."""
    if kind == 'fact extraction':
        try:
            return f"{len(json.loads(out)['facts'])} facts"
        except (ValueError, KeyError, TypeError):
            pass
    if kind == 'update decision':
        c = Counter(EVENT.findall(out))
        if c:
            return ', '.join(f'{c[e]} {w}' for e, w in (('ADD', 'add'), ('UPDATE', 'update'), ('DELETE', 'delete'),
                                                        ('NONE', 'unchanged')) if c[e])
    return _line(out)


class Calls:
    """Fed every finished LLM call; result() gives {'texts': [...], 'calls': {action id: call}}."""

    def __init__(self):
        self.raw = []

    def add(self, action_id, pid, t, kwargs, result):
        msgs = messages(kwargs)
        if msgs:
            self.raw.append((t, pid, action_id, msgs, *answer(result)))

    def result(self):
        texts, idx, calls, last, record = [], {}, {}, {}, {}

        def ref(s):
            if s not in idx:
                idx[s] = len(texts)
                texts.append(s)
            return idx[s]
        for t, pid, aid, msgs, out, why in sorted(self.raw, key=lambda c: c[0]):
            kind = purpose(msgs[0][1])
            key = (pid, ' '.join(msgs[0][1].split())[:KEY_CHARS])
            c = dict(m=[[r, ref(s)] for r, s in msgs], n=sum(len(s) for _, s in msgs), o=out)
            if why:
                c['r'] = why
            if kind:
                c['k'] = kind
            if key in last:
                c['prev'], prev = last[key]
                c['h'], c['z'] = overlap(prev, msgs)
            last[key] = (aid, msgs)
            # the update decision that follows an extraction is about the same stored turn
            if kind == 'fact extraction':
                m = RECORD.search(msgs[-1][1])
                record[pid] = int(m.group(1)) if m else None
            if kind in ('fact extraction', 'update decision') and record.get(pid):
                c['rec'] = record[pid]
            c['a'] = about(kind, out)
            calls[aid] = c
        return dict(texts=texts, calls=calls)
