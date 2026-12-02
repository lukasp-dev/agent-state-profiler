"""Split a state's text into labeling units (segments), each with a logical id by content.

One chunk mixes taxonomy states (task rules, this step's goal, the agent's action, a result page),
so chunks are labeled per segment; memory records (one Mem0 fact, one HippoRAG fact) are
one segment each.

    split(obj, text) -> [Segment(seg_id, field, block, text)]

seg_id = "seg:" + md5 of the whitespace-normalized text, with wrapper tokens removed
("Instruction: [SEP]"). The same rule repeated in the instruction and the observation of
every step is therefore one logical segment with many physical copies (state_graph counts
both).

Shopping (MemoryArena WebShop) step records are recognized by their field markers:
  Step N: / User Instruction: / Agent Action: / Env Observation:
and split further:
  preamble          "You are an intelligent Shopping Agent ..."
  rule              each numbered item under *** GLOBAL RULES ***
  step_intro        the sentence under *** What You Need to Buy at Current Step ***
  product_header    "Product k:" + "### Select ..."
  goal, preference  the **Goal:** / **Preference:** lines
  options           the **Available Options:** list (one unit)
  note              any other line of the step block (compatibility notes, ...)
  (page navigation buttons - Back to Search, Page n, Next >, Buy Now - are dropped: they are
   UI chrome, not state content, and fit no taxonomy state; decided 2026-11-30)
  result            one search result: ASIN [SEP] title [SEP] price
  page_item         any other [SEP]-separated item of a page (product details, options)
  status            Done: True/False
  action            the agent's action
Prompts (runner.llm_prompt) are split per message by split_messages. Other text with step
markers (an env.observation: the WebShop page with the task instruction) is split like a step.
Anything else is split by blank lines, and long parts by sentences (MAX_UNIT characters).
"""
import hashlib
import re
from typing import List, NamedTuple

MAX_UNIT = 1500
FIELDS = re.compile(r'^(Step \d+:|User Instruction:|Agent Action:|Env Observation:)', re.M)
ASIN = re.compile(r'^B0[0-9A-Z]{8}$')
PRICE = re.compile(r'^\$\s?\d')
NAV = re.compile(r'^(Back to Search|Next >|< Prev|Search|Page \d+.*|Buy Now|Description|Features|Reviews|Attributes)$')
WRAP = re.compile(r'^(WebShop\s*\[SEP\]\s*)?(Instruction:\s*\[SEP\]\s*)?')


class Segment(NamedTuple):
    seg_id: str
    field: str
    block: str
    text: str


def norm(text):
    return re.sub(r'\s+', ' ', WRAP.sub('', text.strip())).strip()


def _seg(field, block, text):
    t = norm(text)
    return Segment('seg:' + hashlib.md5(t.encode()).hexdigest(), field, block, t) if t else None


SHORT_ITEM = 20   # chars: page items shorter than this are merged with their neighbours


def _by_sentences(field, block, text):
    if len(text) <= MAX_UNIT:
        return [_seg(field, block, text)]
    out, cur = [], ''
    for sent in re.split(r'(?<=[.!?])\s+', text):
        if cur and len(cur) + len(sent) > MAX_UNIT:
            out.append(_seg(field, block, cur))
            cur = ''
        cur += (' ' if cur else '') + sent
    if cur:
        out.append(_seg(field, block, cur))
    return out


def _page(field, text):
    """[SEP]-separated page content: navigation, search results, other items."""
    # the status line can follow the last item without a [SEP] ("... $1096.99\nDone: False")
    text = re.sub(r'\s*(Done:\s*(?:True|False))', r' [SEP] \1', text)
    items = [x.strip() for x in text.split('[SEP]')]
    items = [x for x in items if x]
    out, nav, i = [], [], 0
    short = []          # consecutive tiny items ("size", "55 inch", ...) become one segment

    def flush():
        if short:
            out.append(_seg(field, 'page_item', ' | '.join(short)))
            short.clear()
    while i < len(items):
        x = items[i]
        if len(x) < SHORT_ITEM and not ASIN.match(x) and not NAV.match(x) and not x.startswith('Done:'):
            short.append(x)
            i += 1
            continue
        flush()
        if ASIN.match(x):
            j = i + 1           # ASIN [SEP] title ... [SEP] price
            while j < len(items) and not ASIN.match(items[j]):
                j += 1
                if PRICE.match(items[j - 1]):
                    break
            out.append(_seg(field, 'result', ' [SEP] '.join(items[i:j])))
            i = j
            continue
        if NAV.match(x):
            nav.append(x)
        elif x.startswith('Done:'):
            out.append(_seg(field, 'status', x))
        else:
            out += [s for s in _by_sentences(field, 'page_item', x)]
        i += 1
    flush()
    return out          # nav items are dropped (see module docstring)


def _step_block(field, text):
    """Task text: preamble, GLOBAL RULES (one unit per rule), current-step block, page."""
    out = []
    # the page (results etc.) follows the last ---- separator and starts with [SEP]
    parts = re.split(r'\n-{8,}\s*\n?', text)
    for part in parts:
        p = part.strip()
        if not p:
            continue
        if '*** GLOBAL RULES ***' in p:
            pre, rules = p.split('*** GLOBAL RULES ***', 1)
            if pre.strip():
                out += _by_sentences(field, 'preamble', pre)
            for r in re.split(r'\n\s*(?=\d+\.\s)', rules.strip()):
                if r.strip():
                    out.append(_seg(field, 'rule', r))
        elif '*** What You Need to Buy' in p:
            body = p.split('***', 2)[-1]
            lines = [l for l in body.split('\n') if l.strip()]
            i = 0
            intro = []
            while i < len(lines) and not re.match(r'\s*Product \d+:', lines[i]):
                intro.append(lines[i])
                i += 1
            if intro:
                out.append(_seg(field, 'step_intro', '\n'.join(intro)))
            while i < len(lines):
                l = lines[i].strip()
                if '[SEP]' in l:
                    # the page observation can follow the step block without a ---- separator
                    out += _page(field, '\n'.join(lines[i:]))
                    break
                if re.match(r'Product \d+:', l):
                    hdr = [l]
                    if i + 1 < len(lines) and lines[i + 1].strip().startswith('###'):
                        hdr.append(lines[i + 1])
                        i += 1
                    out.append(_seg(field, 'product_header', '\n'.join(hdr)))
                elif l.startswith('**Goal:**'):
                    out.append(_seg(field, 'goal', l))
                elif l.startswith('**Preference:**'):
                    out.append(_seg(field, 'preference', l))
                elif l.startswith('**Available Options:**'):
                    opts = [l]
                    while i + 1 < len(lines) and lines[i + 1].strip().startswith('- '):
                        opts.append(lines[i + 1])
                        i += 1
                    out.append(_seg(field, 'options', '\n'.join(opts)))
                else:
                    out.append(_seg(field, 'note', l))
                i += 1
        elif '[SEP]' in p:
            out += _page(field, p)
        else:
            out += _by_sentences(field, 'text', p)
    return out


MEMCTX = re.compile(r'<memory_context>(.*?)</memory_context>', re.S)
MEMORY = re.compile(r'<memory>(.*?)</memory>', re.S)
STEP_MARKERS = ('[SEP]', '*** GLOBAL RULES ***', '*** What You Need')


def _paragraphs(field, text):
    out = []
    for para in re.split(r'\n\s*\n', text):
        if para.strip():
            out += _by_sentences(field, 'paragraph', para)
    return out


def split_messages(parts) -> List[Segment]:
    """A prompt as [(role, text)]: assistant replies are earlier actions (block 'action'); a
    <memory_context> is split into its <memory> records, which get the same seg_id as the
    memory records themselves; task text is split like a step record; the rest by paragraphs."""
    out = []
    for role, text in parts:
        if not text or not text.strip():
            continue
        field = role or 'message'
        if role == 'assistant':
            t = text.strip()
            out += [_seg(field, 'action', t)] if len(t) <= MAX_UNIT else _paragraphs(field, t)
            continue
        m = MEMCTX.search(text)
        if m:
            out += [_seg('memory_context', 'record', x) for x in MEMORY.findall(m.group(1))]
            text = text[:m.start()] + text[m.end():]
        text = re.sub(r'^\s*User:\s*', '', text)
        if FIELDS.search(text) and ('Agent Action:' in text or 'User Instruction:' in text):
            out += split('runner.memory_chunk', text)
        elif any(k in text for k in STEP_MARKERS):
            out += _step_block(field, text)
        else:
            out += _paragraphs(field, text)
    return [s for s in out if s]


def split(obj, text) -> List[Segment]:
    if not text or not text.strip():
        return []
    if FIELDS.search(text) and ('Agent Action:' in text or 'User Instruction:' in text):
        out = []
        marks = list(FIELDS.finditer(text))
        for k, m in enumerate(marks):
            body = text[m.end(): marks[k + 1].start() if k + 1 < len(marks) else len(text)]
            name = m.group(1).rstrip(':').lower().replace(' ', '_')
            if name.startswith('step'):
                continue        # "Step N:" header only orders the record
            if name == 'agent_action':
                out.append(_seg('action', 'action', body))
            else:
                out += _step_block(name, body)
        return [s for s in out if s]
    if any(k in text for k in STEP_MARKERS):
        # task text or a WebShop page outside a step record (env.observation, a prompt
        # message): split like a step record, so each GLOBAL RULE, the budget, the step's goal
        # and options and each result are their own units
        return [s for s in _step_block(obj.split('.')[-1], text) if s]
    if len(text) <= MAX_UNIT:
        return [s for s in [_seg('record', 'record', text)] if s]
    out = []
    for para in re.split(r'\n\s*\n', text):
        out += _by_sentences('record', 'paragraph', para)
    return [s for s in out if s]
