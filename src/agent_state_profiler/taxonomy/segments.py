"""Split a state's text into labeling units (segments), each with a logical id by content.

A segment is the unit the taxonomy labelers label (offline_labeler.py after the run,
runtime_labeler.py during it). One chunk mixes taxonomy states (task rules, this step's goal,
the agent's action, a result page), so chunks are labeled per segment; memory records (one
Mem0 fact, one HippoRAG fact) are one segment each.

    split(obj, text) -> [Segment(seg_id, field, block, text)]
    split_messages([(role, text), ...]) -> [Segment, ...]       # a prompt, per message

    split('runner.memory_chunk', 'Step 1:\\nUser Instruction: buy a shirt\\nAgent Action: search[shirt]')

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

MAX_UNIT = 1500   # chars: longer text is split by sentences
SHORT_ITEM = 20   # chars: page items shorter than this are merged with their neighbours

FIELDS = re.compile(r'^(Step \d+:|User Instruction:|Agent Action:|Env Observation:)', re.M)
ASIN = re.compile(r'^B0[0-9A-Z]{8}$')
PRICE = re.compile(r'^\$\s?\d')
NAV = re.compile(r'^(Back to Search|Next >|< Prev|Search|Page \d+.*|Buy Now|Description|Features|Reviews|Attributes)$')
WRAP = re.compile(r'^(WebShop\s*\[SEP\]\s*)?(Instruction:\s*\[SEP\]\s*)?')
SENTENCE_END = re.compile(r'(?<=[.!?])\s+')
BLANK_LINE = re.compile(r'\n\s*\n')
STATUS_LINE = re.compile(r'\s*(Done:\s*(?:True|False))')
DASH_SEPARATOR = re.compile(r'\n-{8,}\s*\n?')
NUMBERED_ITEM_START = re.compile(r'\n\s*(?=\d+\.\s)')
PRODUCT_LINE = re.compile(r'\s*Product \d+:')
MEMCTX = re.compile(r'<memory_context>(.*?)</memory_context>', re.S)
MEMORY = re.compile(r'<memory>(.*?)</memory>', re.S)
USER_PREFIX = re.compile(r'^\s*User:\s*')

GLOBAL_RULES = '*** GLOBAL RULES ***'
STEP_HEADER = '*** What You Need to Buy'
STEP_MARKERS = ('[SEP]', GLOBAL_RULES, '*** What You Need')


class Segment(NamedTuple):
    seg_id: str
    field: str
    block: str
    text: str


def norm(text):
    """Whitespace-normalized text without the WebShop wrapper tokens."""
    return re.sub(r'\s+', ' ', WRAP.sub('', text.strip())).strip()


def _seg(field, block, text):
    """A Segment, or None for text that is empty after normalization."""
    t = norm(text)
    if not t:
        return None
    return Segment('seg:' + hashlib.md5(t.encode()).hexdigest(), field, block, t)


def _non_empty(segments):
    return [s for s in segments if s]


def _is_step_record(text):
    return bool(FIELDS.search(text)) and ('Agent Action:' in text or 'User Instruction:' in text)


def _has_step_markers(text):
    return any(marker in text for marker in STEP_MARKERS)


def _by_sentences(field, block, text):
    """One segment, or several of at most about MAX_UNIT characters cut at sentence ends."""
    if len(text) <= MAX_UNIT:
        return [_seg(field, block, text)]
    out, current = [], ''
    for sentence in SENTENCE_END.split(text):
        if current and len(current) + len(sentence) > MAX_UNIT:
            out.append(_seg(field, block, current))
            current = ''
        current += (' ' if current else '') + sentence
    if current:
        out.append(_seg(field, block, current))
    return out


def _paragraphs(field, text):
    out = []
    for paragraph in BLANK_LINE.split(text):
        if paragraph.strip():
            out += _by_sentences(field, 'paragraph', paragraph)
    return out


# ---- a WebShop page ------------------------------------------------------------------------
def _is_short_item(item):
    return (len(item) < SHORT_ITEM and not ASIN.match(item) and not NAV.match(item)
            and not item.startswith('Done:'))


def _end_of_result(items, start):
    """Index after the search result that starts with the ASIN at items[start]:
    ASIN [SEP] title ... [SEP] price, ending at the price or before the next ASIN."""
    end = start + 1
    while end < len(items) and not ASIN.match(items[end]):
        end += 1
        if PRICE.match(items[end - 1]):
            break
    return end


def _page(field, text):
    """[SEP]-separated page content: navigation (dropped, see module docstring), search
    results, the status line, other items."""
    # the status line can follow the last item without a [SEP] ("... $1096.99\nDone: False")
    text = STATUS_LINE.sub(r' [SEP] \1', text)
    items = [x.strip() for x in text.split('[SEP]')]
    items = [x for x in items if x]
    out = []
    short = []          # consecutive tiny items ("size", "55 inch", ...) become one segment

    def flush_short():
        if short:
            out.append(_seg(field, 'page_item', ' | '.join(short)))
            short.clear()

    i = 0
    while i < len(items):
        item = items[i]
        if _is_short_item(item):
            short.append(item)
            i += 1
            continue
        flush_short()
        if ASIN.match(item):
            end = _end_of_result(items, i)
            out.append(_seg(field, 'result', ' [SEP] '.join(items[i:end])))
            i = end
            continue
        if NAV.match(item):
            pass                                      # navigation: dropped
        elif item.startswith('Done:'):
            out.append(_seg(field, 'status', item))
        else:
            out += _by_sentences(field, 'page_item', item)
        i += 1
    flush_short()
    return out


# ---- task text -----------------------------------------------------------------------------
def _global_rules(field, part):
    """Preamble before *** GLOBAL RULES ***, then one segment per numbered rule."""
    out = []
    preamble, rules = part.split(GLOBAL_RULES, 1)
    if preamble.strip():
        out += _by_sentences(field, 'preamble', preamble)
    for rule in NUMBERED_ITEM_START.split(rules.strip()):
        if rule.strip():
            out.append(_seg(field, 'rule', rule))
    return out


def _current_step(field, part):
    """The *** What You Need to Buy at Current Step *** block: intro, then per product its
    header, goal, preference, options and notes; a page that follows without a ---- separator."""
    out = []
    body = part.split('***', 2)[-1]
    lines = [line for line in body.split('\n') if line.strip()]
    i = 0
    intro = []
    while i < len(lines) and not PRODUCT_LINE.match(lines[i]):
        intro.append(lines[i])
        i += 1
    if intro:
        out.append(_seg(field, 'step_intro', '\n'.join(intro)))
    while i < len(lines):
        line = lines[i].strip()
        if '[SEP]' in line:
            # the page observation can follow the step block without a ---- separator
            out += _page(field, '\n'.join(lines[i:]))
            break
        if re.match(r'Product \d+:', line):
            header = [line]
            if i + 1 < len(lines) and lines[i + 1].strip().startswith('###'):
                header.append(lines[i + 1])
                i += 1
            out.append(_seg(field, 'product_header', '\n'.join(header)))
        elif line.startswith('**Goal:**'):
            out.append(_seg(field, 'goal', line))
        elif line.startswith('**Preference:**'):
            out.append(_seg(field, 'preference', line))
        elif line.startswith('**Available Options:**'):
            options = [line]
            while i + 1 < len(lines) and lines[i + 1].strip().startswith('- '):
                options.append(lines[i + 1])
                i += 1
            out.append(_seg(field, 'options', '\n'.join(options)))
        else:
            out.append(_seg(field, 'note', line))
        i += 1
    return out


def _step_block(field, text):
    """Task text: preamble, GLOBAL RULES (one unit per rule), current-step block, page."""
    out = []
    # the page (results etc.) follows the last ---- separator and starts with [SEP]
    for part in DASH_SEPARATOR.split(text):
        part = part.strip()
        if not part:
            continue
        if GLOBAL_RULES in part:
            out += _global_rules(field, part)
        elif STEP_HEADER in part:
            out += _current_step(field, part)
        elif '[SEP]' in part:
            out += _page(field, part)
        else:
            out += _by_sentences(field, 'text', part)
    return out


def _step_record(text):
    """A step record split at its field markers; "Step N:" only orders the record."""
    out = []
    marks = list(FIELDS.finditer(text))
    for k, mark in enumerate(marks):
        end = marks[k + 1].start() if k + 1 < len(marks) else len(text)
        body = text[mark.end():end]
        name = mark.group(1).rstrip(':').lower().replace(' ', '_')
        if name.startswith('step'):
            continue
        if name == 'agent_action':
            out.append(_seg('action', 'action', body))
        else:
            out += _step_block(name, body)
    return out


# ---- entry points --------------------------------------------------------------------------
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
            reply = text.strip()
            out += [_seg(field, 'action', reply)] if len(reply) <= MAX_UNIT else _paragraphs(field, reply)
            continue
        memory_context = MEMCTX.search(text)
        if memory_context:
            out += [_seg('memory_context', 'record', x) for x in MEMORY.findall(memory_context.group(1))]
            text = text[:memory_context.start()] + text[memory_context.end():]
        text = USER_PREFIX.sub('', text)
        if _is_step_record(text):
            out += split('runner.memory_chunk', text)
        elif _has_step_markers(text):
            out += _step_block(field, text)
        else:
            out += _paragraphs(field, text)
    return _non_empty(out)


def split(obj, text) -> List[Segment]:
    """The segments of one state's text; obj is the state's kind (e.g. 'env.observation')."""
    if not text or not text.strip():
        return []
    if _is_step_record(text):
        return _non_empty(_step_record(text))
    if _has_step_markers(text):
        # task text or a WebShop page outside a step record (env.observation, a prompt
        # message): split like a step record, so each GLOBAL RULE, the budget, the step's goal
        # and options and each result are their own units
        return _non_empty(_step_block(obj.split('.')[-1], text))
    if len(text) <= MAX_UNIT:
        return _non_empty([_seg('record', 'record', text)])
    out = []
    for paragraph in BLANK_LINE.split(text):
        out += _by_sentences('record', 'paragraph', paragraph)
    return _non_empty(out)
