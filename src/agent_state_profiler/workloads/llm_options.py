"""Per-request LLM options for the agent's calls, independent of the model family.

The LLM server's defaults apply to every caller (memory backends included); these
options are added only to the requests this process marks as the agent's:

  THINKING=agent               chat_template_kwargs.enable_thinking=true (Qwen3 family;
                               the server default is off, see start_models in lib.sh)
  ASP_AGENT_REASONING_EFFORT   reasoning_effort=low|medium|high (gpt-oss)
  ASP_AGENT_THINK_BUDGET=N     thinking budget for the agent's Qwen3 thinking calls (budget
                               forcing, see ThinkBudget below); 0 / unset = off

    install_agent_options()                         # every OpenAI-SDK call is the agent's
    install_agent_options(is_agent=lambda kw: ...)  # pick the agent's calls by their kwargs

Call it after trace.install_llm_observer, so the recorded kwargs include the options.

Memory backends' own calls (memory server process, install_memory_options):
  ASP_MEMORY_MAX_TOKENS        raise their output cap to at least N. Mem0's default is 2000
                               (mem0 BaseLlmConfig), sized for non-reasoning API models: a
                               reasoning model spends it on thinking and the JSON answer is cut
                               off, and Mem0 then drops the whole update (memory/main.py).
  ASP_MEMORY_REASONING_EFFORT  reasoning_effort for their calls (gpt-oss)
"""
import functools
import os


def agent_options() -> dict:
    opts = {}
    if os.environ.get('THINKING') == 'agent' or os.environ.get('ASP_AGENT_THINKING') == '1':
        opts['extra_body'] = {'chat_template_kwargs': {'enable_thinking': True}}
    if os.environ.get('ASP_AGENT_REASONING_EFFORT'):
        opts['reasoning_effort'] = os.environ['ASP_AGENT_REASONING_EFFORT']
    return opts


def install_agent_options(is_agent=None, max_tokens_floor=0) -> dict:
    """max_tokens_floor: the agent's output cap is raised to at least this (the physics
    runner's ASP_LLM_MAX_TOKENS); applied here, before the think budget splits the call."""
    opts = agent_options()
    budget = think_budget()
    if not opts:
        return opts
    from openai.resources.chat.completions import Completions
    original = Completions.create
    if getattr(original, '_asp_agent_options', False):
        return opts

    @functools.wraps(original)
    def create(self, *args, **kwargs):
        if is_agent is None or is_agent(kwargs):
            if 'extra_body' in opts:
                extra = dict(kwargs.get('extra_body') or {})
                ctk = dict(extra.get('chat_template_kwargs') or {})
                for k, v in opts['extra_body']['chat_template_kwargs'].items():
                    ctk.setdefault(k, v)
                extra['chat_template_kwargs'] = ctk
                kwargs['extra_body'] = extra
            if 'reasoning_effort' in opts:
                kwargs.setdefault('reasoning_effort', opts['reasoning_effort'])
            if max_tokens_floor:
                for key in ('max_tokens', 'max_completion_tokens'):
                    if kwargs.get(key) is not None and kwargs[key] < max_tokens_floor:
                        kwargs[key] = max_tokens_floor
            if budget and _thinking_on(kwargs):
                return ThinkBudget(lambda **kw: original(self, *args, **kw), budget).create(kwargs)
        return original(self, *args, **kwargs)

    create._asp_agent_options = True
    Completions.create = create
    return opts


# ---- thinking budget (budget forcing) ------------------------------------------------------
FORCE_TEXT = ('Considering the limited time by the user, I have to give the solution based on '
              'the thinking directly now.')


MIN_ANSWER = 4      # tokens; the shortest agent action, click[x], is longer


def think_budget() -> int:
    return int(os.environ.get('ASP_AGENT_THINK_BUDGET') or 0)


def _thinking_on(kwargs) -> bool:
    ctk = (kwargs.get('extra_body') or {}).get('chat_template_kwargs') or {}
    return ctk.get('enable_thinking') is True and (kwargs.get('n') or 1) == 1


def _reasoning_of(obj):
    """vLLM >= 0.13 sends `reasoning`; older servers / other code use `reasoning_content`."""
    return getattr(obj, 'reasoning', None) or getattr(obj, 'reasoning_content', None)


def _set(obj, **kw):
    for k, v in kw.items():
        try:
            setattr(obj, k, v)
        except Exception:
            pass


def _add_usage(a, b):
    """Sum two usage objects into b (both sub-calls' real work), b returned."""
    if a is None or b is None:
        return b or a
    for k in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
        _set(b, **{k: (getattr(a, k, 0) or 0) + (getattr(b, k, 0) or 0)})
    return b


def _event(kind, **data):
    try:
        from agent_state_profiler.tracing.trace import event
        event(kind, **data)
    except Exception:
        pass


def _needs_second(finish, content, reasoning, tool_calls) -> bool:
    """Cut off by the budget, or ended with thinking but neither an answer nor a tool call."""
    if finish == 'length':
        return True
    ended_in_thinking = bool(reasoning) and not (content or '').strip() and not tool_calls
    return finish == 'stop' and ended_in_thinking


class ThinkBudget:
    """One agent call with thinking capped at `budget` tokens, returned as if it were one call.

    Call 1 runs with max_tokens = budget. If it stops on length:
      - still thinking (no answer text): call 2 continues the same assistant turn with the
        thinking so far plus FORCE_TEXT as its reasoning and an empty answer
        (continue_final_message, so the template closes </think> and the model writes the
        answer after it). FORCE_TEXT is not returned to the caller.
      - answer already started: call 2 continues the answer (same mechanism, the partial
        answer as content), so the budget never cuts an answer the original cap allowed.
    A call that stops by itself with thinking but no answer (the model ended its turn inside
    the thinking) gets the same call 2, without FORCE_TEXT.
    The thinking is sent under both names: vLLM 0.18 reads only `reasoning` from a request
    message and silently drops `reasoning_content` (until 2026-12-23 call 2 therefore saw no
    thinking and ended at once: empty answers). MIN_ANSWER keeps call 2 from ending at once.
    Call 2's max_tokens = original cap - call 1's completion tokens (no cap if none was set).
    Both calls go through the LLM observer (each its own LLM span); a 'think_budget_forced'
    event between them records why. The Qwen3.x chat template renders an assistant message
    as '<think>\n' + reasoning_content + '\n</think>\n\n' + content, and enable_thinking
    also changes the system prompt, so call 2 keeps enable_thinking=true (same prefix).
    vLLM routes call 2's tokens: streamed -> content (the prompt's last think tag is
    </think>); non-streamed -> reasoning (its parser sees no </think> in the output), so the
    answer is taken from content or else reasoning.
    """

    _n = 0

    def __init__(self, call, budget):
        self.raw_call, self.budget = call, budget
        ThinkBudget._n += 1
        self.logical = {'id': f'L{os.getpid()}_{ThinkBudget._n}', 'part': 0}

    def call(self, **kw):
        """One request of this logical call, marked (trace.LOGICAL_CALL) so the observer and
        state_access treat the parts as one agent call."""
        try:
            from agent_state_profiler.tracing.trace import LOGICAL_CALL
        except Exception:
            return self.raw_call(**kw)
        self.logical['part'] += 1
        tok = LOGICAL_CALL.set(self.logical)
        try:
            return self.raw_call(**kw)
        finally:
            LOGICAL_CALL.reset(tok)

    def create(self, kwargs):
        key = 'max_completion_tokens' if kwargs.get('max_completion_tokens') is not None else 'max_tokens'
        cap = kwargs.get(key)
        if cap is not None and cap <= self.budget:
            return self.raw_call(**kwargs)
        self.kwargs, self.key, self.cap = kwargs, key, cap
        first = dict(kwargs, **{key: self.budget})
        if kwargs.get('stream'):
            return _BudgetStream(self, self.call(**first))
        r = self.call(**first)
        ch = r.choices[0]
        msg = ch.message
        if not _needs_second(ch.finish_reason, msg.content, _reasoning_of(msg), getattr(msg, 'tool_calls', None)):
            return r
        used = getattr(r.usage, 'completion_tokens', None) or self.budget
        r2 = self.call(**self.second(_reasoning_of(msg) or '', msg.content or '', used, ch.finish_reason))
        m2 = r2.choices[0].message
        tail = m2.content or _reasoning_of(m2) or ''
        answer = (msg.content or '') + tail
        _set(m2, content=answer, reasoning=_reasoning_of(msg), reasoning_content=_reasoning_of(msg))
        r2.usage = _add_usage(r.usage, r2.usage)
        return r2

    def second(self, reasoning, partial, used, finish='length'):
        """kwargs of call 2: same request, the assistant turn so far appended and continued."""
        forced = not partial.strip()
        content = '' if forced else partial
        if forced and finish == 'length':
            reasoning = reasoning.rstrip() + '\n\n' + FORCE_TEXT
        kw = dict(self.kwargs)
        kw['messages'] = list(self.kwargs.get('messages') or []) + [
            {'role': 'assistant', 'reasoning': reasoning, 'reasoning_content': reasoning, 'content': content}]
        extra = dict(kw.get('extra_body') or {})
        extra.update(continue_final_message=True, add_generation_prompt=False)
        if forced:
            extra['min_tokens'] = MIN_ANSWER
        kw['extra_body'] = extra
        if self.cap is not None:
            kw[self.key] = max(MIN_ANSWER, self.cap - used)
        _event('think_budget_forced', budget=self.budget, used_tokens=used, cap=self.cap,
               mode='continue_answer' if not forced else 'close_thinking' if finish == 'length' else 'missing_answer',
               reasoning_chars=len(reasoning), partial_answer_chars=len(partial))
        return kw


class _BudgetStream:
    """Streams call 1's chunks, then (if it stopped on length) call 2's. Call 1's finish
    chunk and usage chunk are held back until it is known whether call 2 follows; the
    final usage chunk carries both calls' usage summed."""

    def __init__(self, tb, stream):
        self.tb, self.s1 = tb, stream
        self._gen = self._run()

    def _run(self):
        reasoning, content, tools, finish_chunk, usage_chunk, finish = [], [], False, None, None, None
        for c in self.s1:
            if getattr(c, 'usage', None) is not None and not c.choices:
                usage_chunk = c
                continue
            if c.choices:
                ch = c.choices[0]
                d = ch.delta
                if d is not None:
                    r = _reasoning_of(d)
                    if r:
                        reasoning.append(r)
                    if getattr(d, 'content', None):
                        content.append(d.content)
                    tools = tools or bool(getattr(d, 'tool_calls', None))
                if ch.finish_reason:
                    finish, finish_chunk = ch.finish_reason, c
                    continue
            yield c
        if not _needs_second(finish, ''.join(content), ''.join(reasoning), tools):
            if finish_chunk is not None:
                yield finish_chunk
            if usage_chunk is not None:
                yield usage_chunk
            return
        if finish_chunk is not None:          # its text (if any) still goes out, without the stop
            _set(finish_chunk.choices[0], finish_reason=None)
            yield finish_chunk
        u1 = getattr(usage_chunk, 'usage', None)
        used = getattr(u1, 'completion_tokens', None) or self.tb.budget
        kw = self.tb.second(''.join(reasoning), ''.join(content), used, finish)
        self.s2 = self.tb.call(**kw)
        for c in self.s2:
            if getattr(c, 'usage', None) is not None and not c.choices:
                c.usage = _add_usage(u1, c.usage)
                u1 = None
                yield c
                continue
            if c.choices and c.choices[0].delta is not None:
                d = c.choices[0].delta
                r = _reasoning_of(d)
                if r and not getattr(d, 'content', None):   # an answer routed as reasoning
                    _set(d, content=r, reasoning=None, reasoning_content=None)
            yield c
        if u1 is not None and usage_chunk is not None:   # call 2 sent no usage chunk
            yield usage_chunk

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._gen)

    def close(self):
        for s in (self.s1, getattr(self, 's2', None)):
            try:
                s and s.close()
            except Exception:
                pass
        self._gen.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def install_memory_options() -> dict:
    """For the memory server: floor max_tokens (and set it where a call leaves it out) and set
    reasoning_effort on every call."""
    floor = int(os.environ.get('ASP_MEMORY_MAX_TOKENS') or 0)
    effort = os.environ.get('ASP_MEMORY_REASONING_EFFORT')
    if not floor and not effort:
        return {}
    from openai.resources.chat.completions import Completions
    original = Completions.create
    if getattr(original, '_asp_memory_options', False):
        return {}

    @functools.wraps(original)
    def create(self, *args, **kwargs):
        if floor:
            for key in ('max_tokens', 'max_completion_tokens'):
                if kwargs.get(key) is not None and kwargs[key] < floor:
                    kwargs[key] = floor
            # A call with no limit (Letta sends none) also gets the floor: unlimited, Qwen's
            # thinking ran to 33785 tokens in one Letta step (575 s) and the runner's 300 s
            # memory request timed out (job 17855972).
            if kwargs.get('max_tokens') is None and kwargs.get('max_completion_tokens') is None:
                kwargs['max_tokens'] = floor
        if effort:
            kwargs.setdefault('reasoning_effort', effort)
        return original(self, *args, **kwargs)

    create._asp_memory_options = True
    Completions.create = create
    return {'max_tokens_floor': floor, 'max_tokens_when_unset': floor or None, 'reasoning_effort': effort}
