"""Per-request LLM options for the agent's calls, independent of the model family.

The LLM server's defaults apply to every caller (memory backends included); these
options are added only to the requests this process marks as the agent's:

  THINKING=agent               chat_template_kwargs.enable_thinking=true (Qwen3 family;
                               the server default is off, see start_models in lib.sh)
  ASP_AGENT_REASONING_EFFORT   reasoning_effort=low|medium|high (gpt-oss)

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


def install_agent_options(is_agent=None) -> dict:
    opts = agent_options()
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
        return original(self, *args, **kwargs)

    create._asp_agent_options = True
    Completions.create = create
    return opts


def install_memory_options() -> dict:
    """For the memory server: floor max_tokens and set reasoning_effort on every call."""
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
        if effort:
            kwargs.setdefault('reasoning_effort', effort)
        return original(self, *args, **kwargs)

    create._asp_memory_options = True
    Completions.create = create
    return {'max_tokens_floor': floor, 'reasoning_effort': effort}
