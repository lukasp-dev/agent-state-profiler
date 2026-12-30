"""Server-side breakdown of one LLM call, from vLLM's Prometheus counters around it.

Runs in every traced process that makes OpenAI-SDK chat calls (trace.install_llm_observer
attaches vllm_delta_around to Completions.create). Before the call it scrapes the server's
/metrics, after the call again; the difference of the series below is that call's queue /
prefill / decode time, token counts and prefix-cache hits. That is exact when the call was
the only request in flight, which action_end.vllm.in_flight_at_start tells:

    action_end.vllm = {'request_prefill_time_seconds_sum': 0.41, 'prompt_tokens_total': 9120,
                       ..., 'in_flight_at_start': 0, 'kv_cache_usage_perc': 0.12}

Only servers on this host are scraped (base URL on 127.0.0.1 / localhost);
ASP_LLM_METRICS=0 turns it off.
"""
import os

from agent_state_profiler.monitor.prometheus import scrape

SCRAPE_TIMEOUT_S = 2
LOCAL_URL_PREFIXES = ('http://127.0.0.1', 'http://localhost')

# Series whose change over one call is that call's server-side breakdown.
DELTA_SERIES = [
    'vllm:request_queue_time_seconds_sum', 'vllm:request_prefill_time_seconds_sum',
    'vllm:request_decode_time_seconds_sum', 'vllm:request_inference_time_seconds_sum',
    'vllm:time_to_first_token_seconds_sum', 'vllm:e2e_request_latency_seconds_sum',
    'vllm:request_success_total', 'vllm:prompt_tokens_total', 'vllm:generation_tokens_total',
    'vllm:prefix_cache_hits_total', 'vllm:prefix_cache_queries_total', 'vllm:num_preemptions_total',
    'vllm:prompt_tokens_cached_total', 'vllm:prompt_tokens_recomputed_total',
]


def _metrics_url(completions):
    """The /metrics URL of the server this Completions resource talks to, or None."""
    base_url = str(getattr(getattr(completions, '_client', None), 'base_url', '') or '')
    if os.environ.get('ASP_LLM_METRICS', '1') == '0' or not base_url.startswith(LOCAL_URL_PREFIXES):
        return None
    return base_url.rstrip('/').removesuffix('/v1') + '/metrics'


def vllm_delta_around(completions, args, kwargs):
    """trace.observe `around` hook: {'vllm': {...}} for action_end, or None if unavailable."""
    url = _metrics_url(completions)
    if url is None:
        return None
    try:
        before = scrape(url, SCRAPE_TIMEOUT_S)
    except Exception:
        return None

    def finish(result):
        after = scrape(url, SCRAPE_TIMEOUT_S)
        deltas = {name.removeprefix('vllm:'): round(after.get(name, 0) - before.get(name, 0), 6)
                  for name in DELTA_SERIES if name in after}
        in_flight = before.get('vllm:num_requests_running', 0) + before.get('vllm:num_requests_waiting', 0)
        return {'vllm': {**deltas, 'in_flight_at_start': in_flight,
                         'kv_cache_usage_perc': after.get('vllm:kv_cache_usage_perc')}}
    return finish
