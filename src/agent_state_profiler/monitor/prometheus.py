"""Read a Prometheus text endpoint (vLLM's /metrics) into {series name: value}.

Used by three readers of the run's vLLM servers:
  - tracing/llm_metrics.py   before and after each traced LLM call (traced processes)
  - monitor/ticks.py         the `llm` line of each progress.log tick (`progress sample`)
  - monitor/resources.py     the `vllm` field of each resources.jsonl sample

Labels are dropped and series with the same name are summed (one value per name):

    scrape('http://127.0.0.1:18080/metrics', timeout=2)
    -> {'vllm:num_requests_running': 1.0, 'vllm:prompt_tokens_total': 52311.0, ...}
"""
import urllib.request


def scrape(url, timeout, only_prefix=None):
    """Every series of the endpoint, summed over its labels.

    only_prefix: keep only lines that start with it (e.g. 'vllm:'). Without it, comment
    lines and lines without a value are skipped.
    """
    values = {}
    with urllib.request.urlopen(url, timeout=timeout) as response:
        for line in response.read().decode().splitlines():
            if only_prefix is not None:
                if not line.startswith(only_prefix):
                    continue
            elif line.startswith('#') or ' ' not in line:
                continue
            name_with_labels, value = line.rsplit(' ', 1)
            name = name_with_labels.split('{', 1)[0]
            try:
                values[name] = values.get(name, 0.0) + float(value)
            except ValueError:
                pass
    return values
