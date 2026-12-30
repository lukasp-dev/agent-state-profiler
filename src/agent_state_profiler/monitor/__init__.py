"""Live monitoring outside the agent while a run goes: progress.log for people, resources.jsonl
(processes, GPU, node, hardware counters) for analysis.

  progress.py            progress.log event lines (from every traced process) and the CLI
  ticks.py               progress.log tick blocks (`progress sample`); tick_hardware.py: its hw line
  resources.py           resources.jsonl sampler; readers in system_readers.py,
                         background_readers.py and machine.py (GPUs, capacity)
  processes.py           the job's process tree and process groups
  prometheus.py          vLLM /metrics scrape
  hwcounters.py          per-thread hardware counters (perf_event_open)
  gpu_check.py           GPU health check before a run
"""
