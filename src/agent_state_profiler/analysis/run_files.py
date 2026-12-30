"""Readers for the files of a run directory, shared by the analysis modules.

    read_json_lines(path)        records of a JSON-lines file (lines that do not parse are skipped:
                                 a process killed mid-write leaves a cut last line)
    load_trace_events(run)       every event of trace-*.jsonl (one file per traced process)
    load_resource_samples(run)   the res_sample records of resources.jsonl ([] without one)
"""
import json
from pathlib import Path


def read_json_lines(path, errors=None):
    """Yield the parsed records of a JSON-lines file, skipping lines that are not valid JSON.
    `errors` is passed to open() (e.g. 'replace' to read files with broken UTF-8)."""
    with open(path, errors=errors) as f:
        for line in f:
            try:
                yield json.loads(line)
            except ValueError:
                continue


def load_trace_events(run):
    """All events of the run's per-process trace files, file by file in name order."""
    events = []
    for path in sorted(Path(run).glob('trace-*.jsonl')):
        events.extend(read_json_lines(path))
    return events


def load_resource_samples(run):
    """The resource sampler's res_sample records (monitor/resources.py), in file order."""
    path = Path(run) / 'resources.jsonl'
    if not path.exists():
        return []
    return [r for r in read_json_lines(path) if r.get('kind') == 'res_sample']
