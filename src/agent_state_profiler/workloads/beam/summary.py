"""Merge the per-agent score files of a concurrent BEAM run (scripts/run/beam.sh CONCURRENT=1)
into one beam_summary.json, averaged as run.py averages chats: per question type over the chats,
overall over the types. Imports nothing from the tracing code, so the merge leaves no trace.
    python -m agent_state_profiler.workloads.beam.summary OUT_DIR beam_summary-chat11.json ...
"""
import json
import sys
from pathlib import Path


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def merge_summaries(out, parts):
    out = Path(out)
    loaded = [json.loads((out / p).read_text()) for p in parts]
    summary = {cid: scores for part in loaded for cid, scores in part['chats'].items()}
    question_types = sorted({qtype for scores in summary.values() for qtype in scores})
    per_type = {qtype: _mean([scores[qtype] for scores in summary.values() if scores.get(qtype) is not None])
                for qtype in question_types}
    result = dict(size=loaded[0]['size'], method=loaded[0]['method'], chats=summary, per_type=per_type,
                  overall=_mean([v for v in per_type.values() if v is not None]),
                  judge=loaded[0].get('judge'), concurrent_agents=len(loaded), parts=list(parts))
    (out / 'beam_summary.json').write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    print(json.dumps(merge_summaries(sys.argv[1], sys.argv[2:]), indent=2))
