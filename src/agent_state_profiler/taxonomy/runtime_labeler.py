"""Run-time state labeler: the taxonomy state of each state while the run is going, so the
adapter can put it into the hint word (an offline label is too late for the OS).

The taxonomy state is the label of a state: Semantic / Episodic / Procedural / Execution /
Persona. The adapter daemon (adapter/daemon.py) creates one RuntimeLabeler and drives it:

    labeler = RuntimeLabeler(base_url, model, out=run_dir)  # same prompt as offline_labeler.py
    labeler.submit(handle, kind, text, t)                  # daemon, on a state_text event
    for r in labeler.results():                            # polled by the daemon's loop
        adapter.set_taxonomy_state(r['handle'], r['taxonomy_state'], r['volatile'], r['mixed'], t=r['t_label'])

A state's text is split into segments (segments.split, as offline). Each segment is labeled once
per run: from the label snapshot if one is given, else by an LLM call
(configs/taxonomy/label_prompt.md) in ASP_LABELER_WORKERS (8) background threads, never on the
daemon's event path. A failed or unparseable call is retried up to ASP_LABELER_TRIES (3) times;
a segment that still has no label leaves its state Unknown (counted, with the reason).
When every segment of a state has a label, the state's taxonomy state is the byte-weighted
majority, mixed when segments disagree, volatile when any segment is.

Label snapshot (ASP_LABELER_CACHE): a state_labels.jsonl-format file read once at start,
never written. Default none: every run labels from scratch, so two runs with the same settings
put the same load on the labeler and see the same label delays, whatever earlier runs did.

The labeler talks to its own LLM server (lib.sh starts one on a separate GPU; see
start_labeler), so its calls do not share the GPU or the vLLM queue with the agent.

Writes, in the run directory:
  adapter_labels.jsonl           one record per labeled segment (seg_id, taxonomy state, ..., call_ms)
  adapter_taxonomy_states.jsonl  one record per state: handle, kind, t_submit, t_label
                                 (CLOCK_MONOTONIC ns), taxonomy_state, volatile, mixed - what
                                 replay.py --taxonomy live re-injects
"""
import hashlib
import importlib
import json
import os
import queue
import threading
import time
from collections import Counter
from pathlib import Path

from agent_state_profiler.taxonomy import offline_labeler as L
from agent_state_profiler.taxonomy.segments import split

DEFAULT_WORKERS = 8   # was 2: 2.5 segments/s, a quarter of a BEAM run's demand (job 17867346)
DEFAULT_TRIES = 3
CALL_TIMEOUT_S = 600
MAX_BACKOFF_S = 10
MAX_PRINTED_CALL_ERRORS = 3
NS_PER_MS = 1e6


def load_snapshot(path, sha):
    """seg_id -> (taxonomy_state, volatile) from a state_labels.jsonl-format file, only the
    labels made with prompt version sha; {} for no file or 'none'."""
    out = {}
    if not path or str(path).lower() == 'none' or not Path(path).exists():
        return out
    for line in Path(path).open():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get('prompt_sha') == sha and L.label_of(r) in L.TAXONOMY_STATES:
            out[r['seg_id']] = (L.label_of(r), bool(r.get('volatile')))
    return out


def _percentiles(values):
    if not values:
        return None
    v = sorted(values)
    return dict(n=len(v), p50=round(v[len(v) // 2], 1), p90=round(v[int(len(v) * .9)], 1),
                max=round(v[-1], 1))


class RuntimeLabeler:
    def __init__(self, base_url, model, out=None, snapshot=None, workers=None, tries=None,
                 max_tokens=300, reasoning_effort=None):
        self.base_url, self.model = base_url, model
        self.max_tokens, self.reasoning_effort = max_tokens, reasoning_effort
        self.system, self.user_t, self.sha = L.load_prompt()
        self.lock = threading.Lock()           # guards cache, st, call_ms (workers and daemon)
        self.st = Counter()
        snapshot = snapshot if snapshot is not None else os.environ.get('ASP_LABELER_CACHE', 'none')
        self.cache = load_snapshot(snapshot, self.sha)     # seg_id -> (taxonomy_state, volatile)
        self.st['snapshot_labels'] = len(self.cache)
        self.snapshot = str(snapshot)
        out = Path(out) if out else None
        self.seg_log = (out / 'adapter_labels.jsonl').open('a') if out else None
        self.cls_log = (out / 'adapter_taxonomy_states.jsonl').open('a') if out else None
        self.tries = int(tries or os.environ.get('ASP_LABELER_TRIES') or DEFAULT_TRIES)
        self.jobs, self.done = queue.Queue(), queue.Queue()
        self._ready = []
        self.pending = {}                      # handle -> dict(kind, t_submit, segs, need)
        self.waiting = {}                      # seg_id -> [handles]
        self.inflight = set()
        self.submitted = {}                    # handle -> md5 of the text last submitted for it
        self.delay_ms, self.call_ms = [], []
        importlib.import_module('requests')   # now, not on the first label: seconds on a shared FS
        n_workers = int(workers or os.environ.get('ASP_LABELER_WORKERS') or DEFAULT_WORKERS)
        self.threads = [threading.Thread(target=self._work, daemon=True) for _ in range(n_workers)]
        for thread in self.threads:
            thread.start()

    def _count(self, key, n=1):
        with self.lock:
            self.st[key] += n

    # ---- daemon side (single thread) -----------------------------------------------------
    def submit(self, handle, kind, text, t=None):
        """Queue the segments of a state's text that have no label yet."""
        # The same text for the same state again (one state seen by two processes, e.g. a chunk
        # the runner sends and the memory server reads, same id): keep the first submission, so
        # the taxonomy state record keeps the first kind and the first t_submit. New text (an
        # UPDATE) is submitted again.
        text_md5 = hashlib.md5((text or '').encode('utf-8', 'replace')).hexdigest()
        if self.submitted.get(handle) == text_md5:
            self._count('resubmits_skipped')
            return
        self.submitted[handle] = text_md5
        segments = split(kind, text)
        if not segments:
            return
        self._count('states')
        pending = dict(kind=kind, t_submit=t or time.monotonic_ns(), need=set(),
                       segs=[(s.seg_id, len(s.text.encode())) for s in segments])
        for s in segments:
            with self.lock:
                known = s.seg_id in self.cache
            if known:
                self._count('segments_known')
                continue
            pending['need'].add(s.seg_id)
            self.waiting.setdefault(s.seg_id, []).append(handle)
            if s.seg_id not in self.inflight:
                self.inflight.add(s.seg_id)
                self._count('segments_asked')
                self.jobs.put((s.seg_id, f'object {kind}, part {s.field}/{s.block}', s.text))
        self.pending[handle] = pending
        if not pending['need']:
            self._finish(handle)

    def results(self):
        """States whose taxonomy state is now known (every segment answered), since the last call."""
        while True:
            try:
                seg = self.done.get_nowait()
            except queue.Empty:
                break
            self.inflight.discard(seg)
            for handle in self.waiting.pop(seg, ()):
                pending = self.pending.get(handle)
                if pending is not None:
                    pending['need'].discard(seg)
                    if not pending['need']:
                        self._finish(handle)
        out, self._ready = self._ready, []
        return out

    def busy(self):
        return bool(self.inflight) or not self.jobs.empty()

    def _finish(self, handle):
        """Every segment of the state is answered: vote its taxonomy state by bytes."""
        pending = self.pending.pop(handle, None)
        if pending is None:
            return
        votes, volatile, unknown_bytes = Counter(), False, 0
        with self.lock:
            for seg, nbytes in pending['segs']:
                label = self.cache.get(seg)
                if label is None:
                    unknown_bytes += nbytes
                    continue
                votes[label[0]] += nbytes
                volatile = volatile or label[1]
        if not votes:
            self._count('states_unlabeled')
            return
        t_label = time.monotonic_ns()
        r = dict(handle=handle, kind=pending['kind'], t_submit=pending['t_submit'], t_label=t_label,
                 taxonomy_state=votes.most_common(1)[0][0], volatile=volatile, mixed=len(votes) > 1,
                 segments=len(pending['segs']), unknown_bytes=unknown_bytes)
        self.delay_ms.append((t_label - pending['t_submit']) / NS_PER_MS)
        if self.cls_log:
            self.cls_log.write(json.dumps(r) + '\n')
            self.cls_log.flush()
        self._ready.append(r)

    # ---- worker threads ------------------------------------------------------------------
    def _work(self):
        while True:
            seg, context, text = self.jobs.get()
            try:
                self._label(seg, context, text)
            except Exception as e:             # noqa: BLE001 - never lose the segment
                self._count('worker_errors')
                print(f'labeler: worker error on {seg}: {e!r}', flush=True)
            finally:
                self.done.put(seg)             # always answered, labeled or not

    def _ask(self, user):
        """Up to self.tries LLM calls; (parsed label or None, error name or None)."""
        result, error = None, None
        for attempt in range(self.tries):
            try:
                answer = L.call(self.base_url, self.model, self.system, user, timeout=CALL_TIMEOUT_S,
                                max_tokens=self.max_tokens, reasoning_effort=self.reasoning_effort)
                result = L.parse(answer)
                error = None if result else 'unparseable'
            except Exception as e:             # noqa: BLE001 - count and retry
                error = type(e).__name__
                with self.lock:
                    self.st['call_errors'] += 1
                    if self.st['call_errors'] <= MAX_PRINTED_CALL_ERRORS:
                        print(f'labeler: {type(e).__name__}: {e}', flush=True)
                time.sleep(min(2 ** attempt, MAX_BACKOFF_S))
            if result:
                break
        return result, error

    def _label(self, seg, context, text):
        user = self.user_t.replace('{context}', context).replace('{unit}', text)
        t0 = time.perf_counter()
        result, error = self._ask(user)
        call_ms = (time.perf_counter() - t0) * 1e3
        with self.lock:
            self.call_ms.append(call_ms)
            self.st['segments_labeled' if result else 'segments_failed'] += 1
            if not result:
                self.st[f'failed_{error}'] += 1
                return
            self.cache[seg] = (result['taxonomy_state'], result['volatile'])
        if self.seg_log:
            line = json.dumps(dict(seg_id=seg, taxonomy_state=result['taxonomy_state'],
                                   volatile=result['volatile'], mixed=result['mixed'],
                                   confidence=result['confidence'], reason=result['reason'],
                                   prompt_sha=self.sha, model=self.model, runtime=True,
                                   call_ms=round(call_ms, 1))) + '\n'
            with self.lock:                    # several workers write this file
                self.seg_log.write(line)
                self.seg_log.flush()

    def stats(self):
        with self.lock:
            return dict(model=self.model, base_url=self.base_url, prompt_sha=self.sha, snapshot=self.snapshot,
                        **dict(self.st), queue_left=self.jobs.qsize(), states_pending=len(self.pending),
                        label_delay_ms=_percentiles(self.delay_ms), call_ms=_percentiles(self.call_ms))
