"""Follow a streamed chat completion to its end, so its traced action ends with it.

A streamed OpenAI-SDK call returns at once; the work happens while the caller consumes the
stream. trace.observe wraps such a result in ObservedStream, which passes every chunk through
unchanged and calls done(summary) once, when the stream is exhausted, closed or dropped.

summary looks like a non-streamed completion:
    summary.choices[0].message.content    the answer text of all chunks
    summary.choices[0].finish_reason
    summary.usage                         the usage chunk, if the server sent one
    summary.timeline = {'t0_mono_ns': ..., 'points': [[ms since start, answer chars,
                                                       reasoning chars], ...]}

timeline keeps when the text arrived: one point at most every ASP_STREAM_POINT_MS (50) ms,
plus the first and the last chunk, so the time of any part of the output can be read off
(analysis/trace_export.py).
"""
import os
import time
from types import SimpleNamespace

POINT_SPACING_NS = int(float(os.environ.get('ASP_STREAM_POINT_MS', '50')) * 1e6)


def is_stream(result):
    """True for an iterator of chunks (not a plain container or string)."""
    return (hasattr(result, '__iter__') and hasattr(result, '__next__')
            and not isinstance(result, (dict, list, tuple, str, bytes)))


class ObservedStream:
    """Proxy for a streamed chat completion; see the module docstring."""

    def __init__(self, stream, done):
        self._stream = stream
        self._done = done
        self._answer_parts = []
        self._usage = None
        self._finish_reason = None
        self._ended = False
        self._started_ns = time.monotonic_ns()
        self._answer_chars = 0
        self._reasoning_chars = 0
        self._points = []
        self._last_point_ns = -1
        self._latest_unrecorded_point = None

    def _collect(self, chunk):
        try:
            got_text = False
            for choice in (getattr(chunk, 'choices', None) or []):
                delta = getattr(choice, 'delta', None)
                text = getattr(delta, 'content', None)
                if text:
                    self._answer_parts.append(text)
                    self._answer_chars += len(text)
                    got_text = True
                reasoning = getattr(delta, 'reasoning_content', None) or getattr(delta, 'reasoning', None)
                if isinstance(reasoning, str) and reasoning:
                    self._reasoning_chars += len(reasoning)
                    got_text = True
                if getattr(choice, 'finish_reason', None):
                    self._finish_reason = choice.finish_reason
            if got_text:
                self._add_point()
            if getattr(chunk, 'usage', None) is not None:
                self._usage = chunk.usage
        except Exception:
            pass

    def _add_point(self):
        elapsed_ns = time.monotonic_ns() - self._started_ns
        point = [round(elapsed_ns / 1e6, 1), self._answer_chars, self._reasoning_chars]
        if not self._points or elapsed_ns - self._last_point_ns >= POINT_SPACING_NS:
            self._points.append(point)
            self._last_point_ns = elapsed_ns
        else:
            self._latest_unrecorded_point = point

    def _end(self):
        if self._ended:
            return
        self._ended = True
        last = self._latest_unrecorded_point
        if last and (not self._points or last[0] > self._points[-1][0]):
            self._points.append(last)
        message = SimpleNamespace(content=''.join(self._answer_parts))
        choice = SimpleNamespace(message=message, finish_reason=self._finish_reason)
        summary = SimpleNamespace(choices=[choice], usage=self._usage,
                                  timeline={'t0_mono_ns': self._started_ns, 'points': self._points})
        try:
            self._done(summary)
        except Exception:
            pass

    def __iter__(self):
        return self

    def __next__(self):
        try:
            chunk = next(self._stream)
        except BaseException:           # StopIteration included: the stream is over
            self._end()
            raise
        self._collect(chunk)
        return chunk

    def close(self):
        try:
            if hasattr(self._stream, 'close'):
                self._stream.close()
        finally:
            self._end()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __del__(self):
        try:
            self._end()
        except Exception:
            pass

    def __getattr__(self, name):
        return getattr(self._stream, name)
