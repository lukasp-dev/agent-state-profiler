"""OS-side interface of the adapter, with user-space stand-ins for the kernel.

The Adapter (core.py) calls a backend whenever the OS would need to hear about a state:

    create(obj, word)   a new process-decoupled state object with its hint word
    update(obj, word)   the hint word changed
    access(obj, edge)   a use (planned uses arrive here before they happen)
    release(obj)        the object's lifetime ended (an action ending is not a release)
    close() -> stats

There is no real OS integration; these classes stand in for one:

Backend: counts the requests only (replay.py --backend none).

LogBackend: writes the request stream as JSON lines - what a kernel interface would receive -
and its size (hint traffic overhead).

ShmBackend: every state is a file in /dev/shm (tmpfs), sized to the state, mapped, and kept
in a registry, so it outlives the process that created it and another process can open it by
handle. Hints become madvise calls on the mapping:
    expected reuse next_turn / in_task  -> MADV_WILLNEED
    reuse none and priority low         -> MADV_COLD    (deactivate: reclaimed first)
    discardable                         -> MADV_PAGEOUT (reclaim now), or with allow_discard,
                                           punch a hole (content dropped, size kept)
These are today's Linux knobs; the point is the interface, not that madvise is the policy.

    backend = LogBackend(run_dir / 'adapter_requests.jsonl')
    adapter = Adapter(backend)
"""
import ctypes
import hashlib
import json
import mmap
import os
from pathlib import Path

from agent_state_profiler.adapter import hints as H

PAGE = mmap.PAGESIZE
MADV_COLD = getattr(mmap, 'MADV_COLD', 20)          # Linux >= 5.4
MADV_PAGEOUT = getattr(mmap, 'MADV_PAGEOUT', 21)
FALLOC_FL_KEEP_SIZE, FALLOC_FL_PUNCH_HOLE = 0x01, 0x02
FILL_BYTE = b'\x5a'                                 # stand-in content that makes pages resident
SOON = ('next_turn', 'in_task')                     # expected reuse that earns MADV_WILLNEED


class Backend:
    """Counts requests; the base of the other backends."""

    def __init__(self, layout=H.FULL):
        self.layout = layout
        self.n = dict(create=0, update=0, access=0, release=0)

    def create(self, obj, word):
        self.n['create'] += 1

    def update(self, obj, word):
        self.n['update'] += 1

    def access(self, obj, edge):
        self.n['access'] += 1

    def release(self, obj):
        self.n['release'] += 1

    def close(self):
        return dict(requests=dict(self.n), hint_word_bits=H.bits(self.layout))


class LogBackend(Backend):
    """Writes each request as one compact JSON line to path."""

    def __init__(self, path, layout=H.FULL, pte_layout=H.PTE3):
        super().__init__(layout)
        self.path, self.pte = Path(path), pte_layout
        self.f = self.path.open('w')
        self.bytes = 0

    def _write(self, record):
        line = json.dumps(record, separators=(',', ':')) + '\n'
        self.bytes += len(line)
        self.f.write(line)

    def create(self, obj, word):
        super().create(obj, word)
        self._write(dict(op='create', h=obj.state_handle, kind=obj.kind, size=obj.size, t=obj.created_ns,
                         word=word, pte=H.pack(obj.hints, self.pte)))

    def update(self, obj, word):
        super().update(obj, word)
        self._write(dict(op='update', h=obj.state_handle, t=obj.last_ns, word=word,
                         pte=H.pack(obj.hints, self.pte)))

    def access(self, obj, edge):
        super().access(obj, edge)
        self._write(dict(op='access', h=obj.state_handle, a=edge.action_id, acc=edge.access, phase=edge.phase,
                         pat=edge.access_pattern, scope=edge.scope, t=edge.t_ns))

    def release(self, obj):
        super().release(obj)
        self._write(dict(op='release', h=obj.state_handle, t=obj.released_ns))

    def close(self):
        self.f.close()
        out = super().close()
        out.update(log=str(self.path), log_bytes=self.bytes)
        return out


def _page_rounded(nbytes):
    """nbytes rounded up to whole pages, at least one page."""
    pages = -(-max(nbytes, 1) // PAGE)
    return max(PAGE, pages * PAGE)


class ShmBackend(Backend):
    """Each state as a mapped /dev/shm file; hints become madvise calls (see module docstring)."""

    def __init__(self, root='/dev/shm/asp-states', layout=H.FULL, allow_discard=False, touch=True):
        super().__init__(layout)
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.allow_discard, self.touch = allow_discard, touch
        self.maps = {}                       # handle -> (fd, mmap, size)
        self.registry = {}                   # handle -> dict(file, size, kind, word)
        self.madvise = dict(willneed=0, cold=0, pageout=0, punch=0)
        self.libc = ctypes.CDLL(None, use_errno=True)

    def _path(self, handle):
        return self.root / hashlib.md5(handle.encode()).hexdigest()

    def create(self, obj, word):
        super().create(obj, word)
        size = _page_rounded(obj.size)
        path = self._path(obj.state_handle)
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        os.ftruncate(fd, size)
        mapping = mmap.mmap(fd, size)
        if self.touch:
            mapping[:] = FILL_BYTE * size
        self.maps[obj.state_handle] = (fd, mapping, size)
        self.registry[obj.state_handle] = dict(file=str(path), size=size, kind=obj.kind, word=word)
        self._advise(obj)

    def update(self, obj, word):
        super().update(obj, word)
        if obj.state_handle in self.registry:
            self.registry[obj.state_handle]['word'] = word
        self._advise(obj)

    def _advise(self, obj):
        fd, mapping, size = self.maps.get(obj.state_handle, (None, None, 0))
        if mapping is None:
            return
        h = obj.hints
        try:
            if h.discardable:
                self._discard(fd, mapping, size)
            elif h.expected_reuse in SOON:
                mapping.madvise(mmap.MADV_WILLNEED)
                self.madvise['willneed'] += 1
            elif h.expected_reuse == 'none' and h.priority == 'low':
                mapping.madvise(MADV_COLD)
                self.madvise['cold'] += 1
        except OSError:
            pass

    def _discard(self, fd, mapping, size):
        if not self.allow_discard:
            mapping.madvise(MADV_PAGEOUT)
            self.madvise['pageout'] += 1
            return
        result = self.libc.fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
                                     ctypes.c_long(0), ctypes.c_long(size))
        if result == 0:
            self.madvise['punch'] += 1

    def release(self, obj):
        super().release(obj)
        fd, mapping, _ = self.maps.pop(obj.state_handle, (None, None, 0))
        if mapping is not None:
            mapping.close()
            os.close(fd)
        self.registry.pop(obj.state_handle, None)
        try:
            self._path(obj.state_handle).unlink()
        except FileNotFoundError:
            pass

    def close(self, unlink=True):
        live_bytes = sum(size for _, _, size in self.maps.values())
        (self.root / 'registry.json').write_text(json.dumps(self.registry))
        for handle in list(self.maps):
            fd, mapping, _ = self.maps.pop(handle)
            mapping.close()
            os.close(fd)
            if unlink:
                self._path(handle).unlink(missing_ok=True)
        out = super().close()
        out.update(madvise=dict(self.madvise), live_bytes_at_close=live_bytes, root=str(self.root))
        return out
