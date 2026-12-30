"""AMA-Bench methods backed by the shared memory server.

AMA-Bench ships only longcontext, bm25, embedding and its own AMA-Agent. The other
baselines (Mem0, MemGPT/Letta, HippoRAG2, MemoRAG, ...) run here on the same
implementations MemoryArena uses: the port's memory server (memory/server.py in the
patched MemoryArena), reached over HTTP. One memory store per episode:

    memory_construction(traj, task) -> /memory/initialize + /memory/add (whole trajectory;
                                       the server chunks it by the backend's token cap)
    memory_retrieve(memory, question) -> /memory/wrap_user_prompt, memory part only

Settings come from the environment (scripts/run/ama_bench.sh sets them):
  ASP_MEM_PORT / ASP_MEMORY_URL   memory server address
  ASP_MEMORY_INIT_KWARGS          JSON constructor kwargs for the backend (LLM, embedding)
"""
import json
import os
import re
import uuid
from typing import Any, Dict

import requests

from src.method.base_method import BaseMethod

_CONTEXT = re.compile(r"<memory_context>(.*?)</memory_context>", re.DOTALL)

# AMA-Bench method name -> memory server backend name.
BACKENDS = {
    "mem0": "mem0",
    "memgpt": "letta",          # MemGPT is maintained as Letta; the port runs it locally
    "hipporag2": "hipporag",    # HippoRAG v2
    "memorag": "memorag",
    "server-bm25": "bm25",            # the server's BM25, to cross-check against AMA's own
    "server-longcontext": "long_context",
}


class MemoryServerMethod(BaseMethod):
    backend: str = ""

    def __init__(self, config_path: str = None, client: Any = None, embedding_engine: Any = None):
        port = os.environ.get("ASP_MEM_PORT", "18000")
        self.base_url = os.environ.get("ASP_MEMORY_URL", f"http://127.0.0.1:{port}").rstrip("/")
        self.init_kwargs = json.loads(os.environ.get("ASP_MEMORY_INIT_KWARGS") or "{}")
        self.timeout = float(os.environ.get("ASP_MEMORY_TIMEOUT", "3600"))
        self.session = requests.Session()

    def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        response = self.session.post(self.base_url + path, json=payload, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def memory_construction(self, traj_text: str, task: str = "") -> Dict[str, Any]:
        user_id = f"ama-{uuid.uuid4().hex[:12]}"
        payload = {"user_id": user_id, "memory_system_name": self.backend}
        if self.init_kwargs:
            payload["init_kwargs"] = self.init_kwargs
        self._post("/memory/initialize", payload)
        text = f"Task: {task}\n\n{traj_text}" if task else traj_text
        added = self._post("/memory/add", {"user_id": user_id, "memory_system_name": self.backend, "chunk": text})
        return {"user_id": user_id, "n_pieces": added.get("n_pieces")}

    def memory_retrieve(self, memory: Dict[str, Any], question: str, **_: Any) -> str:
        data = self._post("/memory/wrap_user_prompt",
                          {"user_id": memory["user_id"], "memory_system_name": self.backend, "question": question})
        prompt = data.get("prompt") or ""
        match = _CONTEXT.search(prompt)
        return match.group(1).strip() if match else prompt


def _make(name: str, backend: str) -> type:
    cls = type(f"MemoryServer_{name.replace('-', '_')}", (MemoryServerMethod,), {"backend": backend})
    globals()[cls.__name__] = cls
    return cls


CLASSES = {name: _make(name, backend) for name, backend in BACKENDS.items()}


def register() -> None:
    """Add the methods to AMA-Bench's lazy registry so `--method <name>` accepts them."""
    from src import method_register

    for name, cls in CLASSES.items():
        method_register._LAZY_REGISTRY[name] = (__name__, cls.__name__)
