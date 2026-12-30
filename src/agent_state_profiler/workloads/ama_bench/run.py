"""Run AMA-Bench's own src/run.py with the shared-memory methods registered and traced.

    python -m agent_state_profiler.workloads.ama_bench.run <src/run.py arguments>

AMA-Bench is used unmodified (third_party/AMA-Bench). This module only:
  - registers mem0 / memgpt / hipporag2 / memorag / server-* (memory_server_method.py),
  - records construction / retrieval / LLM calls as trace events in ASP_OUT, so the
    episode's state can be followed like the MemoryArena runs.
"""
import os
import runpy
import sys
from pathlib import Path

from agent_state_profiler.paths import REPO_ROOT
from agent_state_profiler.tracing.trace import event, install_llm_observer, observe

AMA = Path(os.environ.get("ASP_AMA_BENCH", REPO_ROOT / "third_party" / "AMA-Bench")).resolve()


def _install_hooks() -> None:
    from agent_state_profiler.tracing import state_access as st

    install_llm_observer(around=st.around_runner_llm)
    from agent_state_profiler.workloads.llm_options import install_agent_options
    install_agent_options()
    from src.memory_interface import MemoryQAInterface
    from src.model_client import ModelClient

    observe(MemoryQAInterface, "memory_construction", "ama.memory_construction")
    observe(MemoryQAInterface, "answer_question", "ama.answer_question")
    observe(MemoryQAInterface, "answer_all_questions_batch", "ama.answer_all_questions")
    observe(ModelClient, "query", "ama.llm.query")
    from agent_state_profiler.workloads.ama_bench import memory_server_method

    for cls in memory_server_method.CLASSES.values():
        observe(cls, "_post", "memory.http", around=st.around_runner_memory_post)


def _longcontext_tokenizer() -> None:
    """AMA-Bench's longcontext loads its tokenizer from the config's `model`, which for a vLLM
    server is the served name (Qwen/Qwen3.8-27B), not a path: offline that fails, and without a
    tokenizer it does not truncate at all (23809-token prompt + 8192 answer > 32000, HTTP 400,
    job 17856791). Load it from the served weights (ASP_LLM_MODEL) instead; the cut stays
    AMA-Bench's own (first 70% / last 30% of the budget)."""
    from src.method.longcontext import LongContextMethod

    original = LongContextMethod.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        path = os.environ.get("ASP_LLM_MODEL")
        if self.tokenizer is None and path:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(path)
            event("ama_longcontext_tokenizer", path=path, max_model_length=self.max_model_length,
                  max_response_tokens=self.max_response_tokens)
    LongContextMethod.__init__ = init


def main() -> None:
    sys.path.insert(0, str(AMA))
    os.chdir(AMA)  # its configs and defaults are relative to the repo root
    from agent_state_profiler.workloads.ama_bench import memory_server_method

    memory_server_method.register()
    _install_hooks()
    _longcontext_tokenizer()
    event("session_start", definition="AMA-Bench run", command=sys.argv[1:])
    sys.argv = [str(AMA / "src" / "run.py"), *sys.argv[1:]]
    try:
        runpy.run_path(str(AMA / "src" / "run.py"), run_name="__main__")
    except BaseException as e:
        event("session_end", status="error", error=f"{type(e).__name__}: {e}")
        raise
    event("session_end", status="runner_returned")


if __name__ == "__main__":
    main()
