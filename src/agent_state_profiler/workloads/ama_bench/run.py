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


def main() -> None:
    sys.path.insert(0, str(AMA))
    os.chdir(AMA)  # its configs and defaults are relative to the repo root
    from agent_state_profiler.workloads.ama_bench import memory_server_method

    memory_server_method.register()
    _install_hooks()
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
