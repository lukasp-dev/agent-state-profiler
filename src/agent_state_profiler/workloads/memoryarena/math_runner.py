"""Run MemoryArena's formal-reasoning scripts with optional run-time adjustments.

MemoryArena itself stays at upstream + port.patch; these options are applied from
outside by wrapping classes before the script runs. With no option set, the run is
exactly ``python run_math.py ...`` / the offline judge.

    python -m agent_state_profiler.workloads.memoryarena.math_runner run   -c CONFIG --paper_names P
    python -m agent_state_profiler.workloads.memoryarena.math_runner judge CONFIG --paper_name P --judge_model M

The run is traced like the other workloads (trace-<pid>.jsonl in ASP_OUT): LLM calls,
memory-server and env-server HTTP calls, session start/end; ASP_SESSION_ID names it.

Environment options:
  ASP_LLM_MAX_TOKENS=N   raise the agent's output cap (hard-coded 4096 in agent/math.py);
                         needed when the model thinks before answering.
  ASP_AGENT_THINK_BUDGET=N  cap the agent's thinking at N tokens, then force the answer
                         (llm_options.ThinkBudget); the output cap above still bounds the total.
  ASP_STEP_JUDGE=1       judge every subtask right after it is answered, as upstream
                         MemoryArena does (the port defers judging to after the run).
                         With memory.judge_result_in_memory=true in the config, the
                         verdict (CORRECT/INCORRECT) is written into memory with the
                         subtask, so later subtasks know which earlier answers failed.
  ASP_JUDGE_MODEL=NAME   model for ASP_STEP_JUDGE (default ASP_LLM_NAME, else Qwen/Qwen3-32B).
  THINKING=agent / ASP_AGENT_REASONING_EFFORT   agent-only reasoning (llm_options.py).
  ASP_JUDGE_NO_THINK=1   ask the judge for a direct yes/no (Qwen3 enable_thinking=False).
"""
import functools
import os
import runpy
import sys
import time

from agent_state_profiler.paths import arena

ARENA = arena()
JUDGE_SYSTEM = "You are a helpful assistant that judges the equivalence of two mathematical expressions."


def _patch_openai() -> None:
    max_tokens = int(os.environ.get("ASP_LLM_MAX_TOKENS") or 0)
    if int(os.environ.get("ASP_AGENT_THINK_BUDGET") or 0):
        # the agent's floor is applied by llm_options (outside the trace observer, before the
        # think budget splits the call); raising it here, inside, would undo the budget
        max_tokens = 0
    judge_no_think = os.environ.get("ASP_JUDGE_NO_THINK") == "1"
    if not max_tokens and not judge_no_think:
        return
    from openai.resources.chat.completions import Completions

    original = Completions.create

    @functools.wraps(original)
    def create(self, *args, **kwargs):
        messages = kwargs.get("messages") or []
        is_judge = bool(messages) and messages[0].get("content") == JUDGE_SYSTEM
        if is_judge and judge_no_think:
            extra = dict(kwargs.get("extra_body") or {})
            extra.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
            kwargs["extra_body"] = extra
        elif max_tokens:
            for key in ("max_tokens", "max_completion_tokens"):
                if key in kwargs and kwargs[key] is not None and kwargs[key] < max_tokens:
                    kwargs[key] = max_tokens
        return original(self, *args, **kwargs)

    Completions.create = create


def _patch_step_judge() -> None:
    if os.environ.get("ASP_STEP_JUDGE") != "1":
        return
    from openai import OpenAI

    from env.env_client import EnvironmentClient
    from env.env_systems.formal_reasoning_env.eval_math_judgements import _judge_one

    judge_model = os.environ.get("ASP_JUDGE_MODEL") or os.environ.get("ASP_LLM_NAME", "Qwen/Qwen3-32B")
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"), base_url=os.environ.get("OPENAI_BASE_URL"))
    original = EnvironmentClient.step

    @functools.wraps(original)
    def step(self, action, ground_truth=None, need_judge=False, **kwargs):
        result = original(self, action, ground_truth=ground_truth, need_judge=need_judge, **kwargs)
        observation = result.get("observation") or {}
        if ground_truth is None or result.get("judge_result") is not None:
            return result
        query = action.get("prompt", "") if isinstance(action, dict) else ""
        answer = observation.get("final")
        t0 = time.perf_counter()
        is_correct, feedback = _judge_one(client, judge_model, query, str(answer), str(ground_truth))
        verdict = {"is_correct": is_correct, "feedback": feedback,
                   "judge_model": judge_model, "wall_s": time.perf_counter() - t0}
        result["judge_result"] = verdict
        result["reward"] = 1.0 if is_correct else 0.0
        observation["judge_result"], observation["reward"] = verdict, result["reward"]
        return result

    EnvironmentClient.step = step


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("run", "judge"):
        sys.exit(__doc__)
    mode, rest = sys.argv[1], sys.argv[2:]
    sys.path.insert(0, str(ARENA))
    os.chdir(ARENA)
    _patch_openai()
    if mode == "run":
        _patch_step_judge()
        os.environ.setdefault("ASP_PROC", "runner")
        from agent_state_profiler.tracing.trace import event, install_llm_observer, observe
        from env.env_client import EnvironmentClient
        from memory.client import MemoryClient

        from agent_state_profiler.tracing import state_access as st

        install_llm_observer(around=st.around_runner_llm)
        from agent_state_profiler.workloads.llm_options import install_agent_options

        def _not_judge(kw):
            m = kw.get("messages") or []
            return not (m and m[0].get("content") == JUDGE_SYSTEM)

        install_agent_options(is_agent=_not_judge,
                              max_tokens_floor=int(os.environ.get("ASP_LLM_MAX_TOKENS") or 0))
        observe(MemoryClient, "_post", "memory.http", around=st.around_runner_memory_post)
        observe(EnvironmentClient, "_post", "environment.http")
        # task boundaries: run_math.py submits each subtask's answer with one env step
        _step, _n = EnvironmentClient.step, [0]

        @functools.wraps(_step)
        def step(self, *a, **kw):
            try:
                return _step(self, *a, **kw)
            finally:
                _n[0] += 1
                event("episode_end", step=_n[0], definition="subtask answered (env step)")
        EnvironmentClient.step = step
        sys.argv = [str(ARENA / "run_math.py"), *rest]
        event("session_start", definition="MemoryArena formal reasoning (run_math.py)", command=rest)
        try:
            runpy.run_path(str(ARENA / "run_math.py"), run_name="__main__")
        except BaseException as e:
            event("session_end", status="error", error=f"{type(e).__name__}: {e}")
            raise
        event("session_end", status="runner_returned")
    else:
        module = "env.env_systems.formal_reasoning_env.eval_math_judgements"
        sys.argv = [module, *rest]
        runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
