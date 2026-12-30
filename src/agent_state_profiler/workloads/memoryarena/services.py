"""Start MemoryArena's memory or environment server with observation hooks installed.

    python -m agent_state_profiler.workloads.memoryarena.services memory --port 18000
    python -m agent_state_profiler.workloads.memoryarena.services env --port 18005

Started by the job scripts (scripts/run/shopping.sh, physics.sh, ama_bench.sh, beam.sh) before
the runner. The memory server's backend hooks are in tracing/memory_hooks.py; the env server
records the shopping environment's state (tracing/states/environment.py).
"""
import argparse
import os
import sys

from agent_state_profiler.paths import arena
from agent_state_profiler.tracing.trace import RemoteActionMiddleware, install_llm_observer, observe

ARENA = arena()
sys.path.insert(0, str(ARENA))


def memory(port: int) -> None:
    sys.path.insert(0, str(ARENA / "memory"))
    # The port vendors its own mem0 under memory_systems/_vendor; load that one before
    # hooking its classes so the hooks land on the copy the server will use.
    vendor = ARENA / "memory/memory_systems/_vendor"
    sys.path.insert(0, str(vendor))
    import mem0

    assert mem0.__file__.startswith(str(vendor)), mem0.__file__
    import server
    import uvicorn

    # Hooks per backend, installed when the server first constructs it (memory_hooks.py);
    # ASP_MEMORY_PREIMPORT backends are imported here, before the port is bound.
    from agent_state_profiler.tracing import memory_hooks

    memory_hooks.install(server)

    server.app.add_middleware(RemoteActionMiddleware)
    uvicorn.run(server.app, host="127.0.0.1", port=port)


def env(port: int) -> None:
    import uvicorn
    from env.env_server import app
    # The environment server keeps purchase tracking; the authoritative page/catalog
    # state lives in the separate WebShop process (see agent_state_profiler.workloads.memoryarena.webshop_lite).
    try:    # shopping only; the physics env server serves formal-reasoning envs
        from env.env_systems.web_shopping_env.webshop_plus_client import WebshopPlusEnvClient
    except ImportError:
        WebshopPlusEnvClient = None
    from agent_state_profiler.tracing import state_access as st
    around = {"reset": st.around_env_reset, "step": st.around_env_step}     # env.task_state
    for method in ["reset", "step"] if WebshopPlusEnvClient else []:
        observe(WebshopPlusEnvClient, method, "webshop." + method, include_self=True, around=around[method])
    try:   # env.observation: the page text the runner gets back
        from env.env_systems.webshop_env import WebShopEnvironment
        observe(WebShopEnvironment, "_build_observation", "webshop.observation", around=st.around_env_observation)
    except ImportError:
        pass
    app.add_middleware(RemoteActionMiddleware)
    uvicorn.run(app, host="127.0.0.1", port=port)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("service", choices=["memory", "env"])
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    os.environ.setdefault("ASP_PROC", args.service[:6])
    install_llm_observer()
    if args.service == "memory":
        from agent_state_profiler.workloads.llm_options import install_memory_options
        opts = install_memory_options()
        if opts:
            print(f"memory LLM options: {opts}", flush=True)
    {"memory": memory, "env": env}[args.service](args.port)


if __name__ == "__main__":
    main()
