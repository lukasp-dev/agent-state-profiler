"""Start MemoryArena's memory or environment server with observation hooks installed.

    python -m agent_state_profiler.services memory --port 18000
    python -m agent_state_profiler.services env --port 18005
"""
import argparse
import sys

from agent_state_profiler.paths import arena
from agent_state_profiler.trace import install_llm_observer, observe

ARENA = arena()
sys.path.insert(0, str(ARENA))


def memory(port: int) -> None:
    sys.path.insert(0, str(ARENA / "memory"))
    # The port vendors its own mem0 under memory_systems/_vendor; load that one before
    # hooking its classes so the hooks land on the copy the server will use.
    vendor = ARENA / "memory/memory_systems/_vendor"
    sys.path.insert(0, str(vendor))
    import mem0
    from mem0.embeddings.openai import OpenAIEmbedding
    from mem0.memory.main import Memory
    from mem0.vector_stores.qdrant import Qdrant

    assert mem0.__file__.startswith(str(vendor)), mem0.__file__
    for method in ["insert", "update", "search", "get", "delete"]:
        observe(Qdrant, method, "qdrant." + method)
    # Label kept as embedding.local for export compatibility (served by local vLLM).
    observe(OpenAIEmbedding, "embed", "embedding.local")
    for method in ["add", "search", "_add_to_vector_store"]:
        observe(Memory, method, "mem0." + method)
    import server
    import uvicorn

    uvicorn.run(server.app, host="127.0.0.1", port=port)


def env(port: int) -> None:
    import uvicorn
    from env.env_server import app
    # The environment server keeps purchase tracking; the authoritative page/catalog
    # state lives in the separate WebShop process (see agent_state_profiler.webshop_lite).
    from env.env_systems.web_shopping_env.webshop_plus_client import WebshopPlusEnvClient

    for method in ["reset", "step"]:
        observe(WebshopPlusEnvClient, method, "webshop." + method, include_self=True)
    uvicorn.run(app, host="127.0.0.1", port=port)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("service", choices=["memory", "env"])
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    install_llm_observer()
    {"memory": memory, "env": env}[args.service](args.port)


if __name__ == "__main__":
    main()
