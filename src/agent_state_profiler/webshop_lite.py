"""MemoryArena's WebShop lite server with tracing hooks, launched in its own process.

MemoryArena starts this server as ``python -m <upstream_launch_module>``, so a run
config that names this module gets the hooks without any change to MemoryArena:

    "upstream_launch_module": "agent_state_profiler.webshop_lite"

The process inherits PYTHONPATH from the runner, which adds this package's src/.
"""
from agent_state_profiler.trace import observe
from env.env_systems.web_shopping_env.runtime.service import launch_lite

for _method in ["create", "reset", "step", "close"]:
    observe(launch_lite.WebshopEnvServerLite, _method, "webshop.runtime." + _method, include_self=True)

if __name__ == "__main__":
    launch_lite.main()
