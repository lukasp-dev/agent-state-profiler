"""MemoryArena's WebShop lite server with tracing hooks, launched in its own process.

MemoryArena starts this server as ``python -m <upstream_launch_module>``, so a run
config that names this module gets the hooks without any change to MemoryArena:

    "upstream_launch_module": "agent_state_profiler.workloads.memoryarena.webshop_lite"

The process inherits PYTHONPATH from the runner, which adds this package's src/.
"""
import os

# ASP_WEBSHOP_SEARCH_ROOT: a node-local copy of the Lucene search index (run_shopping.sh).
# The index is memory-mapped; page-faulting it in from a cold network filesystem (Lustre)
# stalled the first search for 20+ minutes. MemoryArena's run_shopping.py hard-codes
# MEMORYARENA_WEBSHOP_SEARCH_ROOT for this process, so override it here, before the
# WebShop modules read it.
if os.environ.get("ASP_WEBSHOP_SEARCH_ROOT"):
    os.environ["MEMORYARENA_WEBSHOP_SEARCH_ROOT"] = os.environ["ASP_WEBSHOP_SEARCH_ROOT"]

from agent_state_profiler.tracing import state_access as st  # noqa: E402
from agent_state_profiler.tracing.trace import RemoteActionMiddleware, observe  # noqa: E402
from env.env_systems.web_shopping_env.runtime.service import launch_lite  # noqa: E402

# Environment state (state_access: webshop.session, webshop.catalog) on each call.
_AROUND = {"create": st.around_webshop_create, "reset": st.around_webshop_reset,
           "step": st.around_webshop_step, "close": st.around_webshop_close}
for _method in ["create", "reset", "step", "close"]:
    observe(launch_lite.WebshopEnvServerLite, _method, "webshop.runtime." + _method, include_self=True,
            around=_AROUND[_method])
# The env server's requests carry its action id (X-ASP-Action): link these actions to it, so they
# get the caller's session and task, as the memory and env servers' actions do.
launch_lite.app.add_middleware(RemoteActionMiddleware)

if __name__ == "__main__":
    launch_lite.main()
