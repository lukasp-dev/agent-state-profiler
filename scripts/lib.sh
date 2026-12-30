# shellcheck shell=bash
# Shared library of the run scripts (scripts/run/*.sh, scripts/dev/test_netns.sh).
# Source it, do not run it. The caller sets ASP_ROOT (the repo root) first:
#   ASP_ROOT="${ASP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
#   . "$ASP_ROOT/scripts/lib.sh"
#
# A run script goes through these steps:
#   load_site                          site.env, defaults, ports, environment     lib/site.sh, lib/ports.sh
#   enter_netns "$@"                   re-run itself in a private network ns     lib/netns.sh, lib/placement.sh
#   new_run_dir LABEL                  $OUT, host/GPU/placement/versions records  lib/run_dir.sh
#   (write its configs into $OUT)
#   trap cleanup_children EXIT TERM INT                                           lib/cleanup.sh
#   start_models                       local disk, GPU check, vLLM servers,       lib/servers.sh, lib/local_disk.sh,
#                                      labeler, samplers, adapter                 lib/model_files.sh, lib/labeler.sh,
#                                                                                 lib/monitors.sh, lib/nsys.sh
#   (start memory/env servers with state_dir and wait_health, run the workload, phase "...")
# At exit cleanup_children stops everything, copies local output back and queues the run site
# update (lib/site_update.sh).
#
# The functions live in scripts/lib/, one file per topic; this file only sources them.

for _asp_lib_part in ports site placement netns run_dir local_disk model_files nsys servers \
        labeler monitors site_update cleanup; do
    # shellcheck source=/dev/null
    . "$(dirname "${BASH_SOURCE[0]}")/lib/$_asp_lib_part.sh"
done
unset _asp_lib_part
