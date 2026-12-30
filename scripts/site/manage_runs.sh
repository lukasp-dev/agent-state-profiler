#!/bin/bash
# Hide, show, trash or restore runs of the run website, then redeploy it. The site's Manage page
# writes these lines; paste them on a login node.
#   bash scripts/site/manage_runs.sh hide    <handle>...    off the site, data kept
#   bash scripts/site/manage_runs.sh show    <handle>...    back on the site
#   bash scripts/site/manage_runs.sh trash   <handle>...    move to $ASP_RUNS_DIR/.trash (off the site)
#   bash scripts/site/manage_runs.sh restore <handle>...    back from .trash
#   bash scripts/site/manage_runs.sh list    [hidden|trash]
#   bash scripts/site/manage_runs.sh purge   --older-than 30   delete trash for good (no redeploy)
# The site changes when the queued update job ends (a few minutes); ASP_SITE_UPDATE=0 skips it.
set -euo pipefail
ASP_ROOT="${ASP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
site="$ASP_ROOT/configs/site.env"
runs_dir="${ASP_RUNS_DIR:-}"          # set by the caller: wins over site.env
# shellcheck source=/dev/null
[[ -f "$site" ]] && { set -a; . "$site"; set +a; }
ASP_RUNS_DIR="${runs_dir:-${ASP_RUNS_DIR:-$ASP_ROOT/runs}}"
export ASP_RUNS_DIR

action="${1:?hide|show|trash|restore|list|purge}"
PYTHONPATH="$ASP_ROOT/src" "${ASP_PYTHON:-python3}" -m agent_state_profiler.views.manage_runs "$@"

case "$action" in list|purge) exit 0 ;; esac
[[ "${ASP_SITE_UPDATE:-1}" == 1 ]] || exit 0
# shellcheck disable=SC2086  # ASP_SITE_SLURM_ARGS is a list of flags
id=$(sbatch --parsable ${ASP_SITE_SLURM_ARGS:---account=gts-ag117 -p cpu-small -q inferno} \
        --output="$ASP_RUNS_DIR/site-update-%j.log" --export=ALL,ASP_ROOT="$ASP_ROOT" \
        "$ASP_ROOT/scripts/slurm/update_site.sh")
echo "site update queued: job $id (log $ASP_RUNS_DIR/site-update-$id.log)"
