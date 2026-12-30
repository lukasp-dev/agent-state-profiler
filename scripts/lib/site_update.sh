# shellcheck shell=bash
# Run website update after a run (part of scripts/lib.sh).
#   queue_site_update   queue scripts/slurm/update_site.sh as a small CPU job that starts after
#                       this one (afterany), adds the run to the site and redeploys it
#
# On by default when the site password file and a Vercel login exist; ASP_SITE_UPDATE=0 turns it
# off. Runs made with ASP_SITE_UPDATE=0 or SMOKE=1 (test runs, run/matrix.sh) also get a
# .site-exclude marker in new_run_dir, so a later update for another run does not publish them.
# Called by cleanup_children at the end of a run, and by the outer copy of a script that ran in
# a network namespace (enter_netns); inside the namespace there is no network for sbatch.
#   ASP_SITE_PASSWORD_FILE   default ~/.config/asp-site/password
#   ASP_SITE_SLURM_ARGS      sbatch flags (default: this job's --account, -p cpu-small -q inferno)
queue_site_update() {
    [[ "${ASP_SITE_UPDATE:-1}" == 1 && "${SMOKE:-0}" != 1 && -n "${SLURM_JOB_ID:-}" ]] || return 0
    [[ -z "${ASP_IN_NETNS:-}" ]] || { echo "run site update: left to the outer script (no network in the namespace)"; return 0; }
    [[ -s "${ASP_SITE_PASSWORD_FILE:-$HOME/.config/asp-site/password}" ]] || return 0
    [[ -f "$HOME/.local/share/com.vercel.cli/auth.json" ]] || { phase "run site: no Vercel login; not updated"; return 0; }
    local acct id
    acct=$(grep -oE -- '--account=[^ ]+' <<< "${ASP_SLURM_ARGS:-}" | tail -1 || true)
    # shellcheck disable=SC2086  # ASP_SITE_SLURM_ARGS is a list of flags
    id=$(sbatch --parsable --dependency="afterany:$SLURM_JOB_ID" \
            --output="${ASP_RUNS_DIR:-$(dirname "${ASP_OUT_FINAL:-$OUT}")}/site-update-%j.log" \
            --export=ALL,ASP_ROOT="$ASP_ROOT" ${ASP_SITE_SLURM_ARGS:-$acct -p cpu-small -q inferno} \
            "$ASP_ROOT/scripts/slurm/update_site.sh" 2>&1) \
        && echo "run site update queued: job $id" \
        || echo "run site update not queued: $id"
}
