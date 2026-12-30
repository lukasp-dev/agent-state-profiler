#!/bin/bash
#SBATCH --job-name=asp-site-update
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
# Update the run website (https://<ASP_SITE_PROJECT>.vercel.app): make the views of runs that
# do not have them yet, re-encrypt the run data with the site password, and deploy.
# queue_site_update (scripts/lib/site_update.sh) queues this as a small CPU job when a run ends
# (ASP_SITE_UPDATE=1, the default when the password file and a Vercel login exist), so the GPU
# job does not spend time on it.
# By hand:  bash scripts/slurm/update_site.sh
#   ASP_SITE_PROJECT=agent-state-runs     Vercel project
#   ASP_SITE_DIR=<runs dir>/../asp-site-deploy   what is deployed (app + encrypted data)
#   ASP_SITE_PASSWORD_FILE=~/.config/asp-site/password
# Updates are serialized with a lock; a run that ends during an update is picked up by its own
# update job afterwards.
set -euo pipefail
ASP_ROOT="${ASP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
site="${ASP_SITE:-$ASP_ROOT/configs/site.env}"
# shellcheck source=/dev/null
[[ -f "$site" ]] && { set -a; . "$site"; set +a; }
: "${ASP_RUNS_DIR:=$ASP_ROOT/runs}" "${ASP_SITE_PROJECT:=agent-state-runs}"
: "${ASP_SITE_PASSWORD_FILE:=$HOME/.config/asp-site/password}"
: "${ASP_SITE_DIR:=$(dirname "$ASP_RUNS_DIR")/asp-site-deploy}"
PY="${ASP_PYTHON:-python3}"
export PATH="$HOME/.local/bin:$PATH"          # node / npx (see README: run website)
log() { printf '%s %s\n' "$(date '+%m-%d %H:%M:%S')" "$*"; }

[[ -s "$ASP_SITE_PASSWORD_FILE" ]] || { log "no site password ($ASP_SITE_PASSWORD_FILE); nothing to do"; exit 0; }
command -v npx > /dev/null || { log "no npx on PATH; cannot build or deploy"; exit 1; }
mkdir -p "$ASP_SITE_DIR"
exec 9> "$ASP_SITE_DIR/.lock"
log "waiting for the site lock"; flock 9; log "updating the run site"

# 1. data: views of new runs, then everything re-encrypted (a few seconds for all runs)
ASP_SITE_PASSWORD="$(cat "$ASP_SITE_PASSWORD_FILE")" PYTHONPATH="$ASP_ROOT/src" \
    "$PY" -m agent_state_profiler.views.site "$ASP_RUNS_DIR" --build \
    --out "$ASP_SITE_DIR/site-data" --password-env ASP_SITE_PASSWORD
# 2. the page: rebuilt when web/ changed since the last build
web="$ASP_ROOT/web"
if [[ ! -f "$web/dist/index.html" || -n "$(find "$web/src" "$web/index.html" "$web/package.json" -newer "$web/dist/index.html" -print -quit)" ]]; then
    log "building the page"
    (cd "$web" && npm ci --no-audit --no-fund > /dev/null && npm run build > /dev/null)
fi
rsync -a --delete --exclude=site-data --exclude=.lock --exclude=.vercel "$web/dist/" "$ASP_SITE_DIR/"
# 3. deploy
url=$(npx -y vercel@latest deploy "$ASP_SITE_DIR" --prod --yes --project "$ASP_SITE_PROJECT" --create-if-missing 2>/dev/null \
      | grep -oE 'https://[^ ]+\.vercel\.app' | tail -1 || true)
log "deployed ${url:-(see vercel output)} -> https://$ASP_SITE_PROJECT.vercel.app"
