#!/bin/bash
# Rebuild the run website's data from the run directories, encrypted with the site password,
# and build the page (web/dist). Commit web/public/site-data and push to publish it through
# .github/workflows/pages.yml.
#   bash scripts/build_site.sh            # all runs; views that are missing are made first
#   ASP_SITE_PASSWORD_FILE=...            # default ~/.config/asp-site/password (chmod 600)
#   ASP_NODE=/path/to/node/bin            # Node.js for the local build (optional)
set -euo pipefail
ASP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
site="${ASP_SITE:-$ASP_ROOT/configs/site.env}"
[[ -f "$site" ]] && { set -a; . "$site"; set +a; }
: "${ASP_RUNS_DIR:=$ASP_ROOT/runs}" "${ASP_SITE_PASSWORD_FILE:=$HOME/.config/asp-site/password}"
PY="${ASP_PYTHON:-python3}"
[[ -s "$ASP_SITE_PASSWORD_FILE" ]] || { echo "no password in $ASP_SITE_PASSWORD_FILE"; exit 1; }
ASP_SITE_PASSWORD="$(cat "$ASP_SITE_PASSWORD_FILE")" PYTHONPATH="$ASP_ROOT/src" \
    "$PY" -m agent_state_profiler.analysis.site "$ASP_RUNS_DIR" --build --password-env ASP_SITE_PASSWORD
if [[ -n "${ASP_NODE:-}" ]]; then export PATH="$ASP_NODE:$PATH"; fi
if command -v npm > /dev/null; then
    (cd "$ASP_ROOT/web" && npm ci --no-audit --no-fund && npm run build)
    echo "built $ASP_ROOT/web/dist (preview: cd web/dist && python3 -m http.server)"
else
    echo "no npm here: the page is built by GitHub Actions after you push web/"
fi
