# Source this file: loads team secrets from the workspace .env (outside the repo).
# Usage: source probe/env.sh
_ENV_FILE="${GENEALOGY_ENV_FILE:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)/.env}"
set -a; source "$_ENV_FILE"; set +a
export OPENROUTER_API_KEY="${OPENROUTER_API_KEY:-$OPENROUTER_KEY}"
export GENEALOGY_SERVER_URL="${GENEALOGY_SERVER_URL:-https://llmgenealogy.com}"
