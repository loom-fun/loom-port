#!/usr/bin/env bash
# Run Claude Code on $WORK/prompt.md in the repo until $DEADLINE (epoch seconds), signed in by workload identity federation
# (.github/workflows/build-issue.yml). Claude Code exchanges the GitHub OIDC token in ANTHROPIC_IDENTITY_TOKEN_FILE for a
# short-lived Anthropic token by itself, and again whenever that expires. A GitHub OIDC token can be exchanged only once
# and lives minutes, so a background loop writes a fresh one every minute for the whole run.
# Writes $WORK/claude.jsonl (the stream-json transcript) and $WORK/claude-exit (124: killed at the deadline).
set -euo pipefail
: "${WORK:?}" "${DEADLINE:?}" "${ANTHROPIC_FEDERATION_RULE_ID:?}" "${ANTHROPIC_ORGANIZATION_ID:?}"
: "${ACTIONS_ID_TOKEN_REQUEST_URL:?the job needs permissions: id-token: write}"
cd "$(dirname "$0")/../.."
AUDIENCE=${ANTHROPIC_OIDC_AUDIENCE:-https://api.anthropic.com}
export ANTHROPIC_IDENTITY_TOKEN_FILE="$WORK/oidc/jwt"
mkdir -p "$WORK/oidc" "$WORK/bin" && chmod 700 "$WORK/oidc"
echo 124 > "$WORK/claude-exit"

mint() {
  curl -fsS -H "Authorization: bearer $ACTIONS_ID_TOKEN_REQUEST_TOKEN" "$ACTIONS_ID_TOKEN_REQUEST_URL&audience=$AUDIENCE" \
    | python3 -c 'import json, sys; print(json.load(sys.stdin)["value"])'
}

# the documented exchange, once, with its own assertion: fails fast with Anthropic's reason when the rule doesn't match
JWT=$(mint) python3 - <<'PY'
import json, os, sys, urllib.error, urllib.request
body = {"grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer", "assertion": os.environ["JWT"],
        "federation_rule_id": os.environ["ANTHROPIC_FEDERATION_RULE_ID"],
        "organization_id": os.environ["ANTHROPIC_ORGANIZATION_ID"]}
for k in ("service_account_id", "workspace_id"):
    if os.environ.get(f"ANTHROPIC_{k.upper()}"):
        body[k] = os.environ[f"ANTHROPIC_{k.upper()}"]
req = urllib.request.Request("https://api.anthropic.com/v1/oauth/token", data=json.dumps(body).encode(),
                             headers={"content-type": "application/json"})
try:
    r = json.load(urllib.request.urlopen(req, timeout=60))
except urllib.error.HTTPError as ex:
    sys.exit(f"Anthropic token exchange refused: HTTP {ex.code} {ex.read().decode(errors='replace')[:500]}")
print("token exchange:", json.dumps({k: "<redacted>" if k.endswith("token") else v for k, v in r.items()}))
if not r.get("access_token"):
    sys.exit("token exchange returned no access_token")
PY

mint > "$ANTHROPIC_IDENTITY_TOKEN_FILE"
( while sleep 60; do
    mint > "$ANTHROPIC_IDENTITY_TOKEN_FILE.new" && mv "$ANTHROPIC_IDENTITY_TOKEN_FILE.new" "$ANTHROPIC_IDENTITY_TOKEN_FILE" \
      || echo "warning: could not refresh the GitHub OIDC token" >&2
  done ) &
refresher=$!
trap 'kill $refresher 2>/dev/null || true' EXIT

cat > "$WORK/bin/time-left" <<EOF
#!/usr/bin/env bash
echo "\$(( ($DEADLINE - \$(date +%s)) / 60 )) minutes left (hard stop $(date -u -d "@$DEADLINE" '+%H:%M UTC'))"
EOF
chmod +x "$WORK/bin/time-left"

secs=$(( DEADLINE - $(date +%s) ))
if (( secs < 600 )); then echo "only ${secs}s left before the deadline: not starting" >&2; exit 124; fi
echo "Claude Code $(claude --version), ${secs}s until the deadline"

set +e
# no GitHub credentials for the agent: it can't push or mint OIDC tokens; the workflow publishes after it exits
env -u ACTIONS_ID_TOKEN_REQUEST_TOKEN -u ACTIONS_ID_TOKEN_REQUEST_URL -u GH_TOKEN -u GITHUB_TOKEN \
  PATH="$WORK/bin:$PATH" DISABLE_AUTOUPDATER=1 \
  timeout --kill-after=60 "$secs" \
  claude -p --dangerously-skip-permissions --output-format stream-json --verbose ${CLAUDE_MODEL:+--model "$CLAUDE_MODEL"} \
  < "$WORK/prompt.md" | tee "$WORK/claude.jsonl" | python3 .github/scripts/build_issue.py follow
code=${PIPESTATUS[0]}
set -e
echo "$code" > "$WORK/claude-exit"
echo "Claude Code exited with $code"
exit "$code"
