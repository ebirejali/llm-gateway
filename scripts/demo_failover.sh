#!/usr/bin/env bash
# Shows automatic failover: send a request, switch the primary provider off, send again.
set -euo pipefail
BASE="${BASE:-http://localhost:8080}"
KEY="${KEY:-dev-platform-key}"
BODY='{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hello"}]}'

echo "== primary on =="
curl -s "$BASE/v1/chat/completions" -H "Authorization: Bearer $KEY" -H 'content-type: application/json' -d "$BODY"
echo
echo "== switching openai off =="
curl -s -X POST "$BASE/admin/providers/openai/disable" -H "Authorization: Bearer $KEY"
echo
echo "== primary off, expect anthropic =="
curl -s "$BASE/v1/chat/completions" -H "Authorization: Bearer $KEY" -H 'content-type: application/json' -d "$BODY"
echo
curl -s -X POST "$BASE/admin/providers/openai/enable" -H "Authorization: Bearer $KEY" > /dev/null
