#!/bin/bash
# Start a single role. With make -j2 develop each role owns a separate log.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
role=${1:?specify backend, visualization, review or research}
task=${2:?specify a Markdown task file}
[[ -s "$task" && -f "$task" ]] || { echo "Missing task file: $task" >&2; exit 2; }
mkdir -p outputs/dev/runs
run=$(mktemp -d "outputs/dev/runs/$role.XXXXXXXX")
echo "$role -> $run"
instructions='Read AGENTS.md and docs/WEB_API.md first. Stay in the assigned role. The manager runs graphify, the integration tests and the local server. Do not delegate, run a server, publish or commit. Report in Korean.'
request=$(cat "$task")

claude_role() {
  local model="$1" tools="$2" assignment="$3" output="$4"
  claude -p --model "$model" --effort xhigh --no-session-persistence \
    --permission-mode dontAsk --strict-mcp-config --tools "$tools" --allowedTools "$tools" \
    -- "$instructions $assignment
$request" > "$run/$output.md" 2> "$run/$output.log"
}

case "$role" in
  backend)
    claude_role claude-opus-5-5 Read,Grep,Glob,Edit,Write \
      'Implement only src/lif/web_api.py and tests/test_web_api.py. Do not edit any other file.' result ;;
  visualization)
    codex exec --ephemeral --model gpt-6.3-astra -c 'model_reasoning_effort="xhigh"' \
      --sandbox workspace-write --output-last-message "$run/result.md" \
      "$instructions Implement only the visualization in web/. Do not edit any other file.
$request" > "$run/codex.log" 2>&1 ;;
  review)
    claude_role claude-fable-5-2 Read,Grep,Glob \
      'Independently verify the integrated implementation. Check evidence in outputs/dev/qa. Report reproducible findings, severity and any verification gaps.' result ;;
  research)
    claude_role claude-sonnet-5-5 Read,Grep,Glob,WebSearch,WebFetch \
      'Research the question using primary sources. Include links, versions and uncertainties.' sources
    claude_role claude-opus-5-5 Read,Grep,Glob,WebSearch,WebFetch \
      "Independently verify the claims in $run/sources.md against primary sources. Flag unsupported conclusions." result ;;
  *) echo "Unknown role: $role" >&2; exit 2 ;;
esac
cat "$run/result.md"
