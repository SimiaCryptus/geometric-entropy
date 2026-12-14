#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$DIR/../../../../.." && pwd)"
HF_PLUGIN_CLI="$REPO_ROOT/Games/.agents/skills/hyperframes/scripts/plugin-cli.mjs"

resolve_hf() {
  if [[ -n "${HF_BIN:-}" && -x "$HF_BIN" ]]; then
    echo "$HF_BIN"
    return
  fi
  if command -v hyperframes >/dev/null 2>&1; then
    command -v hyperframes
    return
  fi
  local cached
  for cached in "$HOME"/.npm/_npx/*/node_modules/.bin/hyperframes; do
    if [[ -x "$cached" ]]; then
      echo "$cached"
      return
    fi
  done
  echo ""
}

HF_RESOLVED="$(resolve_hf)"

run_hf() {
  if [[ -n "$HF_RESOLVED" ]]; then
    "$HF_RESOLVED" "$@"
  else
    node "$HF_PLUGIN_CLI" "$@"
  fi
}

cd "$DIR"
node build-composition.mjs
run_hf check --json
OUT_PATH="$(node -e 'console.log(JSON.parse(require("fs").readFileSync("trailer.config.json","utf8")).outputPath || "../demo.mp4")')"
run_hf render --output "$OUT_PATH"
echo "[main-video] Rendered $OUT_PATH"
