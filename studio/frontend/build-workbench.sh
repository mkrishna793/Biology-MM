#!/usr/bin/env bash
set -euo pipefail

FRONTEND_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$FRONTEND_DIR/../.." && pwd)"
STUDIO_MOLSTAR="${MOLSTAR_WORKSPACE:-$PROJECT_DIR/../Biology-MM-Studio/molstar}"
MODE="${1:-build}"

case "$MODE" in
    build|--dev|--verify) ;;
    *) echo "Usage: $0 [--dev | --verify]" >&2; exit 2 ;;
esac

STUDIO_APP='apps/biology-mm-studio'
STUDIO_EXTENSION='packages/extensions/biology-mm'
if [[ ! -f "$STUDIO_MOLSTAR/pnpm-workspace.yaml" ||
      ! -x "$STUDIO_MOLSTAR/$STUDIO_APP/node_modules/.bin/vite" ||
      ! -d "$STUDIO_MOLSTAR/$STUDIO_EXTENSION/node_modules" ]]; then
    echo "Set MOLSTAR_WORKSPACE to a prepared Biology-MM Mol* workspace with dependencies installed." >&2
    echo "Checked: $STUDIO_MOLSTAR" >&2
    exit 2
fi

STUDIO_STAGE="$(mktemp -d "${TMPDIR:-/tmp}/biology-mm-studio.XXXXXX")"
STUDIO_STAGE="$(cd -P "$STUDIO_STAGE" && pwd)"
STUDIO_VITE_PID=
cleanup() {
    if [[ -n "$STUDIO_VITE_PID" ]]; then
        kill -TERM "$STUDIO_VITE_PID" 2>/dev/null || true
        wait "$STUDIO_VITE_PID" 2>/dev/null || true
    fi
    rm -rf -- "$STUDIO_STAGE"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ "$(uname -s)" == Darwin ]]; then
    cp -cR "$STUDIO_MOLSTAR" "$STUDIO_STAGE/molstar"
else
    cp -a --reflink=auto "$STUDIO_MOLSTAR" "$STUDIO_STAGE/molstar"
fi
STUDIO_SOURCE="$STUDIO_STAGE/molstar"
rsync -a --delete "$FRONTEND_DIR/biology-mm-studio/src/" "$STUDIO_SOURCE/$STUDIO_APP/src/"
rsync -a --delete "$FRONTEND_DIR/biology-mm-extension/src/" "$STUDIO_SOURCE/$STUDIO_EXTENSION/src/"
for file in index.html package.json tsconfig.json vite.config.ts; do
    cp "$FRONTEND_DIR/biology-mm-studio/$file" "$STUDIO_SOURCE/$STUDIO_APP/$file"
done
for file in package.json tsconfig.json; do
    cp "$FRONTEND_DIR/biology-mm-extension/$file" "$STUDIO_SOURCE/$STUDIO_EXTENSION/$file"
done
cd "$STUDIO_SOURCE/$STUDIO_APP"

if [[ "$MODE" == --dev ]]; then
    ./node_modules/.bin/vite --host 127.0.0.1 &
    STUDIO_VITE_PID="$!"
    wait "$STUDIO_VITE_PID"
    exit
fi
if [[ "$MODE" == --verify ]]; then
    ./node_modules/.bin/tsc -b --pretty false
    ./node_modules/.bin/vitest run --config vite.config.ts
    exit
fi
./node_modules/.bin/vite build
mkdir -p "$FRONTEND_DIR/biology-mm-studio/dist"
rsync -a --delete dist/ "$FRONTEND_DIR/biology-mm-studio/dist/"
