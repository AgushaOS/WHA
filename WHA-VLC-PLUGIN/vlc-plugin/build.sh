#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -x "$SCRIPT_DIR/../libwha/build.sh" ]]; then
    LIBWHA_DIR="$(cd "$SCRIPT_DIR/../libwha" && pwd)"
else
    LIBWHA_DIR="$(cd "$SCRIPT_DIR/../../WHA-FFMPEG-PATCH/libwha" && pwd)"
fi

echo "1. Building libwha..."
"$LIBWHA_DIR/build.sh"

echo "2. Building VLC 3.0 WHA plugin (libwha_plugin.so)..."
make -C "$SCRIPT_DIR" clean all

echo ""
echo "Built: $SCRIPT_DIR/libwha_plugin.so"
echo "Install system-wide: sudo make -C \"$SCRIPT_DIR\" install"
echo "Or install for user: make -C \"$SCRIPT_DIR\" install-user"
echo "Play .wha directly:  VLC_PLUGIN_PATH=\"$SCRIPT_DIR\" vlc track.wha"
