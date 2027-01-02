#!/usr/bin/env bash
set -euo pipefail

# Cross-compile self-contained Windows x86_64 VLC 3.x plugin (libwha_plugin.dll).
#
# Modes:
#   1. Direct MinGW-w64 build if x86_64-w64-mingw32-g++ is installed locally
#      (or inside MSYS2/MinGW64 on Windows with CC=gcc CXX=g++ DLLTOOL=dlltool).
#   2. Automatic Docker build using vlc-plugin/Dockerfile.win64 if mingw-w64 is
#      not installed on the host.
#
# Optional environment variables:
#   WHA_WIN_ARCH    Target x86_64 microarchitecture (default: x86-64-v3 = AVX2+FMA;
#                   use x86-64-v4 for AVX-512F builds).
#   VLC_INCLUDE_DIR Path to VLC 3.x plugin headers (default: /usr/include/vlc/plugins).
#   VLC_SDK_LIB     Optional path to official VLC win64 libvlccore.lib / libvlccore.dll.a.
#   OUT_DIR         Output directory (default: vlc-plugin/dist-win64).
#   USE_DOCKER      Force Docker build when set to 1.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "$SCRIPT_DIR/../decoder" ]]; then
    ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
else
    ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
fi
if [[ -d "$ROOT_DIR/libwha/src" ]]; then
    LIBWHA_DIR="$ROOT_DIR/libwha"
else
    LIBWHA_DIR="$ROOT_DIR/WHA-FFMPEG-PATCH/libwha"
fi
REL_PLUGIN_DIR="${SCRIPT_DIR#"$ROOT_DIR"/}"

WHA_WIN_ARCH="${WHA_WIN_ARCH:-x86-64-v3}"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/dist-win64}"
DOCKER_IMAGE="${DOCKER_IMAGE:-wha-vlc-win64-builder:bookworm}"

if [[ "${USE_DOCKER:-0}" == "1" ]] || { ! command -v x86_64-w64-mingw32-g++ >/dev/null 2>&1 && [[ "${MSYSTEM:-}" != MINGW64* && "${MSYSTEM:-}" != UCRT64* ]]; }; then
    if ! command -v docker >/dev/null 2>&1; then
        echo "ERROR: Neither x86_64-w64-mingw32-g++ nor docker found." >&2
        echo "Install mingw-w64 (or Docker) and re-run." >&2
        exit 1
    fi

    if ! docker image inspect "$DOCKER_IMAGE" >/dev/null 2>&1; then
        echo "Building Docker cross-compile image ($DOCKER_IMAGE)..."
        docker build -t "$DOCKER_IMAGE" -f "$SCRIPT_DIR/Dockerfile.win64" "$SCRIPT_DIR"
    fi

    echo "Cross-compiling libwha_plugin.dll in Docker (arch=$WHA_WIN_ARCH)..."
    docker run --rm \
        -u "$(id -u):$(id -g)" \
        -v "$ROOT_DIR:/src" \
        -e WHA_WIN_ARCH="$WHA_WIN_ARCH" \
        -e OUT_DIR="/src/$REL_PLUGIN_DIR/dist-win64" \
        -e VLC_INCLUDE_DIR="/usr/include/vlc/plugins" \
        "$DOCKER_IMAGE" \
        bash "/src/$REL_PLUGIN_DIR/build_win64.sh"
    exit 0
fi

# Detect native MSYS2/MinGW64 vs Linux MinGW-w64 cross-toolchain
if command -v x86_64-w64-mingw32-g++ >/dev/null 2>&1; then
    WIN_CC="${WIN_CC:-x86_64-w64-mingw32-gcc}"
    WIN_CXX="${WIN_CXX:-x86_64-w64-mingw32-g++}"
    WIN_DLLTOOL="${WIN_DLLTOOL:-x86_64-w64-mingw32-dlltool}"
    WIN_STRIP="${WIN_STRIP:-x86_64-w64-mingw32-strip}"
    WIN_OBJDUMP="${WIN_OBJDUMP:-x86_64-w64-mingw32-objdump}"
else
    WIN_CC="${WIN_CC:-gcc}"
    WIN_CXX="${WIN_CXX:-g++}"
    WIN_DLLTOOL="${WIN_DLLTOOL:-dlltool}"
    WIN_STRIP="${WIN_STRIP:-strip}"
    WIN_OBJDUMP="${WIN_OBJDUMP:-objdump}"
fi

VLC_INCLUDE_DIR="${VLC_INCLUDE_DIR:-/usr/include/vlc/plugins}"
if [[ ! -f "$VLC_INCLUDE_DIR/vlc_plugin.h" ]]; then
    echo "ERROR: vlc_plugin.h not found in VLC_INCLUDE_DIR=$VLC_INCLUDE_DIR" >&2
    exit 1
fi

BUILD_TMP="$OUT_DIR/obj"
mkdir -p "$BUILD_TMP"

echo "1. Generating libvlccore import library..."
if [[ -n "${VLC_SDK_LIB:-}" && -f "${VLC_SDK_LIB:-}" ]]; then
    VLCCORE_IMPORT="$VLC_SDK_LIB"
else
    VLCCORE_IMPORT="$BUILD_TMP/libvlccore.dll.a"
    "$WIN_DLLTOOL" -d "$SCRIPT_DIR/libvlccore.def" -l "$VLCCORE_IMPORT" -D libvlccore.dll
fi

echo "2. Compiling libwha decoder for Win64 ($WHA_WIN_ARCH, FFTW-free)..."
"$WIN_CXX" -std=c++23 -Ofast -march="$WHA_WIN_ARCH" -funroll-loops \
    -fno-trapping-math -fno-math-errno -DNDEBUG \
    -DWHA_NO_FFTW -DWHA_STATIC \
    -I"$LIBWHA_DIR/include" \
    -I"$ROOT_DIR/decoder" \
    -c "$LIBWHA_DIR/src/wha_decoder.cpp" \
    -o "$BUILD_TMP/wha_decoder.obj"

echo "3. Compiling VLC 3.0 plugin glue (wha_vlc.c)..."
"$WIN_CC" -O3 -std=gnu11 -Wall -Wextra -Wno-unused-parameter \
    -D__PLUGIN__ -DWHA_STATIC -D_FILE_OFFSET_BITS=64 \
    -I"$VLC_INCLUDE_DIR" \
    -I"$LIBWHA_DIR/include" \
    -c "$SCRIPT_DIR/wha_vlc.c" \
    -o "$BUILD_TMP/wha_vlc.obj"

echo "4. Linking self-contained libwha_plugin.dll..."
"$WIN_CXX" -shared \
    -o "$OUT_DIR/libwha_plugin.dll" \
    "$BUILD_TMP/wha_vlc.obj" \
    "$BUILD_TMP/wha_decoder.obj" \
    "$VLCCORE_IMPORT" \
    -static-libgcc -static-libstdc++ \
    -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic \
    -lm -Wl,--no-undefined

"$WIN_STRIP" --strip-unneeded "$OUT_DIR/libwha_plugin.dll"
rm -rf "$BUILD_TMP"

echo ""
echo "Built: $OUT_DIR/libwha_plugin.dll"
ls -lh "$OUT_DIR/libwha_plugin.dll"
if command -v "$WIN_OBJDUMP" >/dev/null 2>&1; then
    echo ""
    echo "DLL imports:"
    "$WIN_OBJDUMP" -p "$OUT_DIR/libwha_plugin.dll" | grep "DLL Name:" || true
    echo ""
    echo "DLL exports:"
    "$WIN_OBJDUMP" -p "$OUT_DIR/libwha_plugin.dll" | awk '/\[Ordinal\/Name Pointer\] Table/,/^$/' || true
fi
