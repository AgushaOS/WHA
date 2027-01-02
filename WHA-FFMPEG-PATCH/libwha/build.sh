#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "$SCRIPT_DIR/../coder" && -d "$SCRIPT_DIR/../decoder" ]]; then
    ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
else
    ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
fi
BUILD_DIR="${BUILD_DIR:-$SCRIPT_DIR/build}"
PREFIX="${PREFIX:-$BUILD_DIR/install}"

mkdir -p "$BUILD_DIR" "$PREFIX/include" "$PREFIX/lib/pkgconfig"

# Exact performance flags preserved from setup.sh.
# Static archive objects omit LTO bytecode so that FFmpeg's LTO linker (-O3)
# cannot downgrade WHA's -Ofast / -funroll-loops codegen; each TU already
# contains the entire encoder or decoder with hidden visibility.
WHA_BASE_CXXFLAGS=(
    -std=c++23
    -Ofast
    -march=native
    -mtune=native
    -mavx2 -mfma
    -funroll-loops
    -fomit-frame-pointer
    -fno-semantic-interposition
    -fno-plt
    -fvisibility=hidden
    -fPIC
    -DNDEBUG
    -I/usr/local/include
)

echo "Compiling wha_encoder.cpp (static)..."
g++ -c "$SCRIPT_DIR/src/wha_encoder.cpp" \
    -o "$BUILD_DIR/wha_encoder.o" \
    "${WHA_BASE_CXXFLAGS[@]}" \
    -I"$SCRIPT_DIR/include" \
    -I"$ROOT_DIR/coder"

echo "Compiling wha_decoder.cpp (static)..."
g++ -c "$SCRIPT_DIR/src/wha_decoder.cpp" \
    -o "$BUILD_DIR/wha_decoder.o" \
    "${WHA_BASE_CXXFLAGS[@]}" \
    -I"$SCRIPT_DIR/include" \
    -I"$ROOT_DIR/decoder"

echo "Archiving libwha.a..."
rm -f "$PREFIX/lib/libwha.a" "$PREFIX/lib/libwha.so"
ar rcs "$PREFIX/lib/libwha.a" "$BUILD_DIR/wha_encoder.o" "$BUILD_DIR/wha_decoder.o"

echo "Building libwha.so (with -flto=auto)..."
g++ -c "$SCRIPT_DIR/src/wha_encoder.cpp" \
    -o "$BUILD_DIR/wha_encoder_lto.o" \
    "${WHA_BASE_CXXFLAGS[@]}" -flto=auto \
    -I"$SCRIPT_DIR/include" \
    -I"$ROOT_DIR/coder"
g++ -c "$SCRIPT_DIR/src/wha_decoder.cpp" \
    -o "$BUILD_DIR/wha_decoder_lto.o" \
    "${WHA_BASE_CXXFLAGS[@]}" -flto=auto \
    -I"$SCRIPT_DIR/include" \
    -I"$ROOT_DIR/decoder"
g++ -shared \
    "${WHA_BASE_CXXFLAGS[@]}" -flto=auto \
    -o "$BUILD_DIR/libwha.so" \
    "$BUILD_DIR/wha_encoder_lto.o" "$BUILD_DIR/wha_decoder_lto.o" \
    -L/usr/local/lib -lfftw3f -lm

cp "$SCRIPT_DIR/include/wha.h" "$PREFIX/include/wha.h"

cat > "$PREFIX/lib/pkgconfig/wha.pc" <<EOF
prefix=$PREFIX
exec_prefix=\${prefix}
libdir=\${exec_prefix}/lib
includedir=\${prefix}/include

Name: wha
Description: Wavelet Hierarchical Audio (WHA) codec library
Version: 4.0.0
Libs: -L\${libdir} -lwha -L/usr/local/lib -lfftw3f -lstdc++ -lm -lpthread
Cflags: -I\${includedir}
EOF

echo "libwha built successfully in $PREFIX"
ls -lh "$PREFIX/lib/libwha.a" "$BUILD_DIR/libwha.so" "$PREFIX/lib/pkgconfig/wha.pc"
