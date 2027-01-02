#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
FFMPEG_DIR="${1:-$ROOT_DIR/ffmpeg-src}"

echo "1. Сборка libwha..."
"$ROOT_DIR/libwha/build.sh"

if command -v ffmpeg >/dev/null 2>&1; then
    SYS_VER=$(ffmpeg -version | head -n1 | grep -oE '[0-9]+\.[0-9]+(\.[0-9]+)?' | head -n1 || true)
else
    SYS_VER=""
fi

if [ ! -d "$FFMPEG_DIR" ] || [ ! -f "$FFMPEG_DIR/configure" ]; then
    echo "2. Скачивание исходников FFmpeg (системная версия: ${SYS_VER:-master})..."
    if [ -n "$SYS_VER" ] && git ls-remote --tags https://github.com/FFmpeg/FFmpeg.git "n$SYS_VER" | grep -q "n$SYS_VER"; then
        git clone --depth 1 --branch "n$SYS_VER" https://github.com/FFmpeg/FFmpeg.git "$FFMPEG_DIR"
    else
        echo "Тег n$SYS_VER не найден, клонируем актуальный master..."
        git clone --depth 1 https://github.com/FFmpeg/FFmpeg.git "$FFMPEG_DIR"
    fi
fi

echo "3. Копирование оберток кодека и мультиплексора WHA в $FFMPEG_DIR..."
cp "$SCRIPT_DIR/libavcodec/libwhaenc.c" "$FFMPEG_DIR/libavcodec/"
cp "$SCRIPT_DIR/libavcodec/libwhadec.c" "$FFMPEG_DIR/libavcodec/"
cp "$SCRIPT_DIR/libavformat/whadec.c"   "$FFMPEG_DIR/libavformat/"
cp "$SCRIPT_DIR/libavformat/whaenc.c"   "$FFMPEG_DIR/libavformat/"

echo "4. Применение патча регистрации FFmpeg..."
if command -v python3 >/dev/null 2>&1; then
    python3 "$SCRIPT_DIR/patch_ffmpeg.py" "$FFMPEG_DIR"
elif git -C "$FFMPEG_DIR" apply --check "$SCRIPT_DIR/ffmpeg-wha.patch" 2>/dev/null; then
    git -C "$FFMPEG_DIR" apply "$SCRIPT_DIR/ffmpeg-wha.patch"
else
    echo "ОШИБКА: не удалось применить патч (установите python3 или проверьте версию FFmpeg)." >&2
    git -C "$FFMPEG_DIR" apply --check "$SCRIPT_DIR/ffmpeg-wha.patch" || true
    exit 1
fi

PKG_DIR="$ROOT_DIR/libwha/build/install/lib/pkgconfig"

echo "5. Конфигурация и сборка FFmpeg..."
cd "$FFMPEG_DIR"

PKG_CONFIG_PATH="$PKG_DIR:${PKG_CONFIG_PATH:-}" ./configure \
    --prefix=/usr/local \
    --enable-shared \
    --enable-gpl \
    --enable-version3 \
    --enable-nonfree \
    --enable-libwha \
    --enable-lto \
    --extra-cflags="-march=native -mtune=native" \
    --extra-ldflags="-flto=auto" \
    --enable-libx264 \
    --enable-libopus

make -j"$(nproc)"

echo "6. Установка в систему (/usr/local)..."
sudo make install
sudo ldconfig

echo "Готово! Проверка поддержки WHA в системном ffmpeg:"
ffmpeg -codecs | grep -i wha || true
