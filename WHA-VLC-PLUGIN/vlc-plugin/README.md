# WHA Plugin for VLC 3.x (Linux & Windows) (Later will be translated to English)

Нативный плагин для VLC Media Player 3.x (`libwha_plugin.so` для Linux / `libwha_plugin.dll` для Windows 64-bit), добавляющий прямое воспроизведение `.wha` файлов и WHA-дорожек без конвертации:

- **Demuxer (`wha`)** — парсер контейнера WHA1 (v30 / block v44 + блок метаданных `WHATags` в стиле OpusTags/VorbisComment с поддержкой тегов и встроенных обложек `METADATA_BLOCK_PICTURE`), точные таймкоды, длительность и корректная перемотка с preroll от блока 0.
- **Audio Decoder (`wha`)** — декодер `VLC_CODEC_WHA` (`WHA1`) напрямую в `VLC_CODEC_FL32` (interleaved float32 PCM) на базе статически влинкованной `libwha` (встроенный AVX2/AVX-512 FFT2048 + DirectOLA, **без зависимости от FFTW** в Windows-сборке).

---

## Windows (64-bit VLC 3.x)

### Требования на целевом ПК
- **VLC Media Player 3.x (64-bit)** (`C:\Program Files\VideoLAN\VLC\`).
- Процессор x86-64 с поддержкой **AVX2 + FMA** (Intel Haswell 2013+ / AMD Ryzen 2017+).
- Плагин **полностью самодостаточен**: `libwha`, `libstdc++`, `libgcc`, `libwinpthread` слинкованы статически, FFTW не требуется. Единственные внешние DLL — `libvlccore.dll` (из VLC) и системные `KERNEL32.dll` / `msvcrt.dll`.

### Установка `libwha_plugin.dll`
1. Скопируйте `libwha_plugin.dll` в папку плагинов VLC:
   ```text
   C:\Program Files\VideoLAN\VLC\plugins\codec\libwha_plugin.dll
   ```
   *(для portable-версии VLC — `<папка VLC>\plugins\codec\libwha_plugin.dll`)*
2. Обновите кеш плагинов VLC (от имени администратора, если VLC установлен в `Program Files`):
   ```cmd
   "C:\Program Files\VideoLAN\VLC\vlc-cache-gen.exe" "C:\Program Files\VideoLAN\VLC\plugins"
   ```
   *(или просто перезапустите VLC с параметром `--reset-plugins-cache` один раз).*
3. Откройте `.wha` файл в VLC (перетаскиванием в окно или через *Медиа → Открыть файл → Все файлы*).

### Сборка `libwha_plugin.dll` из исходников (на Linux через MinGW-w64 / Docker)

```bash
./vlc-plugin/build_win64.sh
```

Скрипт использует локальный `x86_64-w64-mingw32-g++`, а если его нет — автоматически собирает в Docker-контейнере (`vlc-plugin/Dockerfile.win64`) и кладёт готовый файл в `vlc-plugin/dist-win64/libwha_plugin.dll`.

Для сборки под процессоры с AVX-512 (Zen 4/5, Intel 11th+):
```bash
WHA_WIN_ARCH=x86-64-v4 ./vlc-plugin/build_win64.sh
```

---

## Linux (VLC 3.x)

### Требования
- `libvlccore` и заголовки разработчика VLC (`vlc-plugin.pc`, пакет `vlc` / `libvlccore-dev`).
- `g++` (C++23), `gcc`, `libfftw3f`.

### Сборка

```bash
./vlc-plugin/build.sh
```

Скрипт соберёт `libwha/build/install/lib/libwha.a` и `vlc-plugin/libwha_plugin.so`.

### Установка и запуск

Системная установка:
```bash
sudo make -C vlc-plugin install
vlc track.wha
```

Пользовательская установка (без `sudo`):
```bash
make -C vlc-plugin install-user
VLC_PLUGIN_PATH="$HOME/.local/lib/vlc/plugins" vlc track.wha
```

---

## Настройки декодера

- `--wha-sbr-w0 <float>` — переопределение веса формы SBR W0 (`0` = из контейнера)
- `--wha-sbr-w1 <float>` — переопределение веса формы SBR W1 (`0` = из контейнера)
