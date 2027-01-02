CC      ?= gcc
CXX     ?= g++
PKG_CONFIG ?= pkg-config

VLC_CFLAGS := $(shell $(PKG_CONFIG) --cflags vlc-plugin)
VLC_LIBS   := $(shell $(PKG_CONFIG) --libs vlc-plugin)
VLC_PLUGIN_DIR := $(shell $(PKG_CONFIG) --variable=pluginsdir vlc-plugin 2>/dev/null || echo /usr/lib/vlc/plugins)

LIBWHA_DIR := $(if $(wildcard ../libwha/build.sh),../libwha,../../WHA-FFMPEG-PATCH/libwha)
LIBWHA_INC := $(LIBWHA_DIR)/build/install/include
LIBWHA_LIB := $(LIBWHA_DIR)/build/install/lib/libwha.a

CFLAGS  += -O3 -fPIC -Wall -Wextra -Wno-unused-parameter -std=gnu11 $(VLC_CFLAGS) -I$(LIBWHA_INC)
LDFLAGS += -shared -Wl,--as-needed -Wl,-z,defs

TARGET := libwha_plugin.so

.PHONY: all clean install install-user libwha

all: $(TARGET)

libwha:
	$(LIBWHA_DIR)/build.sh

$(LIBWHA_LIB):
	$(LIBWHA_DIR)/build.sh

$(TARGET): wha_vlc.c $(LIBWHA_LIB)
	$(CC) $(CFLAGS) -c wha_vlc.c -o wha_vlc.o
	$(CXX) $(LDFLAGS) -o $(TARGET) wha_vlc.o $(LIBWHA_LIB) $(VLC_LIBS) -lfftw3f -lm -lpthread
	@ls -lh $(TARGET)

install: $(TARGET)
	install -d "$(DESTDIR)$(VLC_PLUGIN_DIR)/codec"
	install -m 755 $(TARGET) "$(DESTDIR)$(VLC_PLUGIN_DIR)/codec/$(TARGET)"
	@if command -v vlc-cache-gen >/dev/null 2>&1; then \
		vlc-cache-gen "$(DESTDIR)$(VLC_PLUGIN_DIR)" || true; \
	fi

install-user: $(TARGET)
	install -d "$(HOME)/.local/lib/vlc/plugins/codec"
	install -m 755 $(TARGET) "$(HOME)/.local/lib/vlc/plugins/codec/$(TARGET)"
	@echo "Installed to $(HOME)/.local/lib/vlc/plugins/codec/$(TARGET)"
	@echo "Run VLC with: VLC_PLUGIN_PATH=$(HOME)/.local/lib/vlc/plugins vlc track.wha"

clean:
	rm -f wha_vlc.o $(TARGET)
