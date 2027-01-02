#!/usr/bin/env python3
"""
Idempotent, FFmpeg-version-agnostic patcher for registering WHA (libwha)
in an FFmpeg source tree (works across FFmpeg 7.x, 8.x, 9.x, and master).
"""

import os
import re
import sys


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def write_text(path: str, content: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def insert_after_once(text: str, needle: str, insertion: str, marker: str, label: str) -> str:
    if marker in text:
        return text
    idx = text.find(needle)
    if idx < 0:
        raise RuntimeError(f"Anchor not found for {label}: {needle!r}")
    pos = idx + len(needle)
    return text[:pos] + insertion + text[pos:]


def insert_before_once(text: str, needle: str, insertion: str, marker: str, label: str) -> str:
    if marker in text:
        return text
    idx = text.find(needle)
    if idx < 0:
        raise RuntimeError(f"Anchor not found for {label}: {needle!r}")
    return text[:idx] + insertion + text[idx:]


def patch_configure(root: str) -> None:
    p = os.path.join(root, "configure")
    s = read_text(p)

    s = insert_after_once(
        s,
        "  --enable-libwebp         enable WebP encoding via libwebp [no]\n",
        "  --enable-libwha          enable WHA (Wavelet Hierarchical Audio) de/encoding via libwha [no]\n",
        "--enable-libwha",
        "configure help",
    )
    s = insert_after_once(
        s,
        "    libwebp\n",
        "    libwha\n",
        "\n    libwha\n",
        "configure EXTERNAL_LIBRARY_LIST",
    )
    s = insert_after_once(
        s,
        'libwebp_anim_encoder_deps="libwebp"\n',
        'libwha_decoder_deps="libwha"\nlibwha_encoder_deps="libwha"\n',
        'libwha_encoder_deps="libwha"',
        "configure deps",
    )
    s = insert_before_once(
        s,
        "enabled libx264",
        "enabled libwha            && require_pkg_config libwha wha wha.h wha_encoder_create\n",
        "enabled libwha",
        "configure require_pkg_config",
    )
    write_text(p, s)


def patch_libavcodec(root: str) -> None:
    # 1. libavcodec/Makefile
    p = os.path.join(root, "libavcodec/Makefile")
    s = read_text(p)
    s = insert_after_once(
        s,
        "OBJS-$(CONFIG_LIBWEBP_ANIM_ENCODER)       += libwebpenc_common.o libwebpenc_animencoder.o\n",
        "OBJS-$(CONFIG_LIBWHA_DECODER)             += libwhadec.o\n"
        "OBJS-$(CONFIG_LIBWHA_ENCODER)             += libwhaenc.o\n",
        "CONFIG_LIBWHA_ENCODER",
        "libavcodec/Makefile",
    )
    write_text(p, s)

    # 2. libavcodec/allcodecs.c
    p = os.path.join(root, "libavcodec/allcodecs.c")
    s = read_text(p)
    s = insert_after_once(
        s,
        "extern const FFCodec ff_libwebp_encoder;\n",
        "extern const FFCodec ff_libwha_encoder;\n"
        "extern const FFCodec ff_libwha_decoder;\n",
        "ff_libwha_encoder",
        "libavcodec/allcodecs.c",
    )
    write_text(p, s)

    # 3. libavcodec/codec_id.h (insert right before subtitle block — works on any FFmpeg version!)
    p = os.path.join(root, "libavcodec/codec_id.h")
    s = read_text(p)
    s = insert_before_once(
        s,
        "\n    /* subtitle codecs */",
        "    AV_CODEC_ID_WHA,\n",
        "AV_CODEC_ID_WHA",
        "libavcodec/codec_id.h",
    )
    write_text(p, s)

    # 4. libavcodec/codec_desc.c (insert right before subtitle codecs section)
    p = os.path.join(root, "libavcodec/codec_desc.c")
    s = read_text(p)
    s = insert_before_once(
        s,
        "\n    /* subtitle codecs */",
        "    {\n"
        "        .id        = AV_CODEC_ID_WHA,\n"
        "        .type      = AVMEDIA_TYPE_AUDIO,\n"
        '        .name      = "wha",\n'
        '        .long_name = NULL_IF_CONFIG_SMALL("WHA (Wavelet Hierarchical Audio)"),\n'
        "        .props     = AV_CODEC_PROP_LOSSY,\n"
        "    },\n",
        "AV_CODEC_ID_WHA",
        "libavcodec/codec_desc.c",
    )
    write_text(p, s)


def patch_libavformat(root: str) -> None:
    has_new_vc = os.path.isfile(os.path.join(root, "libavformat/vorbis/comment.h"))
    if has_new_vc:
        wha_make_block = (
            "OBJS-$(CONFIG_WHA_DEMUXER)               += whadec.o flac_picture.o \\\n"
            "                                            vorbis/comment/reader.o \\\n"
            "                                            vorbis/comment/writer.o\n"
            "OBJS-$(CONFIG_WHA_MUXER)                 += whaenc.o vorbis/comment/writer.o\n"
        )
    else:
        wha_make_block = (
            "OBJS-$(CONFIG_WHA_DEMUXER)               += whadec.o flac_picture.o vorbiscomment.o\n"
            "OBJS-$(CONFIG_WHA_MUXER)                 += whaenc.o vorbiscomment.o\n"
        )

    # 1. libavformat/Makefile (upgrade existing older WHA lines if present!)
    p = os.path.join(root, "libavformat/Makefile")
    s = read_text(p)
    old_pat = re.compile(
        r"OBJS-\$\(CONFIG_WHA_DEMUXER\)[^\n]*(?:\\\n[^\n]*)*\n"
        r"OBJS-\$\(CONFIG_WHA_MUXER\)[^\n]*(?:\\\n[^\n]*)*\n"
    )
    if old_pat.search(s):
        s = old_pat.sub(wha_make_block, s, count=1)
    else:
        s = insert_before_once(
            s,
            "OBJS-$(CONFIG_WV_DEMUXER)",
            wha_make_block,
            "CONFIG_WHA_DEMUXER",
            "libavformat/Makefile",
        )
    write_text(p, s)

    # 2. libavformat/allformats.c
    p = os.path.join(root, "libavformat/allformats.c")
    s = read_text(p)
    s = insert_before_once(
        s,
        "extern const FFInputFormat  ff_wv_demuxer;",
        "extern const FFInputFormat  ff_wha_demuxer;\n"
        "extern const FFOutputFormat ff_wha_muxer;\n",
        "ff_wha_demuxer",
        "libavformat/allformats.c",
    )
    write_text(p, s)

    # 3. libavformat/matroska.c
    p = os.path.join(root, "libavformat/matroska.c")
    s = read_text(p)
    s = insert_after_once(
        s,
        '    {"A_WAVPACK4"       , AV_CODEC_ID_WAVPACK},\n',
        '    {"A_WHA"            , AV_CODEC_ID_WHA},\n',
        '"A_WHA"',
        "libavformat/matroska.c",
    )
    write_text(p, s)

    # 4. libavformat/nut.c
    p = os.path.join(root, "libavformat/nut.c")
    s = read_text(p)
    s = insert_after_once(
        s,
        "    { AV_CODEC_ID_WAVPACK,          MKTAG('w', 'v', 'p', 'k') },\n",
        "    { AV_CODEC_ID_WHA,              MKTAG('W', 'H', 'A', '1') },\n",
        "AV_CODEC_ID_WHA",
        "libavformat/nut.c",
    )
    write_text(p, s)

    # 5. libavformat/wavenc.c (default WAV/W64 output -> PCM_F32LE)
    p = os.path.join(root, "libavformat/wavenc.c")
    s = read_text(p)
    s = s.replace(
        "    .p.audio_codec     = AV_CODEC_ID_PCM_S16LE,\n",
        "    .p.audio_codec     = AV_CODEC_ID_PCM_F32LE,\n",
    )
    write_text(p, s)


def patch_fftools(root: str) -> None:
    p = os.path.join(root, "fftools/ffmpeg_mux_init.c")
    if not os.path.isfile(p):
        return
    s = read_text(p)
    if "qcr == MKTAG('A', 'P', 'I', 'C') && opt_match_per_type_str(&o->codec_names, 'v')" in s:
        return

    old_block = (
        "    /* video: highest resolution */\n"
        "    if (av_guess_codec(oc->oformat, NULL, oc->url, NULL, AVMEDIA_TYPE_VIDEO) == AV_CODEC_ID_NONE)\n"
        "        return 0;\n"
        "\n"
        "    qcr = avformat_query_codec(oc->oformat, oc->oformat->video_codec, 0);\n"
    )
    new_block = (
        "    /* video: highest resolution */\n"
        "    qcr = avformat_query_codec(oc->oformat, oc->oformat->video_codec, 0);\n"
        "    if (av_guess_codec(oc->oformat, NULL, oc->url, NULL, AVMEDIA_TYPE_VIDEO) == AV_CODEC_ID_NONE &&\n"
        "        !(qcr == MKTAG('A', 'P', 'I', 'C') && opt_match_per_type_str(&o->codec_names, 'v')))\n"
        "        return 0;\n"
    )
    if old_block in s:
        s = s.replace(old_block, new_block, 1)
        write_text(p, s)
    else:
        print("Warning: map_auto_video anchor not found in fftools/ffmpeg_mux_init.c (skipping -c:v APIC hook)", file=sys.stderr)


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <ffmpeg-src-dir>", file=sys.stderr)
        return 2
    root = sys.argv[1]
    patch_configure(root)
    patch_libavcodec(root)
    patch_libavformat(root)
    patch_fftools(root)
    vc_mode = "vorbis/comment (FFmpeg 8.1+/9.x)" if os.path.isfile(
        os.path.join(root, "libavformat/vorbis/comment.h")
    ) else "vorbiscomment (FFmpeg <=8.0)"
    print(f"Successfully patched FFmpeg tree at {root} ({vc_mode}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
