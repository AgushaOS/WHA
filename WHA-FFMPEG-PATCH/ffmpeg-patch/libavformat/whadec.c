/*
 * WHA (Wavelet Hierarchical Audio) demuxer (container v30 / block v44 + WHATags)
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

#include <math.h>
#include <string.h>

#include "libavutil/avstring.h"
#include "libavutil/base64.h"
#include "libavutil/channel_layout.h"
#include "libavutil/dict.h"
#include "libavutil/intfloat.h"
#include "libavutil/intreadwrite.h"
#include "libavutil/mem.h"

#include "avformat.h"
#include "avio_internal.h"
#include "demux.h"
#include "flac_picture.h"
#include "internal.h"

#if defined(__has_include) && __has_include("libavformat/vorbis/comment.h")
#include "libavformat/vorbis/comment.h"
#define WHA_HAS_NEW_VORBIS_COMMENT 1
#else
#include "vorbiscomment.h"
#define WHA_HAS_NEW_VORBIS_COMMENT 0
#endif

#define WHA_HEADER_SIZE       32
#define WHA_CONTAINER_VERSION 30
#define WHA_BLOCK_VERSION     44
#define WHA_FLAG_HAS_METADATA 0x40
#define WHA_TAGS_HEADER_SIZE  12
#define WHA_TAGS_MAX_SIZE     (64u * 1024u * 1024u)

static const uint8_t WHA_TAGS_MAGIC[8] = {
    'W', 'H', 'A', 'T', 'a', 'g', 's', '\0'
};

typedef struct WhaDemuxContext {
    uint32_t block_count;
    uint32_t blocks_read;
    uint32_t total_frames;
    int64_t  cur_pts;
    int      long_hop;
    int      short_hop;
} WhaDemuxContext;

static int wha_probe(const AVProbeData *p)
{
    uint32_t sr;
    uint8_t ch;

    if (p->buf_size < WHA_HEADER_SIZE)
        return 0;
    if (AV_RL32(p->buf) != MKTAG('W', 'H', 'A', '1'))
        return 0;
    if (p->buf[4] != WHA_CONTAINER_VERSION || p->buf[27] != WHA_BLOCK_VERSION)
        return 0;

    sr = AV_RL32(p->buf + 14);
    ch = p->buf[18];
    if (sr == 0 || sr > 384000 || (ch != 1 && ch != 2))
        return 0;

    return AVPROBE_SCORE_MAX;
}

#if !WHA_HAS_NEW_VORBIS_COMMENT
/* Standalone VorbisComment + METADATA_BLOCK_PICTURE reader for FFmpeg <= 8.0 */
static void wha_vorbis_comment_read_compat(AVFormatContext *s, uint8_t *buf, uint32_t size)
{
    uint32_t pos = 0, vlen, count;

    if (size < 8)
        return;
    vlen = AV_RL32(buf + pos); pos += 4;
    if (vlen > size - pos || size - pos - vlen < 4)
        return;
    pos += vlen;

    count = AV_RL32(buf + pos); pos += 4;
    for (uint32_t i = 0; i < count && pos + 4 <= size; i++) {
        uint32_t elen = AV_RL32(buf + pos);
        char *entry, *eq;
        uint32_t klen, vslen;
        char backup;

        pos += 4;
        if (elen > size - pos)
            break;

        entry = (char *)(buf + pos);
        eq = memchr(entry, '=', elen);
        if (eq && eq > entry) {
            klen  = (uint32_t)(eq - entry);
            vslen = elen - klen - 1;
            if (vslen > 0) {
                char *val = eq + 1;
                entry[klen] = '\0';
                backup = val[vslen];
                val[vslen] = '\0';

                if (!av_strcasecmp(entry, "METADATA_BLOCK_PICTURE")) {
                    int dec_max = AV_BASE64_DECODE_SIZE(vslen);
                    uint8_t *pict = av_malloc((size_t)dec_max + AV_INPUT_BUFFER_PADDING_SIZE);
                    if (pict) {
                        int ret = av_base64_decode(pict, val, dec_max);
                        if (ret > 0)
                            ff_flac_parse_picture(s, &pict, ret, 0);
                        av_freep(&pict);
                    }
                } else {
                    if (av_dict_get(s->metadata, entry, NULL, 0))
                        av_dict_set(&s->metadata, entry, ";", AV_DICT_APPEND);
                    av_dict_set(&s->metadata, entry, val, AV_DICT_APPEND);
                }

                entry[klen] = '=';
                val[vslen]  = backup;
            }
        }
        pos += elen;
    }

    ff_metadata_conv(&s->metadata, NULL, ff_vorbiscomment_metadata_conv);
}
#endif

static int wha_read_metadata(AVFormatContext *s)
{
    uint8_t thdr[WHA_TAGS_HEADER_SIZE];
    uint32_t payload_size;
    uint8_t *buf;
    int ret;

    ret = ffio_read_size(s->pb, thdr, WHA_TAGS_HEADER_SIZE);
    if (ret < 0)
        return ret;

    if (memcmp(thdr, WHA_TAGS_MAGIC, 8) != 0) {
        av_log(s, AV_LOG_ERROR, "Invalid WHATags metadata magic\n");
        return AVERROR_INVALIDDATA;
    }

    payload_size = AV_RL32(thdr + 8);
    if (payload_size > WHA_TAGS_MAX_SIZE) {
        av_log(s, AV_LOG_ERROR, "WHATags metadata chunk too large (%u bytes)\n",
               payload_size);
        return AVERROR_INVALIDDATA;
    }

    if (payload_size == 0)
        return 0;

    /* ff_vorbis_comment_read requires a writable buffer with 1 byte trailing padding */
    buf = av_malloc((size_t)payload_size + 1);
    if (!buf)
        return AVERROR(ENOMEM);

    ret = ffio_read_size(s->pb, buf, (int)payload_size);
    if (ret < 0) {
        av_free(buf);
        return ret;
    }
    buf[payload_size] = 0;

#if WHA_HAS_NEW_VORBIS_COMMENT
    ff_vorbis_comment_read(s, &s->metadata, buf, (int)payload_size, 1);
#else
    wha_vorbis_comment_read_compat(s, buf, payload_size);
#endif
    av_free(buf);
    return 0;
}

static int wha_read_header(AVFormatContext *s)
{
    WhaDemuxContext *c = s->priv_data;
    AVStream *st;
    uint8_t *hdr;
    uint32_t sr, block_count, total_frames;
    uint8_t channels;
    float target_kbps, per_channel_kbps, overlap_factor;
    int has_metadata;
    int ret;

    st = avformat_new_stream(s, NULL);
    if (!st)
        return AVERROR(ENOMEM);

    ret = ff_alloc_extradata(st->codecpar, WHA_HEADER_SIZE);
    if (ret < 0)
        return ret;

    hdr = st->codecpar->extradata;
    ret = ffio_read_size(s->pb, hdr, WHA_HEADER_SIZE);
    if (ret < 0)
        return ret;

    if (AV_RL32(hdr) != MKTAG('W', 'H', 'A', '1')) {
        av_log(s, AV_LOG_ERROR, "Not a WHA container\n");
        return AVERROR_INVALIDDATA;
    }
    if (hdr[4] != WHA_CONTAINER_VERSION) {
        av_log(s, AV_LOG_ERROR, "Unsupported WHA container version %u (expected %u)\n",
               hdr[4], WHA_CONTAINER_VERSION);
        return AVERROR_PATCHWELCOME;
    }
    if (hdr[27] != WHA_BLOCK_VERSION) {
        av_log(s, AV_LOG_ERROR, "Unsupported WHA block format version %u (expected %u)\n",
               hdr[27], WHA_BLOCK_VERSION);
        return AVERROR_PATCHWELCOME;
    }

    has_metadata = (hdr[5] & WHA_FLAG_HAS_METADATA) != 0;
    hdr[5]      &= ~WHA_FLAG_HAS_METADATA;

    sr           = AV_RL32(hdr + 14);
    channels     = hdr[18];
    block_count  = AV_RL32(hdr + 19);
    target_kbps  = av_int2float(AV_RL32(hdr + 23));
    total_frames = AV_RL32(hdr + 28);

    if (sr == 0 || (channels != 1 && channels != 2)) {
        av_log(s, AV_LOG_ERROR, "Invalid WHA parameters: sr=%u, channels=%u\n",
               sr, channels);
        return AVERROR_INVALIDDATA;
    }

    st->codecpar->codec_type  = AVMEDIA_TYPE_AUDIO;
    st->codecpar->codec_id    = AV_CODEC_ID_WHA;
    st->codecpar->sample_rate = (int)sr;
    av_channel_layout_default(&st->codecpar->ch_layout, channels);
    if (target_kbps > 0.0f)
        st->codecpar->bit_rate = (int64_t)llroundf(target_kbps * 1000.0f);

    avpriv_set_pts_info(st, 64, 1, sr);
    st->start_time = 0;
    if (total_frames > 0)
        st->duration = total_frames;

    if (has_metadata) {
        ret = wha_read_metadata(s);
        if (ret < 0)
            return ret;
    }

    per_channel_kbps = target_kbps / (float)channels;
    overlap_factor   = (per_channel_kbps <= 0.0f) ? (2.0f / 3.0f) : 1.0f;

    c->block_count  = block_count;
    c->blocks_read  = 0;
    c->total_frames = total_frames;
    c->cur_pts      = 0;
    c->long_hop     = 2048 - (int)(96.0f * overlap_factor);
    c->short_hop    = 1024 - (int)(48.0f * overlap_factor);

    return 0;
}

static int wha_read_packet(AVFormatContext *s, AVPacket *pkt)
{
    WhaDemuxContext *c = s->priv_data;
    uint8_t hdr_buf[2];
    uint16_t len16;
    int use_long, block_len, hop, dur, ret;
    int64_t pos;

    if (c->block_count > 0 && c->blocks_read >= c->block_count)
        return AVERROR_EOF;

    pos = avio_tell(s->pb);
    ret = avio_read(s->pb, hdr_buf, 2);
    if (ret == AVERROR_EOF || ret == 0)
        return AVERROR_EOF;
    if (ret < 0)
        return ret;
    if (ret < 2)
        return AVERROR_INVALIDDATA;

    len16     = AV_RL16(hdr_buf);
    use_long  = (len16 & 0x8000) == 0;
    block_len = len16 & 0x3FFF;

    if (block_len == 0 || block_len >= 0x4000) {
        av_log(s, AV_LOG_ERROR, "Invalid WHA block length %d\n", block_len);
        return AVERROR_INVALIDDATA;
    }

    ret = av_new_packet(pkt, 2 + block_len);
    if (ret < 0)
        return ret;

    pkt->data[0] = hdr_buf[0];
    pkt->data[1] = hdr_buf[1];
    ret = ffio_read_size(s->pb, pkt->data + 2, block_len);
    if (ret < 0) {
        av_packet_unref(pkt);
        return ret;
    }

    hop = use_long ? c->long_hop : c->short_hop;
    dur = hop;
    if (c->total_frames > 0 && c->cur_pts < (int64_t)c->total_frames &&
        c->cur_pts + dur > (int64_t)c->total_frames) {
        dur = (int)((int64_t)c->total_frames - c->cur_pts);
    }

    if (c->total_frames > 0) {
        int block_size = use_long ? 2048 : 1024;
        int is_last = (c->cur_pts + hop >= (int64_t)c->total_frames) ||
                      (c->block_count > 0 && c->blocks_read + 1 == c->block_count);
        if (is_last && dur > 0 && block_size > dur) {
            uint8_t *sd = av_packet_new_side_data(pkt, AV_PKT_DATA_SKIP_SAMPLES, 10);
            if (!sd) {
                av_packet_unref(pkt);
                return AVERROR(ENOMEM);
            }
            AV_WL32(sd,     0);
            AV_WL32(sd + 4, (uint32_t)(block_size - dur));
            sd[8] = 0;
            sd[9] = 0;
        }
    }

    pkt->stream_index = 0;
    pkt->pos          = pos;
    pkt->pts          = c->cur_pts;
    pkt->dts          = c->cur_pts;
    pkt->duration     = dur;
    if (c->blocks_read == 0)
        pkt->flags   |= AV_PKT_FLAG_KEY;

    c->cur_pts += hop;
    c->blocks_read++;

    return 0;
}

const FFInputFormat ff_wha_demuxer = {
    .p.name         = "wha",
    .p.long_name    = NULL_IF_CONFIG_SMALL("WHA (Wavelet Hierarchical Audio)"),
    .p.extensions   = "wha",
    .priv_data_size = sizeof(WhaDemuxContext),
    .read_probe     = wha_probe,
    .read_header    = wha_read_header,
    .read_packet    = wha_read_packet,
};
