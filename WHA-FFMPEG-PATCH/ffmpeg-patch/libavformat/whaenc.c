/*
 * WHA (Wavelet Hierarchical Audio) muxer (container v30 / block v44)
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

#include <limits.h>

#include "libavutil/attributes.h"
#include "libavutil/intfloat.h"
#include "libavutil/intreadwrite.h"
#include "libavutil/rational.h"

#include "avformat.h"
#include "internal.h"
#include "mux.h"

#define WHA_HEADER_SIZE 32

typedef struct WhaMuxContext {
    uint32_t block_count;
    uint64_t total_frames;
    uint64_t sum_hops;
    int      long_hop;
    int      short_hop;
    int      long_ro;
    int      short_ro;
    int      last_ro;
    uint32_t last_discard_padding;
} WhaMuxContext;

static int wha_write_header(AVFormatContext *s)
{
    WhaMuxContext *c = s->priv_data;
    AVStream *st = s->streams[0];
    AVCodecParameters *par = st->codecpar;
    float target_kbps, overlap_factor;
    uint8_t channels;

    if (par->extradata_size < WHA_HEADER_SIZE ||
        AV_RL32(par->extradata) != MKTAG('W', 'H', 'A', '1')) {
        av_log(s, AV_LOG_ERROR, "Missing or invalid WHA1 extradata header\n");
        return AVERROR(EINVAL);
    }

    avpriv_set_pts_info(st, 64, 1, par->sample_rate);
    avio_write(s->pb, par->extradata, WHA_HEADER_SIZE);

    channels       = par->extradata[18];
    target_kbps    = av_int2float(AV_RL32(par->extradata + 23));
    overlap_factor = (channels > 0 && target_kbps / (float)channels <= 0.0f)
                     ? (2.0f / 3.0f) : 1.0f;

    c->block_count          = 0;
    c->total_frames         = 0;
    c->sum_hops             = 0;
    c->long_ro              = (int)(96.0f * overlap_factor);
    c->short_ro             = (int)(48.0f * overlap_factor);
    c->long_hop             = 2048 - c->long_ro;
    c->short_hop            = 1024 - c->short_ro;
    c->last_ro              = 0;
    c->last_discard_padding = 0;
    return 0;
}

static int wha_write_packet(AVFormatContext *s, AVPacket *pkt)
{
    WhaMuxContext *c = s->priv_data;
    AVStream *st = s->streams[0];
    uint16_t len16;
    int use_long, block_len;
    size_t sd_size = 0;
    const uint8_t *sd;

    if (pkt->size < 2) {
        av_log(s, AV_LOG_ERROR, "Invalid WHA packet (size %d)\n", pkt->size);
        return AVERROR(EINVAL);
    }

    len16     = AV_RL16(pkt->data);
    use_long  = (len16 & 0x8000) == 0;
    block_len = len16 & 0x3FFF;
    if (block_len == 0 || pkt->size != 2 + block_len) {
        av_log(s, AV_LOG_ERROR, "WHA packet length mismatch (header=%d, size=%d)\n",
               block_len, pkt->size);
        return AVERROR(EINVAL);
    }

    avio_write(s->pb, pkt->data, pkt->size);
    c->block_count++;
    c->sum_hops += (uint64_t)(use_long ? c->long_hop : c->short_hop);
    c->last_ro   = use_long ? c->long_ro : c->short_ro;

    sd = av_packet_get_side_data(pkt, AV_PKT_DATA_SKIP_SAMPLES, &sd_size);
    c->last_discard_padding = (sd && sd_size >= 8) ? AV_RL32(sd + 4) : 0;

    if (pkt->duration > 0) {
        if (st->time_base.num == 1 && st->time_base.den == st->codecpar->sample_rate) {
            c->total_frames += (uint64_t)pkt->duration;
        } else {
            c->total_frames += (uint64_t)av_rescale_q(
                pkt->duration, st->time_base,
                (AVRational){ 1, st->codecpar->sample_rate });
        }
    }
    return 0;
}

static av_cold int wha_write_trailer(AVFormatContext *s)
{
    WhaMuxContext *c = s->priv_data;

    if (s->pb->seekable & AVIO_SEEKABLE_NORMAL) {
        uint64_t frames = c->total_frames;
        if (frames == 0 && c->sum_hops > 0) {
            uint64_t raw_total = c->sum_hops + (uint64_t)c->last_ro;
            frames = (c->last_discard_padding > 0 && raw_total > c->last_discard_padding)
                     ? (raw_total - c->last_discard_padding) : raw_total;
        }
        int64_t pos = avio_tell(s->pb);
        avio_seek(s->pb, 19, SEEK_SET);
        avio_wl32(s->pb, c->block_count);
        avio_seek(s->pb, 28, SEEK_SET);
        avio_wl32(s->pb, (uint32_t)FFMIN(frames, (uint64_t)UINT32_MAX));
        avio_seek(s->pb, pos, SEEK_SET);
    }
    return 0;
}

const FFOutputFormat ff_wha_muxer = {
    .p.name           = "wha",
    .p.long_name      = NULL_IF_CONFIG_SMALL("WHA (Wavelet Hierarchical Audio)"),
    .p.mime_type      = "audio/x-wha",
    .p.extensions     = "wha",
    .priv_data_size   = sizeof(WhaMuxContext),
    .p.audio_codec    = AV_CODEC_ID_WHA,
    .p.video_codec    = AV_CODEC_ID_NONE,
    .p.subtitle_codec = AV_CODEC_ID_NONE,
    .write_header     = wha_write_header,
    .write_packet     = wha_write_packet,
    .write_trailer    = wha_write_trailer,
    .flags_internal   = FF_OFMT_FLAG_MAX_ONE_OF_EACH |
                        FF_OFMT_FLAG_ONLY_DEFAULT_CODECS,
};
