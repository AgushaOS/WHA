/*
 * WHA (Wavelet Hierarchical Audio) decoder via libwha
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

#include <string.h>
#include <wha.h>

#include "libavutil/channel_layout.h"
#include "libavutil/intreadwrite.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/rational.h"

#include "avcodec.h"
#include "codec_internal.h"
#include "decode.h"
#include "internal.h"

typedef struct LibWhaDecContext {
    const AVClass *av_class;
    WhaDecoder    *dec;
    AVPacket      *pkt;

    /* Options */
    float sbr_w0;
    float sbr_w1;

    /* State */
    int      channels;
    int      long_hop;
    int      short_hop;
    int      long_ro;
    int      short_ro;
    uint32_t header_total_frames;
    uint64_t pkt_total_frames;
    uint64_t sum_hops;
    int      last_ro;
    uint64_t trim_total_frames;
    uint64_t frames_out;
    int      eof_sent;
    int      has_first_pts;
    int64_t  first_pts;
} LibWhaDecContext;

static av_cold int libwha_decode_init(AVCodecContext *avctx)
{
    LibWhaDecContext *s = avctx->priv_data;
    WhaDecoderConfig cfg;
    uint32_t sr;
    int ch;

    if (!avctx->extradata || avctx->extradata_size < WHA_HEADER_SIZE) {
        av_log(avctx, AV_LOG_ERROR,
               "Missing or truncated WHA extradata (%d bytes, need %d)\n",
               avctx->extradata_size, WHA_HEADER_SIZE);
        return AVERROR_INVALIDDATA;
    }

    wha_decoder_config_default(&cfg);
    if (s->sbr_w0 > 0.0f && s->sbr_w1 > 0.0f) {
        cfg.sbr_override = 1;
        cfg.sbr_w0       = s->sbr_w0;
        cfg.sbr_w1       = s->sbr_w1;
    }

    s->dec = wha_decoder_create(avctx->extradata,
                                (size_t)avctx->extradata_size, &cfg);
    if (!s->dec) {
        av_log(avctx, AV_LOG_ERROR, "Failed to initialize WHA decoder\n");
        return AVERROR_INVALIDDATA;
    }

    s->pkt = av_packet_alloc();
    if (!s->pkt)
        return AVERROR(ENOMEM);

    sr = wha_decoder_get_sample_rate(s->dec);
    ch = wha_decoder_get_channels(s->dec);

    avctx->sample_rate = (int)sr;
    avctx->sample_fmt  = AV_SAMPLE_FMT_FLT;
    av_channel_layout_uninit(&avctx->ch_layout);
    av_channel_layout_default(&avctx->ch_layout, ch);

    {
        float per_ch_kbps = wha_decoder_get_bitrate_kbps(s->dec) / (float)ch;
        float overlap_factor = (per_ch_kbps <= 0.0f) ? (2.0f / 3.0f) : 1.0f;
        s->long_ro   = (int)(96.0f * overlap_factor);
        s->short_ro  = (int)(48.0f * overlap_factor);
        s->long_hop  = 2048 - s->long_ro;
        s->short_hop = 1024 - s->short_ro;
    }

    s->channels            = ch;
    s->header_total_frames = wha_decoder_get_total_frames(s->dec);
    s->pkt_total_frames    = 0;
    s->sum_hops            = 0;
    s->last_ro             = 0;
    s->trim_total_frames   = 0;
    s->frames_out          = 0;
    s->eof_sent            = 0;
    s->has_first_pts       = 0;
    s->first_pts           = 0;

    return 0;
}

static av_cold int libwha_decode_close(AVCodecContext *avctx)
{
    LibWhaDecContext *s = avctx->priv_data;

    if (s->dec) {
        wha_decoder_destroy(s->dec);
        s->dec = NULL;
    }
    av_packet_free(&s->pkt);
    return 0;
}

static av_cold void libwha_decode_flush(AVCodecContext *avctx)
{
    LibWhaDecContext *s = avctx->priv_data;

    if (s->dec)
        wha_decoder_reset(s->dec);
    av_packet_unref(s->pkt);
    s->pkt_total_frames  = 0;
    s->sum_hops          = 0;
    s->last_ro           = 0;
    s->trim_total_frames = 0;
    s->frames_out        = 0;
    s->eof_sent          = 0;
    s->has_first_pts     = 0;
    s->first_pts         = 0;
}

/* Batch decoded WHA blocks up to ~8192 samples per AVFrame (~185ms at 44.1kHz)
   to cut FFmpeg filtergraph + pcm_f32le + wavenc per-frame dispatch overhead
   by ~4x, while flushing immediately on EOF or trailing discard_padding. */
#define WHA_DEC_BATCH_FRAMES 8192

static int libwha_receive_frame(AVCodecContext *avctx, AVFrame *frame)
{
    LibWhaDecContext *s = avctx->priv_data;
    const AVRational sample_tb = { 1, avctx->sample_rate };
    const int has_pkt_tb = (avctx->pkt_timebase.num > 0 && avctx->pkt_timebase.den > 0);
    const AVRational out_tb = has_pkt_tb ? avctx->pkt_timebase : sample_tb;
    const int exact_tb = (!has_pkt_tb) ||
                         (avctx->pkt_timebase.num == 1 &&
                          avctx->pkt_timebase.den == avctx->sample_rate);

    for (;;) {
        const size_t pending = wha_decoder_pending_frames(s->dec);
        const int ready_to_emit = (pending >= WHA_DEC_BATCH_FRAMES) ||
                                  (pending > 0 && (s->eof_sent || s->trim_total_frames > 0));

        if (ready_to_emit) {
            const float *pcm = NULL;
            size_t nframes = 0;
            int st = wha_decoder_receive_pcm(s->dec, &pcm, &nframes);
            if (st == WHA_OK && nframes > 0) {
                if (s->header_total_frames == 0) {
                    uint64_t limit = s->trim_total_frames;
                    if (limit == 0 && exact_tb && s->pkt_total_frames > 0)
                        limit = s->pkt_total_frames;
                    if (limit > 0) {
                        if (s->frames_out >= limit)
                            continue;
                        if (s->frames_out + nframes > limit)
                            nframes = (size_t)(limit - s->frames_out);
                        if (nframes == 0)
                            continue;
                    }
                }

                frame->nb_samples = (int)nframes;
                {
                    int ret = ff_get_buffer(avctx, frame, 0);
                    if (ret < 0)
                        return ret;
                }

                /* Trailing OLA discard_padding is handled above using exact
                   block/OLA accounting; prevent libavcodec/decode.c from
                   prematurely trimming an earlier delayed frame. */
                {
                    AVFrameSideData *fsd = av_frame_get_side_data(frame, AV_FRAME_DATA_SKIP_SAMPLES);
                    if (fsd && fsd->size >= 8) {
                        if (AV_RL32(fsd->data) == 0)
                            av_frame_remove_side_data(frame, AV_FRAME_DATA_SKIP_SAMPLES);
                        else
                            AV_WL32(fsd->data + 4, 0);
                    }
                }

                memcpy(frame->data[0], pcm,
                       nframes * (size_t)s->channels * sizeof(float));

                if (exact_tb) {
                    frame->pts      = (s->has_first_pts ? s->first_pts : 0) + (int64_t)s->frames_out;
                    frame->duration = (int64_t)nframes;
                } else {
                    int64_t pts_off = av_rescale_q((int64_t)s->frames_out, sample_tb, out_tb);
                    frame->pts      = s->has_first_pts ? (s->first_pts + pts_off) : pts_off;
                    frame->duration = av_rescale_q((int64_t)nframes, sample_tb, out_tb);
                }
                s->frames_out += nframes;
                return 0;
            }
            if (st == WHA_EOF)
                return AVERROR_EOF;
            if (st != WHA_EAGAIN) {
                av_log(avctx, AV_LOG_ERROR, "WHA decoder error (code %d)\n", st);
                return AVERROR_INVALIDDATA;
            }
        }

        if (s->eof_sent)
            return AVERROR_EOF;

        {
            int ret = ff_decode_get_packet(avctx, s->pkt);
            if (ret == AVERROR(EAGAIN))
                return AVERROR(EAGAIN);
            if (ret == AVERROR_EOF) {
                s->eof_sent = 1;
                if (wha_decoder_send_packet(s->dec, NULL, 0) < 0)
                    return AVERROR_INVALIDDATA;
                continue;
            }
            if (ret < 0)
                return ret;

            if (!s->has_first_pts && s->pkt->pts != AV_NOPTS_VALUE) {
                s->first_pts     = s->pkt->pts;
                s->has_first_pts = 1;
            }
            if (exact_tb && s->pkt->duration > 0)
                s->pkt_total_frames += (uint64_t)s->pkt->duration;

            if (s->pkt->size >= 2) {
                int use_long = (AV_RL16(s->pkt->data) & 0x8000) == 0;
                s->sum_hops += (uint64_t)(use_long ? s->long_hop : s->short_hop);
                s->last_ro   = use_long ? s->long_ro : s->short_ro;
            }

            if (s->header_total_frames == 0) {
                size_t sd_size = 0;
                const uint8_t *sd = av_packet_get_side_data(s->pkt,
                                                            AV_PKT_DATA_SKIP_SAMPLES,
                                                            &sd_size);
                if (sd && sd_size >= 8) {
                    uint32_t skip_end = AV_RL32(sd + 4);
                    uint64_t raw_total = s->sum_hops + (uint64_t)s->last_ro;
                    if (skip_end > 0 && raw_total > skip_end)
                        s->trim_total_frames = raw_total - skip_end;
                    else
                        s->trim_total_frames = 0;
                } else {
                    s->trim_total_frames = 0;
                }
            }

            {
                int st = wha_decoder_send_packet(s->dec, s->pkt->data, (size_t)s->pkt->size);
                av_packet_unref(s->pkt);
                if (st < 0) {
                    av_log(avctx, AV_LOG_ERROR, "WHA packet decode failed (code %d)\n", st);
                    return AVERROR_INVALIDDATA;
                }
            }
        }
    }
}

#define OFFSET(x) offsetof(LibWhaDecContext, x)
#define FLAGS AV_OPT_FLAG_AUDIO_PARAM | AV_OPT_FLAG_DECODING_PARAM
static const AVOption libwha_dec_options[] = {
    { "sbr_w0", "Override SBR shape weight W0 (0 = use container value)",
      OFFSET(sbr_w0), AV_OPT_TYPE_FLOAT, { .dbl = 0.0 }, 0.0, 1000.0, FLAGS },
    { "sbr_w1", "Override SBR shape weight W1 (0 = use container value)",
      OFFSET(sbr_w1), AV_OPT_TYPE_FLOAT, { .dbl = 0.0 }, 0.0, 1000.0, FLAGS },
    { NULL }
};

static const AVClass libwha_dec_class = {
    .class_name = "libwha decoder",
    .item_name  = av_default_item_name,
    .option     = libwha_dec_options,
    .version    = LIBAVUTIL_VERSION_INT,
};

const FFCodec ff_libwha_decoder = {
    .p.name         = "libwha",
    CODEC_LONG_NAME("libwha WHA (Wavelet Hierarchical Audio)"),
    .p.type         = AVMEDIA_TYPE_AUDIO,
    .p.id           = AV_CODEC_ID_WHA,
    .p.capabilities = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DELAY,
    .p.priv_class   = &libwha_dec_class,
    .p.wrapper_name = "libwha",
    .priv_data_size = sizeof(LibWhaDecContext),
    .caps_internal  = FF_CODEC_CAP_INIT_CLEANUP,
    .init           = libwha_decode_init,
    .flush          = libwha_decode_flush,
    .close          = libwha_decode_close,
    FF_CODEC_RECEIVE_FRAME_CB(libwha_receive_frame),
};
