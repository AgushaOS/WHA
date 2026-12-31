/*
 * WHA (Wavelet Hierarchical Audio) encoder via libwha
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
#include "libavutil/frame.h"
#include "libavutil/intreadwrite.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/rational.h"

#include "avcodec.h"
#include "codec_internal.h"
#include "encode.h"

typedef struct LibWhaEncContext {
    const AVClass *av_class;
    WhaEncoder    *enc;
    AVFrame       *frame;

    /* Options */
    int   speed_mode;
    int   block_mode;
    int   enable_ms;
    int   enable_is;
    int   enable_sbr;
    int   is_base;
    float sbr_w0;
    float sbr_w1;

    /* State */
    int     eof_sent;
    int     has_first_pts;
    int64_t first_pts;
} LibWhaEncContext;

static av_cold int libwha_encode_init(AVCodecContext *avctx)
{
    LibWhaEncContext *s = avctx->priv_data;
    WhaEncoderConfig cfg;
    float bitrate_kbps;
    int ret;

    if (avctx->ch_layout.nb_channels < 1 || avctx->ch_layout.nb_channels > 2) {
        av_log(avctx, AV_LOG_ERROR,
               "WHA supports only 1 (mono) or 2 (stereo) channels, got %d\n",
               avctx->ch_layout.nb_channels);
        return AVERROR(EINVAL);
    }

    if (avctx->sample_rate != 44100) {
        av_log(avctx, AV_LOG_WARNING,
               "WHA is tuned for 44100 Hz; encoding at %d Hz may reduce quality\n",
               avctx->sample_rate);
    }

    if (avctx->bit_rate > 0) {
        bitrate_kbps = (float)avctx->bit_rate / 1000.0f;
    } else {
        bitrate_kbps = WHA_DEFAULT_BITRATE_KBPS;
        avctx->bit_rate = (int64_t)(bitrate_kbps * 1000.0f);
    }

    if (bitrate_kbps > WHA_MAX_BITRATE_KBPS) {
        av_log(avctx, AV_LOG_ERROR,
               "WHA bitrate %.2f kbps exceeds maximum %.0f kbps\n",
               bitrate_kbps, WHA_MAX_BITRATE_KBPS);
        return AVERROR(EINVAL);
    }

    wha_encoder_config_default(&cfg);
    cfg.sample_rate  = (uint32_t)avctx->sample_rate;
    cfg.channels     = avctx->ch_layout.nb_channels;
    cfg.bitrate_kbps = bitrate_kbps;
    cfg.speed_mode   = s->speed_mode;
    cfg.block_mode   = s->block_mode;
    cfg.enable_ms    = s->enable_ms;
    cfg.enable_is    = s->enable_is;
    cfg.enable_sbr   = s->enable_sbr;
    cfg.is_base      = s->is_base;
    cfg.sbr_w0       = s->sbr_w0;
    cfg.sbr_w1       = s->sbr_w1;

    s->enc = wha_encoder_create(&cfg);
    if (!s->enc) {
        av_log(avctx, AV_LOG_ERROR, "Failed to create WHA encoder\n");
        return AVERROR(ENOMEM);
    }

    s->frame = av_frame_alloc();
    if (!s->frame)
        return AVERROR(ENOMEM);

    avctx->extradata = av_mallocz(WHA_HEADER_SIZE + AV_INPUT_BUFFER_PADDING_SIZE);
    if (!avctx->extradata)
        return AVERROR(ENOMEM);

    ret = wha_encoder_get_header(s->enc, avctx->extradata);
    if (ret != WHA_OK)
        return AVERROR_EXTERNAL;
    avctx->extradata_size = WHA_HEADER_SIZE;

    avctx->frame_size = 0;
    s->eof_sent       = 0;
    s->has_first_pts  = 0;
    s->first_pts      = 0;

    return 0;
}

static av_cold int libwha_encode_close(AVCodecContext *avctx)
{
    LibWhaEncContext *s = avctx->priv_data;

    if (s->enc) {
        wha_encoder_destroy(s->enc);
        s->enc = NULL;
    }
    av_frame_free(&s->frame);
    return 0;
}

static int libwha_receive_packet(AVCodecContext *avctx, AVPacket *avpkt)
{
    LibWhaEncContext *s = avctx->priv_data;
    const AVRational sample_tb = { 1, avctx->sample_rate };
    const int exact_tb = (avctx->time_base.num == 1 &&
                          avctx->time_base.den == avctx->sample_rate);

    for (;;) {
        WhaPacket wp;
        int st = wha_encoder_receive_packet(s->enc, &wp);

        if (st == WHA_OK) {
            int ret = ff_get_encode_buffer(avctx, avpkt, wp.size, 0);
            if (ret < 0)
                return ret;

            memcpy(avpkt->data, wp.data, wp.size);
            if (exact_tb) {
                avpkt->pts      = s->first_pts + wp.pts;
                avpkt->duration = wp.duration;
            } else {
                avpkt->pts      = s->first_pts +
                                  av_rescale_q(wp.pts, sample_tb, avctx->time_base);
                avpkt->duration = av_rescale_q(wp.duration, sample_tb, avctx->time_base);
            }
            avpkt->dts = avpkt->pts;
            if (wp.pts == 0)
                avpkt->flags |= AV_PKT_FLAG_KEY;

            if (wp.discard_padding > 0) {
                uint8_t *sd = av_packet_new_side_data(avpkt,
                                                      AV_PKT_DATA_SKIP_SAMPLES,
                                                      10);
                if (!sd)
                    return AVERROR(ENOMEM);
                AV_WL32(sd,     0);
                AV_WL32(sd + 4, (uint32_t)wp.discard_padding);
                sd[8] = 0;
                sd[9] = 0;
            }
            return 0;
        }
        if (st == WHA_EOF)
            return AVERROR_EOF;
        if (st != WHA_EAGAIN) {
            av_log(avctx, AV_LOG_ERROR, "WHA encoder failed (code %d)\n", st);
            return AVERROR_EXTERNAL;
        }

        if (s->eof_sent)
            return AVERROR_EOF;

        {
            int ret = ff_encode_get_frame(avctx, s->frame);
            if (ret == AVERROR(EAGAIN))
                return AVERROR(EAGAIN);
            if (ret == AVERROR_EOF) {
                s->eof_sent = 1;
                st = wha_encoder_send_pcm(s->enc, NULL, 0);
                if (st < 0)
                    return AVERROR_EXTERNAL;
                continue;
            }
            if (ret < 0)
                return ret;

            if (!s->has_first_pts) {
                s->first_pts = (s->frame->pts != AV_NOPTS_VALUE) ? s->frame->pts : 0;
                s->has_first_pts = 1;
            }

            st = wha_encoder_send_pcm(s->enc,
                                      (const float *)s->frame->data[0],
                                      (size_t)s->frame->nb_samples);
            av_frame_unref(s->frame);
            if (st < 0) {
                av_log(avctx, AV_LOG_ERROR, "WHA send_pcm failed (code %d)\n", st);
                return AVERROR_EXTERNAL;
            }
        }
    }
}

#define OFFSET(x) offsetof(LibWhaEncContext, x)
#define FLAGS AV_OPT_FLAG_AUDIO_PARAM | AV_OPT_FLAG_ENCODING_PARAM
static const AVOption libwha_enc_options[] = {
    { "speed", "Enable speed mode (disable POW preprocessing)",
      OFFSET(speed_mode), AV_OPT_TYPE_BOOL, { .i64 = 0 }, 0, 1, FLAGS },
    { "block_mode", "Block size selection mode",
      OFFSET(block_mode), AV_OPT_TYPE_INT, { .i64 = WHA_BLOCK_MODE_AUTO }, 0, 2, FLAGS, .unit = "block_mode" },
        { "auto",  "Auto transient-adaptive long/short blocks", 0, AV_OPT_TYPE_CONST, { .i64 = WHA_BLOCK_MODE_AUTO },       0, 0, FLAGS, .unit = "block_mode" },
        { "long",  "Force 2048-sample long blocks only",        0, AV_OPT_TYPE_CONST, { .i64 = WHA_BLOCK_MODE_LONG_ONLY },  0, 0, FLAGS, .unit = "block_mode" },
        { "short", "Force 1024-sample short blocks only",       0, AV_OPT_TYPE_CONST, { .i64 = WHA_BLOCK_MODE_SHORT_ONLY }, 0, 0, FLAGS, .unit = "block_mode" },
    { "ms", "Enable Mid/Side stereo coding",
      OFFSET(enable_ms), AV_OPT_TYPE_BOOL, { .i64 = 1 }, 0, 1, FLAGS },
    { "is", "Enable Intensity Stereo coding",
      OFFSET(enable_is), AV_OPT_TYPE_BOOL, { .i64 = 1 }, 0, 1, FLAGS },
    { "sbr", "Enable SBR high-frequency continuation",
      OFFSET(enable_sbr), AV_OPT_TYPE_BOOL, { .i64 = 1 }, 0, 1, FLAGS },
    { "is_base", "Adaptive IS base (-1 = adaptive, 0 = disabled, >0 = fixed)",
      OFFSET(is_base), AV_OPT_TYPE_INT, { .i64 = -1 }, -1, 16, FLAGS },
    { "sbr_w0", "SBR spectral shape weight W0",
      OFFSET(sbr_w0), AV_OPT_TYPE_FLOAT, { .dbl = 1.0 }, 0.001, 1000.0, FLAGS },
    { "sbr_w1", "SBR spectral shape weight W1",
      OFFSET(sbr_w1), AV_OPT_TYPE_FLOAT, { .dbl = 9.0 }, 0.001, 1000.0, FLAGS },
    { NULL }
};

static const AVClass libwha_enc_class = {
    .class_name = "libwha encoder",
    .item_name  = av_default_item_name,
    .option     = libwha_enc_options,
    .version    = LIBAVUTIL_VERSION_INT,
};

static const AVChannelLayout libwha_ch_layouts[] = {
    AV_CHANNEL_LAYOUT_MONO,
    AV_CHANNEL_LAYOUT_STEREO,
    { 0 }
};

const FFCodec ff_libwha_encoder = {
    .p.name         = "libwha",
    CODEC_LONG_NAME("libwha WHA (Wavelet Hierarchical Audio)"),
    .p.type         = AVMEDIA_TYPE_AUDIO,
    .p.id           = AV_CODEC_ID_WHA,
    .p.capabilities = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DELAY |
                      AV_CODEC_CAP_VARIABLE_FRAME_SIZE,
    .p.priv_class   = &libwha_enc_class,
    .p.wrapper_name = "libwha",
    CODEC_SAMPLEFMTS(AV_SAMPLE_FMT_FLT),
    CODEC_CH_LAYOUTS_ARRAY(libwha_ch_layouts),
    .priv_data_size = sizeof(LibWhaEncContext),
    .caps_internal  = FF_CODEC_CAP_INIT_CLEANUP,
    .init           = libwha_encode_init,
    .close          = libwha_encode_close,
    FF_CODEC_RECEIVE_PACKET_CB(libwha_receive_packet),
};
