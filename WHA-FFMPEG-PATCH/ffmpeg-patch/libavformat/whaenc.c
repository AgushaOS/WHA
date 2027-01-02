/*
 * WHA (Wavelet Hierarchical Audio) muxer (container v30 / block v44 + WHATags)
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
#include <string.h>

#include "libavutil/attributes.h"
#include "libavutil/avstring.h"
#include "libavutil/base64.h"
#include "libavutil/dict.h"
#include "libavutil/intfloat.h"
#include "libavutil/intreadwrite.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"
#include "libavutil/rational.h"

#include "avformat.h"
#include "id3v2.h"
#include "internal.h"
#include "mux.h"
#include "version.h"

#if defined(__has_include) && __has_include("libavformat/vorbis/comment.h")
#include "libavformat/vorbis/comment.h"
#define WHA_VC_LENGTH        ff_vorbis_comment_length
#define WHA_VC_WRITE         ff_vorbis_comment_write
#define WHA_VC_METADATA_CONV ff_vorbis_comment_metadata_conv
#else
#include "vorbiscomment.h"
#define WHA_VC_LENGTH        ff_vorbiscomment_length
#define WHA_VC_WRITE         ff_vorbiscomment_write
#define WHA_VC_METADATA_CONV ff_vorbiscomment_metadata_conv
#endif

#define WHA_HEADER_SIZE       32
#define WHA_FLAG_HAS_METADATA 0x40
#define WHA_TAGS_MAGIC_SIZE   8

static const uint8_t WHA_TAGS_MAGIC[WHA_TAGS_MAGIC_SIZE] = {
    'W', 'H', 'A', 'T', 'a', 'g', 's', '\0'
};

typedef struct WhaPktNode {
    AVPacket          *pkt;
    struct WhaPktNode *next;
} WhaPktNode;

typedef struct WhaMuxContext {
    const AVClass *class;
    int        all_metadata;

    int        audio_stream_idx;
    int        waiting_pics;
    int        header_finished;
    WhaPktNode *queue_head;
    WhaPktNode *queue_tail;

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

static int wha_queue_push(WhaMuxContext *c, const AVPacket *pkt)
{
    WhaPktNode *node = av_mallocz(sizeof(*node));
    if (!node)
        return AVERROR(ENOMEM);
    node->pkt = av_packet_clone(pkt);
    if (!node->pkt) {
        av_free(node);
        return AVERROR(ENOMEM);
    }
    if (c->queue_tail)
        c->queue_tail->next = node;
    else
        c->queue_head = node;
    c->queue_tail = node;
    return 0;
}

static void wha_queue_free(WhaMuxContext *c)
{
    WhaPktNode *n = c->queue_head;
    while (n) {
        WhaPktNode *next = n->next;
        av_packet_free(&n->pkt);
        av_free(n);
        n = next;
    }
    c->queue_head = NULL;
    c->queue_tail = NULL;
}

static const char *wha_picture_mimetype(enum AVCodecID id)
{
    const CodecMime *mime = ff_id3v2_mime_tags;
    while (mime->id != AV_CODEC_ID_NONE) {
        if (mime->id == id)
            return mime->str;
        mime++;
    }
    if (id == AV_CODEC_ID_WEBP)
        return "image/webp";
    return NULL;
}

static int wha_query_codec(enum AVCodecID id, int std_compliance)
{
    if (id == AV_CODEC_ID_WHA)
        return 1;
    if (id == AV_CODEC_ID_NONE || wha_picture_mimetype(id))
        return MKTAG('A', 'P', 'I', 'C');
    return 0;
}

static int wha_is_essential_tag(const char *key)
{
    static const char *const essential[] = {
        "TITLE",
        "ARTIST",
        "ALBUM",
        "ALBUMARTIST",
        "ALBUM_ARTIST",
        "TRACKNUMBER",
        "TRACK",
        "TRACKTOTAL",
        "TOTALTRACKS",
        "DISCNUMBER",
        "DISC",
        "DISCTOTAL",
        "TOTALDISCS",
        "DATE",
        "YEAR",
        "GENRE",
        "COMPOSER",
        "PERFORMER",
        "COMMENT",
        "DESCRIPTION",
        "COPYRIGHT",
        "ORGANIZATION",
        "PUBLISHER",
        "LABEL",
    };
    for (unsigned i = 0; i < FF_ARRAY_ELEMS(essential); i++) {
        if (!av_strcasecmp(key, essential[i]))
            return 1;
    }
    return 0;
}

static int wha_copy_filtered_dict(AVDictionary **dst, const AVDictionary *src,
                                  int all_metadata)
{
    const AVDictionaryEntry *e = NULL;
    if (!src)
        return 0;
    while ((e = av_dict_iterate(src, e))) {
        if (!e->key || !e->value || !e->value[0])
            continue;
        if (!all_metadata && !wha_is_essential_tag(e->key))
            continue;
        /* Never copy stray raw base64 cover tags unless explicitly requested */
        if (!all_metadata &&
            (!av_strcasecmp(e->key, "METADATA_BLOCK_PICTURE") ||
             !av_strcasecmp(e->key, "COVERART") ||
             !av_strcasecmp(e->key, "COVERARTMIME")))
            continue;
        int ret = av_dict_set(dst, e->key, e->value, 0);
        if (ret < 0)
            return ret;
    }
    return 0;
}

/* Encode an attached picture packet as a standard RFC 7845 / FLAC
   METADATA_BLOCK_PICTURE base64 entry inside the VorbisComment dictionary. */
static int wha_add_picture_tag(AVFormatContext *s, AVDictionary **meta,
                               const AVPacket *pkt)
{
    const AVStream *st = s->streams[pkt->stream_index];
    const AVPixFmtDescriptor *pixdesc;
    const AVDictionaryEntry *e;
    const char *mimetype, *desc = "";
    uint32_t type = 3; /* Cover (front) default */
    size_t mimelen, desclen, raw_len;
    int b64_len, ret;
    uint8_t *raw = NULL, *p;
    char *b64 = NULL;

    if (!pkt->data || pkt->size <= 0)
        return 0;

    mimetype = wha_picture_mimetype(st->codecpar->codec_id);
    if (!mimetype) {
        av_log(s, AV_LOG_WARNING,
               "Unsupported attached picture codec %d on stream %d; skipping\n",
               st->codecpar->codec_id, st->index);
        return 0;
    }

    e = av_dict_get(st->metadata, "comment", NULL, 0);
    if (e) {
        for (unsigned i = 0; i < FF_ARRAY_ELEMS(ff_id3v2_picture_types); i++) {
            if (!av_strcasecmp(e->value, ff_id3v2_picture_types[i])) {
                type = i;
                break;
            }
        }
    }

    if ((e = av_dict_get(st->metadata, "title", NULL, 0)))
        desc = e->value;

    mimelen = strlen(mimetype);
    desclen = strlen(desc);
    if (mimelen > INT_MAX || desclen > INT_MAX || (size_t)pkt->size > (32u * 1024u * 1024u)) {
        av_log(s, AV_LOG_ERROR, "Attached picture too large (%d bytes)\n", pkt->size);
        return AVERROR(EINVAL);
    }

    raw_len = 32 + mimelen + desclen + (size_t)pkt->size;
    raw = av_malloc(raw_len);
    if (!raw)
        return AVERROR(ENOMEM);

    p = raw;
    AV_WB32(p, type);                     p += 4;
    AV_WB32(p, (uint32_t)mimelen);        p += 4;
    memcpy(p, mimetype, mimelen);         p += mimelen;
    AV_WB32(p, (uint32_t)desclen);        p += 4;
    memcpy(p, desc, desclen);             p += desclen;
    AV_WB32(p, (uint32_t)st->codecpar->width);  p += 4;
    AV_WB32(p, (uint32_t)st->codecpar->height); p += 4;
    pixdesc = av_pix_fmt_desc_get(st->codecpar->format);
    AV_WB32(p, pixdesc ? (uint32_t)av_get_bits_per_pixel(pixdesc) : 0u); p += 4;
    AV_WB32(p, 0u);                       p += 4; /* indexed colors */
    AV_WB32(p, (uint32_t)pkt->size);      p += 4;
    memcpy(p, pkt->data, pkt->size);

    b64_len = AV_BASE64_SIZE(raw_len);
    b64 = av_malloc(b64_len);
    if (!b64) {
        av_free(raw);
        return AVERROR(ENOMEM);
    }

    av_base64_encode(b64, b64_len, raw, (int)raw_len);
    av_free(raw);

    ret = av_dict_set(meta, "METADATA_BLOCK_PICTURE", b64,
                      AV_DICT_MULTIKEY | AV_DICT_DONT_STRDUP_VAL);
    if (ret < 0)
        return ret;
    return 0;
}

static int wha_finish_header(AVFormatContext *s)
{
    WhaMuxContext *c = s->priv_data;
    AVStream *st = s->streams[c->audio_stream_idx];
    AVCodecParameters *par = st->codecpar;
    AVDictionary *meta = NULL;
    uint8_t hdr[WHA_HEADER_SIZE];
    int has_metadata, ret = 0;

    if (c->header_finished)
        return 0;

    /* Merge stream-level (e.g. from Opus/Ogg) and container-level metadata */
    ret = wha_copy_filtered_dict(&meta, st->metadata, c->all_metadata);
    if (ret < 0)
        goto end;
    ret = wha_copy_filtered_dict(&meta, s->metadata, c->all_metadata);
    if (ret < 0)
        goto end;

    ff_metadata_conv(&meta, WHA_VC_METADATA_CONV, NULL);

    for (unsigned i = 0; i < s->nb_streams; i++) {
        AVStream *pst = s->streams[i];
        AVPacket *pkt = pst->priv_data;
        if (!pkt)
            continue;
        ret = wha_add_picture_tag(s, &meta, pkt);
        av_packet_free((AVPacket **)&pst->priv_data);
        if (ret < 0)
            goto end;
    }

    memcpy(hdr, par->extradata, WHA_HEADER_SIZE);
    has_metadata = (av_dict_count(meta) > 0 || s->nb_chapters > 0);

    if (has_metadata) {
        const char *vendor = (s->flags & AVFMT_FLAG_BITEXACT)
                             ? "Lavf" : LIBAVFORMAT_IDENT;
        int64_t tag_len;

        /* Ensure meta is non-NULL if only chapters exist (writer checks dict) */
        if (!meta) {
            ret = av_dict_set(&meta, "ENCODER", vendor, 0);
            if (ret < 0)
                goto end;
        }

        tag_len = WHA_VC_LENGTH(meta, vendor, s->chapters, s->nb_chapters);
        if (tag_len < 0) {
            ret = (int)tag_len;
            goto end;
        }

        hdr[5] |= WHA_FLAG_HAS_METADATA;
        avio_write(s->pb, hdr, WHA_HEADER_SIZE);
        avio_write(s->pb, WHA_TAGS_MAGIC, WHA_TAGS_MAGIC_SIZE);
        avio_wl32(s->pb, (uint32_t)tag_len);
        ret = WHA_VC_WRITE(s->pb, meta, vendor, s->chapters, s->nb_chapters);
        if (ret < 0)
            goto end;
    } else {
        hdr[5] &= ~WHA_FLAG_HAS_METADATA;
        avio_write(s->pb, hdr, WHA_HEADER_SIZE);
    }

    c->header_finished = 1;

end:
    av_dict_free(&meta);
    return ret;
}

static int wha_init(AVFormatContext *s)
{
    WhaMuxContext *c = s->priv_data;
    AVStream *audio_st = NULL;
    AVCodecParameters *par;
    float target_kbps, overlap_factor;
    uint8_t channels;

    c->audio_stream_idx = -1;
    c->waiting_pics     = 0;
    c->header_finished  = 0;
    c->queue_head       = NULL;
    c->queue_tail       = NULL;

    for (unsigned i = 0; i < s->nb_streams; i++) {
        AVStream *st = s->streams[i];
        if (st->codecpar->codec_type == AVMEDIA_TYPE_AUDIO) {
            if (c->audio_stream_idx >= 0 || st->codecpar->codec_id != AV_CODEC_ID_WHA) {
                av_log(s, AV_LOG_ERROR,
                       "Invalid audio stream: WHA requires exactly one WHA audio stream.\n");
                return AVERROR(EINVAL);
            }
            c->audio_stream_idx = (int)i;
            audio_st = st;
        } else if (st->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
            if (!(st->disposition & AV_DISPOSITION_ATTACHED_PIC)) {
                av_log(s, AV_LOG_WARNING,
                       "Video stream #%u is not an attached picture. Ignoring.\n", i);
                continue;
            }
            c->waiting_pics++;
        } else {
            av_log(s, AV_LOG_ERROR,
                   "Only one WHA audio stream and attached pictures are allowed in WHA.\n");
            return AVERROR(EINVAL);
        }
    }

    if (!audio_st) {
        av_log(s, AV_LOG_ERROR, "No WHA audio stream present.\n");
        return AVERROR(EINVAL);
    }

    par = audio_st->codecpar;
    if (par->extradata_size < WHA_HEADER_SIZE ||
        AV_RL32(par->extradata) != MKTAG('W', 'H', 'A', '1')) {
        av_log(s, AV_LOG_ERROR, "Missing or invalid WHA1 extradata header\n");
        return AVERROR(EINVAL);
    }

    avpriv_set_pts_info(audio_st, 64, 1, par->sample_rate);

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

static int wha_write_header(AVFormatContext *s)
{
    WhaMuxContext *c = s->priv_data;
    if (!c->waiting_pics)
        return wha_finish_header(s);
    return 0;
}

static int wha_write_audio_packet(AVFormatContext *s, AVPacket *pkt)
{
    WhaMuxContext *c = s->priv_data;
    AVStream *st = s->streams[c->audio_stream_idx];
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

static int wha_queue_flush(AVFormatContext *s)
{
    WhaMuxContext *c = s->priv_data;
    int ret, write = 1;

    ret = wha_finish_header(s);
    if (ret < 0)
        write = 0;

    while (c->queue_head) {
        WhaPktNode *node = c->queue_head;
        c->queue_head = node->next;
        if (!c->queue_head)
            c->queue_tail = NULL;
        if (write && (ret = wha_write_audio_packet(s, node->pkt)) < 0)
            write = 0;
        av_packet_free(&node->pkt);
        av_free(node);
    }
    return ret;
}

static int wha_write_packet(AVFormatContext *s, AVPacket *pkt)
{
    WhaMuxContext *c = s->priv_data;
    int ret;

    if (pkt->stream_index == c->audio_stream_idx) {
        if (c->waiting_pics) {
            ret = wha_queue_push(c, pkt);
            if (ret < 0) {
                av_log(s, AV_LOG_ERROR,
                       "Out of memory in packet queue; skipping attached pictures\n");
                c->waiting_pics = 0;
                ret = wha_queue_flush(s);
                if (ret < 0)
                    return ret;
                return wha_write_audio_packet(s, pkt);
            }
            return 0;
        }
        return wha_write_audio_packet(s, pkt);
    } else {
        AVStream *st = s->streams[pkt->stream_index];

        if (!c->waiting_pics || !(st->disposition & AV_DISPOSITION_ATTACHED_PIC))
            return 0;

        if (st->nb_frames >= 1) {
            if (st->nb_frames == 1)
                av_log(s, AV_LOG_WARNING,
                       "Got more than one picture in stream %d, ignoring.\n",
                       pkt->stream_index);
            return 0;
        }

        st->priv_data = av_packet_clone(pkt);
        if (!st->priv_data)
            av_log(s, AV_LOG_ERROR,
                   "Out of memory queueing an attached picture; skipping\n");
        c->waiting_pics--;

        if (!c->waiting_pics)
            return wha_queue_flush(s);
        return 0;
    }
}

static av_cold int wha_write_trailer(AVFormatContext *s)
{
    WhaMuxContext *c = s->priv_data;

    if (c->waiting_pics || !c->header_finished) {
        if (c->waiting_pics)
            av_log(s, AV_LOG_WARNING,
                   "No packets were sent for some of the attached pictures.\n");
        c->waiting_pics = 0;
        wha_queue_flush(s);
    }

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

static void wha_deinit(AVFormatContext *s)
{
    WhaMuxContext *c = s->priv_data;

    wha_queue_free(c);
    for (unsigned i = 0; i < s->nb_streams; i++)
        av_packet_free((AVPacket **)&s->streams[i]->priv_data);
}

static const AVOption whaenc_options[] = {
    { "all_metadata", "Copy all metadata tags instead of only essential text tags",
      offsetof(WhaMuxContext, all_metadata), AV_OPT_TYPE_BOOL, { .i64 = 0 }, 0, 1,
      AV_OPT_FLAG_ENCODING_PARAM },
    { NULL },
};

static const AVClass wha_muxer_class = {
    .class_name = "wha muxer",
    .item_name  = av_default_item_name,
    .option     = whaenc_options,
    .version    = LIBAVUTIL_VERSION_INT,
};

const FFOutputFormat ff_wha_muxer = {
    .p.name           = "wha",
    .p.long_name      = NULL_IF_CONFIG_SMALL("WHA (Wavelet Hierarchical Audio)"),
    .p.mime_type      = "audio/x-wha",
    .p.extensions     = "wha",
    .p.priv_class     = &wha_muxer_class,
    .priv_data_size   = sizeof(WhaMuxContext),
    .p.audio_codec    = AV_CODEC_ID_WHA,
    .p.video_codec    = AV_CODEC_ID_NONE,
    .p.subtitle_codec = AV_CODEC_ID_NONE,
    .init             = wha_init,
    .write_header     = wha_write_header,
    .write_packet     = wha_write_packet,
    .write_trailer    = wha_write_trailer,
    .deinit           = wha_deinit,
    .query_codec      = wha_query_codec,
};
