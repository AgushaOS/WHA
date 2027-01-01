/*
 * Native VLC 3.0 plugin for WHA (Wavelet Hierarchical Audio)
 *
 * Provides two submodules inside libwha_plugin.so:
 *   1. "demux"         - Native .wha container demuxer (WHA1 v30 / block v44)
 *                        with accurate timestamps, duration, and glitch-free
 *                        preroll seeking (preserves inter-block CABAC/pred state).
 *   2. "audio decoder" - Native float32 (VLC_CODEC_FL32) WHA audio decoder
 *                        backed by libwha (AVX-512/AVX2 FFT2048 + DirectOLA).
 *
 * License: LGPL-2.1-or-later
 */

#ifdef HAVE_CONFIG_H
# include "config.h"
#endif

#define MODULE_STRING "wha"
#define DOMAIN "vlc"
#define _(str) (str)
#define N_(str) (str)
#define VLC_MODULE_COPYRIGHT "Copyright (C) WHA authors"
#define VLC_MODULE_LICENSE   VLC_LICENSE_LGPL_2_1_PLUS

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vlc_common.h>
#include <vlc_plugin.h>
#include <vlc_aout.h>
#include <vlc_block.h>
#include <vlc_codec.h>
#include <vlc_demux.h>
#include <vlc_es.h>
#include <vlc_es_out.h>
#include <vlc_fourcc.h>
#include <vlc_input.h>
#include <vlc_meta.h>
#include <vlc_stream.h>

#include <wha.h>

#define VLC_CODEC_WHA VLC_FOURCC('W', 'H', 'A', '1')

static inline uint16_t wha_get_le16(const uint8_t *p)
{
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t wha_get_le32(const uint8_t *p)
{
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline uint32_t wha_get_be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24)
         | ((uint32_t)p[1] << 16)
         | ((uint32_t)p[2] << 8)
         |  (uint32_t)p[3];
}

static inline float wha_get_f32le(const uint8_t *p)
{
    uint32_t u = wha_get_le32(p);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static int wha_strcasecmp_n(const char *a, size_t alen, const char *b)
{
    size_t blen = strlen(b);
    if (alen != blen)
        return 1;
    for (size_t i = 0; i < alen; i++) {
        if (toupper((unsigned char)a[i]) != toupper((unsigned char)b[i]))
            return 1;
    }
    return 0;
}

static uint8_t *wha_base64_decode(const char *src, size_t len, size_t *out_len)
{
    static const int8_t dec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    uint8_t *out = malloc((len * 3) / 4 + 4);
    if (!out)
        return NULL;
    size_t n = 0;
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < len; i++) {
        int8_t d = dec[(unsigned char)src[i]];
        if (d == -2) break;
        if (d < 0) continue;
        acc = (acc << 6) | (uint32_t)d;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out[n++] = (uint8_t)((acc >> bits) & 0xFF);
        }
    }
    *out_len = n;
    return out;
}

static const char *wha_mime_ext(const char *mime)
{
    if (!mime) return "bin";
    if (strcmp(mime, "image/jpeg") == 0 || strcmp(mime, "image/jpg") == 0) return "jpg";
    if (strcmp(mime, "image/png")  == 0) return "png";
    if (strcmp(mime, "image/webp") == 0) return "webp";
    if (strcmp(mime, "image/gif")  == 0) return "gif";
    if (strcmp(mime, "image/bmp")  == 0) return "bmp";
    return "bin";
}

/* =========================================================================
 * 1. WHA Container Demuxer (.wha)
 * ========================================================================= */

struct demux_sys_t {
    es_out_id_t *es;
    uint32_t     sample_rate;
    uint8_t      channels;
    uint32_t     block_count;
    uint32_t     blocks_read;
    uint32_t     total_frames;
    float        target_kbps;
    int          long_hop;
    int          short_hop;
    int64_t      cur_sample;
    int64_t      preroll_target_sample; /* >= 0 while seeking with preroll */
    uint64_t     data_offset;           /* byte offset of audio block 0 */

    vlc_meta_t         *p_meta;
    input_attachment_t **attachments;
    int                 num_attachments;
    int                 has_front_cover;
};

static void DemuxFreeMeta(demux_sys_t *p_sys)
{
    if (!p_sys) return;
    if (p_sys->p_meta) {
        vlc_meta_Delete(p_sys->p_meta);
        p_sys->p_meta = NULL;
    }
    if (p_sys->attachments) {
        for (int i = 0; i < p_sys->num_attachments; i++)
            vlc_input_attachment_Delete(p_sys->attachments[i]);
        free(p_sys->attachments);
        p_sys->attachments = NULL;
        p_sys->num_attachments = 0;
    }
}

static void DemuxParsePicture(demux_sys_t *p_sys, const char *b64, size_t b64_len)
{
    size_t raw_len = 0;
    uint8_t *raw = wha_base64_decode(b64, b64_len, &raw_len);
    if (!raw)
        return;

    size_t pos = 0;
    if (raw_len < 32)
        goto done;

    uint32_t pic_type = wha_get_be32(raw + pos); pos += 4;
    uint32_t mime_len = wha_get_be32(raw + pos); pos += 4;
    if (mime_len > raw_len - pos || raw_len - pos - mime_len < 24)
        goto done;
    char *mime = malloc(mime_len + 1);
    if (!mime) goto done;
    memcpy(mime, raw + pos, mime_len);
    mime[mime_len] = '\0';
    pos += mime_len;

    uint32_t desc_len = wha_get_be32(raw + pos); pos += 4;
    if (desc_len > raw_len - pos || raw_len - pos - desc_len < 20) {
        free(mime);
        goto done;
    }
    char *desc = malloc(desc_len + 1);
    if (!desc) { free(mime); goto done; }
    memcpy(desc, raw + pos, desc_len);
    desc[desc_len] = '\0';
    pos += desc_len;

    pos += 16; /* width, height, depth, indexed colors */
    uint32_t data_len = wha_get_be32(raw + pos); pos += 4;
    if (data_len == 0 || data_len > raw_len - pos) {
        free(desc);
        free(mime);
        goto done;
    }

    char name[64];
    snprintf(name, sizeof(name), "cover%d.%s",
             p_sys->num_attachments, wha_mime_ext(mime));

    input_attachment_t *att = vlc_input_attachment_New(
        name, mime, desc, raw + pos, (size_t)data_len);
    free(desc);
    free(mime);
    if (!att)
        goto done;

    input_attachment_t **arr = realloc(
        p_sys->attachments,
        (size_t)(p_sys->num_attachments + 1) * sizeof(input_attachment_t *));
    if (!arr) {
        vlc_input_attachment_Delete(att);
        goto done;
    }
    p_sys->attachments = arr;
    p_sys->attachments[p_sys->num_attachments++] = att;

    /* Prefer Front Cover (type == 3), otherwise use the first valid picture */
    if (!p_sys->has_front_cover || pic_type == 3) {
        char url[96];
        snprintf(url, sizeof(url), "attachment://%s", name);
        vlc_meta_Set(p_sys->p_meta, vlc_meta_ArtworkURL, url);
        if (pic_type == 3)
            p_sys->has_front_cover = 1;
    }

done:
    free(raw);
}

static int DemuxReadMetadata(demux_t *p_demux, demux_sys_t *p_sys)
{
    uint8_t thdr[WHA_TAGS_HEADER_SIZE];
    if (vlc_stream_Read(p_demux->s, thdr, WHA_TAGS_HEADER_SIZE) != WHA_TAGS_HEADER_SIZE)
        return VLC_EGENERIC;
    if (memcmp(thdr, WHA_TAGS_MAGIC, WHA_TAGS_MAGIC_SIZE) != 0)
        return VLC_EGENERIC;

    uint32_t payload_size = wha_get_le32(thdr + 8);
    if (payload_size > WHA_TAGS_MAX_SIZE)
        return VLC_EGENERIC;

    p_sys->data_offset = (uint64_t)WHA_HEADER_SIZE + WHA_TAGS_HEADER_SIZE + payload_size;
    if (payload_size == 0)
        return VLC_SUCCESS;

    uint8_t *buf = malloc((size_t)payload_size);
    if (!buf)
        return VLC_ENOMEM;
    if (vlc_stream_Read(p_demux->s, buf, payload_size) != (ssize_t)payload_size) {
        free(buf);
        return VLC_EGENERIC;
    }

    p_sys->p_meta = vlc_meta_New();
    if (!p_sys->p_meta) {
        free(buf);
        return VLC_ENOMEM;
    }

    size_t pos = 0;
    if (payload_size < 8) {
        free(buf);
        return VLC_SUCCESS;
    }
    uint32_t vendor_len = wha_get_le32(buf + pos); pos += 4;
    if (vendor_len > payload_size - pos || payload_size - pos - vendor_len < 4) {
        free(buf);
        return VLC_SUCCESS;
    }
    pos += vendor_len;

    uint32_t count = wha_get_le32(buf + pos); pos += 4;
    for (uint32_t i = 0; i < count && pos + 4 <= payload_size; i++) {
        uint32_t elen = wha_get_le32(buf + pos); pos += 4;
        if (elen > payload_size - pos)
            break;

        const char *entry = (const char *)(buf + pos);
        const char *eq = memchr(entry, '=', elen);
        if (eq && eq > entry) {
            size_t klen = (size_t)(eq - entry);
            const char *val_p = eq + 1;
            size_t vlen = elen - klen - 1;

            if (wha_strcasecmp_n(entry, klen, "METADATA_BLOCK_PICTURE") == 0) {
                DemuxParsePicture(p_sys, val_p, vlen);
            } else {
                char *val = malloc(vlen + 1);
                if (val) {
                    memcpy(val, val_p, vlen);
                    val[vlen] = '\0';

                    if      (wha_strcasecmp_n(entry, klen, "TITLE") == 0)
                        vlc_meta_Set(p_sys->p_meta, vlc_meta_Title, val);
                    else if (wha_strcasecmp_n(entry, klen, "ARTIST") == 0)
                        vlc_meta_Set(p_sys->p_meta, vlc_meta_Artist, val);
                    else if (wha_strcasecmp_n(entry, klen, "ALBUM") == 0)
                        vlc_meta_Set(p_sys->p_meta, vlc_meta_Album, val);
                    else if (wha_strcasecmp_n(entry, klen, "ALBUMARTIST") == 0 ||
                             wha_strcasecmp_n(entry, klen, "ALBUM_ARTIST") == 0)
                        vlc_meta_Set(p_sys->p_meta, vlc_meta_AlbumArtist, val);
                    else if (wha_strcasecmp_n(entry, klen, "GENRE") == 0)
                        vlc_meta_Set(p_sys->p_meta, vlc_meta_Genre, val);
                    else if (wha_strcasecmp_n(entry, klen, "DATE") == 0 ||
                             wha_strcasecmp_n(entry, klen, "YEAR") == 0)
                        vlc_meta_Set(p_sys->p_meta, vlc_meta_Date, val);
                    else if (wha_strcasecmp_n(entry, klen, "TRACKNUMBER") == 0 ||
                             wha_strcasecmp_n(entry, klen, "TRACK") == 0)
                        vlc_meta_Set(p_sys->p_meta, vlc_meta_TrackNumber, val);
                    else if (wha_strcasecmp_n(entry, klen, "TRACKTOTAL") == 0 ||
                             wha_strcasecmp_n(entry, klen, "TOTALTRACKS") == 0)
                        vlc_meta_Set(p_sys->p_meta, vlc_meta_TrackTotal, val);
                    else if (wha_strcasecmp_n(entry, klen, "DISCNUMBER") == 0 ||
                             wha_strcasecmp_n(entry, klen, "DISC") == 0)
                        vlc_meta_Set(p_sys->p_meta, vlc_meta_DiscNumber, val);
                    else if (wha_strcasecmp_n(entry, klen, "DISCTOTAL") == 0 ||
                             wha_strcasecmp_n(entry, klen, "TOTALDISCS") == 0)
                        vlc_meta_Set(p_sys->p_meta, vlc_meta_DiscTotal, val);
                    else if (wha_strcasecmp_n(entry, klen, "DESCRIPTION") == 0 ||
                             wha_strcasecmp_n(entry, klen, "COMMENT") == 0)
                        vlc_meta_Set(p_sys->p_meta, vlc_meta_Description, val);
                    else if (wha_strcasecmp_n(entry, klen, "COPYRIGHT") == 0)
                        vlc_meta_Set(p_sys->p_meta, vlc_meta_Copyright, val);
                    else if (wha_strcasecmp_n(entry, klen, "ORGANIZATION") == 0 ||
                             wha_strcasecmp_n(entry, klen, "PUBLISHER") == 0 ||
                             wha_strcasecmp_n(entry, klen, "LABEL") == 0)
                        vlc_meta_Set(p_sys->p_meta, vlc_meta_Publisher, val);
                    else if (wha_strcasecmp_n(entry, klen, "ENCODED_BY") == 0 ||
                             wha_strcasecmp_n(entry, klen, "ENCODER") == 0)
                        vlc_meta_Set(p_sys->p_meta, vlc_meta_EncodedBy, val);
                    else {
                        char *key = malloc(klen + 1);
                        if (key) {
                            memcpy(key, entry, klen);
                            key[klen] = '\0';
                            vlc_meta_AddExtra(p_sys->p_meta, key, val);
                            free(key);
                        }
                    }
                    free(val);
                }
            }
        }
        pos += elen;
    }

    free(buf);
    return VLC_SUCCESS;
}

static int DemuxOpen(vlc_object_t *p_this);
static void DemuxClose(vlc_object_t *p_this);
static int Demux(demux_t *p_demux);
static int DemuxControl(demux_t *p_demux, int i_query, va_list args);

static int DemuxOpen(vlc_object_t *p_this)
{
    demux_t *p_demux = (demux_t *)p_this;
    const uint8_t *p_peek = NULL;

    if (vlc_stream_Peek(p_demux->s, &p_peek, WHA_HEADER_SIZE) < WHA_HEADER_SIZE)
        return VLC_EGENERIC;

    if (memcmp(p_peek, "WHA1", 4) != 0)
        return VLC_EGENERIC;
    if (p_peek[4] != WHA_CONTAINER_VERSION || p_peek[27] != WHA_BLOCK_VERSION)
        return VLC_EGENERIC;

    const uint32_t sr = wha_get_le32(p_peek + 14);
    const uint8_t  ch = p_peek[18];
    if (sr == 0 || sr > 384000 || (ch != 1 && ch != 2))
        return VLC_EGENERIC;

    uint8_t hdr[WHA_HEADER_SIZE];
    if (vlc_stream_Read(p_demux->s, hdr, WHA_HEADER_SIZE) != WHA_HEADER_SIZE)
        return VLC_EGENERIC;

    demux_sys_t *p_sys = calloc(1, sizeof(*p_sys));
    if (!p_sys)
        return VLC_ENOMEM;

    p_sys->sample_rate  = sr;
    p_sys->channels     = ch;
    p_sys->block_count  = wha_get_le32(hdr + 19);
    p_sys->target_kbps  = wha_get_f32le(hdr + 23);
    p_sys->total_frames = wha_get_le32(hdr + 28);

    const float per_ch_kbps = p_sys->target_kbps / (float)ch;
    const float overlap_factor = (per_ch_kbps <= 0.0f) ? (2.0f / 3.0f) : 1.0f;
    p_sys->long_hop  = 2048 - (int)(96.0f * overlap_factor);
    p_sys->short_hop = 1024 - (int)(48.0f * overlap_factor);
    p_sys->blocks_read = 0;
    p_sys->cur_sample  = 0;
    p_sys->preroll_target_sample = -1;
    p_sys->data_offset = WHA_HEADER_SIZE;

    if ((hdr[5] & WHA_FLAG_HAS_METADATA) != 0) {
        hdr[5] &= (uint8_t)~WHA_FLAG_HAS_METADATA;
        if (DemuxReadMetadata(p_demux, p_sys) != VLC_SUCCESS) {
            DemuxFreeMeta(p_sys);
            free(p_sys);
            return VLC_EGENERIC;
        }
    }

    es_format_t fmt;
    es_format_Init(&fmt, AUDIO_ES, VLC_CODEC_WHA);
    fmt.audio.i_rate = sr;
    fmt.audio.i_channels = ch;
    fmt.audio.i_physical_channels = (ch == 1) ? AOUT_CHAN_CENTER : AOUT_CHANS_STEREO;
    if (p_sys->target_kbps > 0.0f)
        fmt.i_bitrate = (int)llroundf(p_sys->target_kbps * 1000.0f);

    fmt.i_extra = WHA_HEADER_SIZE;
    fmt.p_extra = malloc(WHA_HEADER_SIZE);
    if (!fmt.p_extra) {
        es_format_Clean(&fmt);
        DemuxFreeMeta(p_sys);
        free(p_sys);
        return VLC_ENOMEM;
    }
    memcpy(fmt.p_extra, hdr, WHA_HEADER_SIZE);

    p_sys->es = es_out_Add(p_demux->out, &fmt);
    es_format_Clean(&fmt);
    if (!p_sys->es) {
        DemuxFreeMeta(p_sys);
        free(p_sys);
        return VLC_EGENERIC;
    }

    p_demux->p_sys      = p_sys;
    p_demux->pf_demux   = Demux;
    p_demux->pf_control = DemuxControl;

    msg_Dbg(p_demux, "Opened WHA v%u/%u: %u Hz, %u ch, %.1f kbps, %u blocks, %u frames",
            WHA_CONTAINER_VERSION, WHA_BLOCK_VERSION,
            p_sys->sample_rate, p_sys->channels, p_sys->target_kbps,
            p_sys->block_count, p_sys->total_frames);
    return VLC_SUCCESS;
}

static void DemuxClose(vlc_object_t *p_this)
{
    demux_t *p_demux = (demux_t *)p_this;
    DemuxFreeMeta(p_demux->p_sys);
    free(p_demux->p_sys);
    p_demux->p_sys = NULL;
}

static inline mtime_t samples_to_vlc_time(int64_t samples, uint32_t sr)
{
    return (mtime_t)((samples * CLOCK_FREQ) / (int64_t)sr);
}

static int Demux(demux_t *p_demux)
{
    demux_sys_t *p_sys = p_demux->p_sys;

    if (p_sys->block_count > 0 && p_sys->blocks_read >= p_sys->block_count)
        return VLC_DEMUXER_EOF;

    uint8_t hdr_buf[2];
    ssize_t r = vlc_stream_Read(p_demux->s, hdr_buf, 2);
    if (r == 0)
        return VLC_DEMUXER_EOF;
    if (r < 2)
        return VLC_DEMUXER_EGENERIC;

    const uint16_t len16     = wha_get_le16(hdr_buf);
    const int      use_long  = (len16 & 0x8000) == 0;
    const size_t   block_len = (size_t)(len16 & 0x3FFF);

    if (block_len == 0 || block_len >= 0x4000) {
        msg_Err(p_demux, "Invalid WHA block length %zu", block_len);
        return VLC_DEMUXER_EGENERIC;
    }

    block_t *p_block = block_Alloc(2 + block_len);
    if (!p_block)
        return VLC_DEMUXER_EGENERIC;

    p_block->p_buffer[0] = hdr_buf[0];
    p_block->p_buffer[1] = hdr_buf[1];
    if (vlc_stream_Read(p_demux->s, p_block->p_buffer + 2, block_len) != (ssize_t)block_len) {
        block_Release(p_block);
        return VLC_DEMUXER_EOF;
    }

    const int hop = use_long ? p_sys->long_hop : p_sys->short_hop;
    int dur = hop;
    if (p_sys->total_frames > 0 &&
        p_sys->cur_sample < (int64_t)p_sys->total_frames &&
        p_sys->cur_sample + dur > (int64_t)p_sys->total_frames) {
        dur = (int)((int64_t)p_sys->total_frames - p_sys->cur_sample);
    }

    const mtime_t pts = VLC_TS_0 + samples_to_vlc_time(p_sys->cur_sample, p_sys->sample_rate);
    const mtime_t len = samples_to_vlc_time(dur, p_sys->sample_rate);

    p_block->i_pts    = pts;
    p_block->i_dts    = pts;
    p_block->i_length = len;
    if (p_sys->blocks_read == 0)
        p_block->i_flags |= BLOCK_FLAG_TYPE_I;

    /* During a seek, mark blocks prior to the target as PREROLL so the decoder
       rebuilds exact CABAC/predictor state while VLC suppresses audio output
       until the target timestamp is reached. */
    if (p_sys->preroll_target_sample >= 0) {
        if (p_sys->cur_sample + hop <= p_sys->preroll_target_sample) {
            p_block->i_flags |= BLOCK_FLAG_PREROLL;
        } else {
            p_sys->preroll_target_sample = -1;
        }
    }

    es_out_SetPCR(p_demux->out, p_block->i_dts);
    es_out_Send(p_demux->out, p_sys->es, p_block);

    p_sys->cur_sample += hop;
    p_sys->blocks_read++;
    return VLC_DEMUXER_SUCCESS;
}

static int DemuxSeekToSample(demux_t *p_demux, int64_t target_sample)
{
    demux_sys_t *p_sys = p_demux->p_sys;

    if (target_sample < 0)
        target_sample = 0;
    if (p_sys->total_frames > 0 && target_sample > (int64_t)p_sys->total_frames)
        target_sample = (int64_t)p_sys->total_frames;

    /* WHA uses inter-block prediction (pred_state + CABAC), so rewind cleanly
       to block 0 and let the decoder preroll up to target_sample. */
    if (vlc_stream_Seek(p_demux->s, p_sys->data_offset) != VLC_SUCCESS)
        return VLC_EGENERIC;

    p_sys->blocks_read = 0;
    p_sys->cur_sample  = 0;
    p_sys->preroll_target_sample = target_sample;

    es_out_Control(p_demux->out, ES_OUT_SET_NEXT_DISPLAY_TIME,
                   VLC_TS_0 + samples_to_vlc_time(target_sample, p_sys->sample_rate));
    return VLC_SUCCESS;
}

static int DemuxControl(demux_t *p_demux, int i_query, va_list args)
{
    demux_sys_t *p_sys = p_demux->p_sys;

    switch (i_query) {
    case DEMUX_GET_LENGTH: {
        int64_t *pi_len = va_arg(args, int64_t *);
        if (p_sys->total_frames > 0) {
            *pi_len = samples_to_vlc_time(p_sys->total_frames, p_sys->sample_rate);
            return VLC_SUCCESS;
        }
        *pi_len = 0;
        return VLC_SUCCESS;
    }
    case DEMUX_GET_TIME: {
        int64_t *pi_time = va_arg(args, int64_t *);
        int64_t cur = p_sys->cur_sample;
        if (p_sys->total_frames > 0 && cur > (int64_t)p_sys->total_frames)
            cur = (int64_t)p_sys->total_frames;
        *pi_time = samples_to_vlc_time(cur, p_sys->sample_rate);
        return VLC_SUCCESS;
    }
    case DEMUX_GET_POSITION: {
        double *pf = va_arg(args, double *);
        if (p_sys->total_frames > 0) {
            double pos = (double)p_sys->cur_sample / (double)p_sys->total_frames;
            if (pos > 1.0) pos = 1.0;
            if (pos < 0.0) pos = 0.0;
            *pf = pos;
            return VLC_SUCCESS;
        }
        uint64_t sz = stream_Size(p_demux->s);
        if (sz > p_sys->data_offset) {
            uint64_t off = vlc_stream_Tell(p_demux->s);
            *pf = (off > p_sys->data_offset)
                  ? (double)(off - p_sys->data_offset) / (double)(sz - p_sys->data_offset)
                  : 0.0;
        } else {
            *pf = 0.0;
        }
        return VLC_SUCCESS;
    }
    case DEMUX_GET_META: {
        vlc_meta_t *p_meta = va_arg(args, vlc_meta_t *);
        if (!p_sys->p_meta)
            return VLC_EGENERIC;
        vlc_meta_Merge(p_meta, p_sys->p_meta);
        return VLC_SUCCESS;
    }
    case DEMUX_HAS_UNSUPPORTED_META: {
        bool *pb = va_arg(args, bool *);
        *pb = false;
        return VLC_SUCCESS;
    }
    case DEMUX_GET_ATTACHMENTS: {
        input_attachment_t ***ppp_attach = va_arg(args, input_attachment_t ***);
        int *pi_int = va_arg(args, int *);
        if (p_sys->num_attachments <= 0)
            return VLC_EGENERIC;
        *ppp_attach = malloc((size_t)p_sys->num_attachments * sizeof(input_attachment_t *));
        if (!*ppp_attach)
            return VLC_ENOMEM;
        *pi_int = p_sys->num_attachments;
        for (int i = 0; i < p_sys->num_attachments; i++)
            (*ppp_attach)[i] = vlc_input_attachment_Duplicate(p_sys->attachments[i]);
        return VLC_SUCCESS;
    }
    case DEMUX_SET_TIME: {
        int64_t i_time = va_arg(args, int64_t);
        int64_t target = (i_time * (int64_t)p_sys->sample_rate) / CLOCK_FREQ;
        return DemuxSeekToSample(p_demux, target);
    }
    case DEMUX_SET_POSITION: {
        double f = va_arg(args, double);
        if (p_sys->total_frames == 0)
            return VLC_EGENERIC;
        if (f < 0.0) f = 0.0;
        if (f > 1.0) f = 1.0;
        int64_t target = (int64_t)(f * (double)p_sys->total_frames);
        return DemuxSeekToSample(p_demux, target);
    }
    default:
        return demux_vaControlHelper(p_demux->s, (int64_t)p_sys->data_offset, -1,
                                     (int64_t)llroundf(p_sys->target_kbps * 1000.0f),
                                     1, i_query, args);
    }
}

/* =========================================================================
 * 2. WHA Audio Decoder (VLC_CODEC_WHA -> VLC_CODEC_FL32)
 * ========================================================================= */

struct decoder_sys_t {
    WhaDecoder *dec;
    date_t      end_date;
    int         channels;
    uint32_t    sample_rate;
};

static int DecOpen(vlc_object_t *p_this);
static void DecClose(vlc_object_t *p_this);
static int DecDecode(decoder_t *p_dec, block_t *p_block);
static void DecFlush(decoder_t *p_dec);

static int DecOpen(vlc_object_t *p_this)
{
    decoder_t *p_dec = (decoder_t *)p_this;

    if (p_dec->fmt_in.i_codec != VLC_CODEC_WHA)
        return VLC_EGENERIC;

    if (!p_dec->fmt_in.p_extra || p_dec->fmt_in.i_extra < WHA_HEADER_SIZE) {
        msg_Err(p_dec, "Missing or truncated WHA1 extradata (%d bytes)",
                p_dec->fmt_in.i_extra);
        return VLC_EGENERIC;
    }

    WhaDecoderConfig cfg;
    wha_decoder_config_default(&cfg);

    const float w0 = var_InheritFloat(p_dec, "wha-sbr-w0");
    const float w1 = var_InheritFloat(p_dec, "wha-sbr-w1");
    if (w0 > 0.0f && w1 > 0.0f) {
        cfg.sbr_override = 1;
        cfg.sbr_w0       = w0;
        cfg.sbr_w1       = w1;
    }

    WhaDecoder *dec = wha_decoder_create((const uint8_t *)p_dec->fmt_in.p_extra,
                                         (size_t)p_dec->fmt_in.i_extra, &cfg);
    if (!dec) {
        msg_Err(p_dec, "Failed to initialize libwha decoder");
        return VLC_EGENERIC;
    }

    decoder_sys_t *p_sys = calloc(1, sizeof(*p_sys));
    if (!p_sys) {
        wha_decoder_destroy(dec);
        return VLC_ENOMEM;
    }

    p_sys->dec         = dec;
    p_sys->sample_rate = wha_decoder_get_sample_rate(dec);
    p_sys->channels    = wha_decoder_get_channels(dec);

    p_dec->fmt_out.i_codec                  = VLC_CODEC_FL32;
    p_dec->fmt_out.audio.i_format           = VLC_CODEC_FL32;
    p_dec->fmt_out.audio.i_rate             = p_sys->sample_rate;
    p_dec->fmt_out.audio.i_channels         = (uint8_t)p_sys->channels;
    p_dec->fmt_out.audio.i_physical_channels =
        (p_sys->channels == 1) ? AOUT_CHAN_CENTER : AOUT_CHANS_STEREO;

    date_Init(&p_sys->end_date, p_sys->sample_rate, 1);
    date_Set(&p_sys->end_date, 0);

    if (decoder_UpdateAudioFormat(p_dec) != 0) {
        wha_decoder_destroy(dec);
        free(p_sys);
        return VLC_EGENERIC;
    }

    p_dec->p_sys     = p_sys;
    p_dec->pf_decode = DecDecode;
    p_dec->pf_flush  = DecFlush;

    msg_Dbg(p_dec, "Initialized WHA float32 decoder: %u Hz, %d ch, %.1f kbps",
            p_sys->sample_rate, p_sys->channels, wha_decoder_get_bitrate_kbps(dec));
    return VLC_SUCCESS;
}

static void DecClose(vlc_object_t *p_this)
{
    decoder_t *p_dec = (decoder_t *)p_this;
    decoder_sys_t *p_sys = p_dec->p_sys;

    if (p_sys) {
        if (p_sys->dec)
            wha_decoder_destroy(p_sys->dec);
        free(p_sys);
        p_dec->p_sys = NULL;
    }
}

static void DecFlush(decoder_t *p_dec)
{
    decoder_sys_t *p_sys = p_dec->p_sys;
    if (!p_sys)
        return;

    wha_decoder_reset(p_sys->dec);
    date_Set(&p_sys->end_date, 0);
}

static void DecDrainOutput(decoder_t *p_dec, uint32_t out_flags)
{
    decoder_sys_t *p_sys = p_dec->p_sys;
    const float *pcm = NULL;
    size_t nframes = 0;

    while (wha_decoder_receive_pcm(p_sys->dec, &pcm, &nframes) == WHA_OK && nframes > 0) {
        block_t *p_out = decoder_NewAudioBuffer(p_dec, (int)nframes);
        if (!p_out)
            break;

        memcpy(p_out->p_buffer, pcm, nframes * (size_t)p_sys->channels * sizeof(float));
        p_out->i_nb_samples = (unsigned)nframes;
        p_out->i_pts        = date_Get(&p_sys->end_date);
        p_out->i_length     = date_Increment(&p_sys->end_date, (uint32_t)nframes) - p_out->i_pts;
        p_out->i_flags     |= out_flags;

        decoder_QueueAudio(p_dec, p_out);
    }
}

static int DecDecode(decoder_t *p_dec, block_t *p_block)
{
    decoder_sys_t *p_sys = p_dec->p_sys;

    if (p_block == NULL) {
        /* Drain OLA + POW tail at EOF */
        wha_decoder_send_packet(p_sys->dec, NULL, 0);
        DecDrainOutput(p_dec, 0);
        return VLCDEC_SUCCESS;
    }

    if (p_block->i_flags & (BLOCK_FLAG_DISCONTINUITY | BLOCK_FLAG_CORRUPTED)) {
        DecFlush(p_dec);
        if (p_block->i_flags & BLOCK_FLAG_CORRUPTED) {
            block_Release(p_block);
            return VLCDEC_SUCCESS;
        }
    }

    if (p_block->i_pts > VLC_TS_INVALID && date_Get(&p_sys->end_date) == 0)
        date_Set(&p_sys->end_date, p_block->i_pts);

    const uint32_t preroll_flag = (p_block->i_flags & BLOCK_FLAG_PREROLL);

    int st = wha_decoder_send_packet(p_sys->dec, p_block->p_buffer, p_block->i_buffer);
    block_Release(p_block);

    if (st < 0) {
        msg_Warn(p_dec, "WHA packet decode error (%d)", st);
        return VLCDEC_SUCCESS;
    }

    DecDrainOutput(p_dec, preroll_flag);
    return VLCDEC_SUCCESS;
}

/* =========================================================================
 * Module Descriptor
 * ========================================================================= */

#define SBR_W0_TEXT "SBR spectral shape weight W0 override"
#define SBR_W0_LONGTEXT "Override container SBR shape weight W0 (0 = use container value)."
#define SBR_W1_TEXT "SBR spectral shape weight W1 override"
#define SBR_W1_LONGTEXT "Override container SBR shape weight W1 (0 = use container value)."

vlc_module_begin()
    set_shortname("WHA")
    set_description("WHA (Wavelet Hierarchical Audio) audio decoder")
    set_capability("audio decoder", 200)
    set_category(CAT_INPUT)
    set_subcategory(SUBCAT_INPUT_ACODEC)
    add_shortcut("wha")
    add_float("wha-sbr-w0", 0.0f, SBR_W0_TEXT, SBR_W0_LONGTEXT, true)
    add_float("wha-sbr-w1", 0.0f, SBR_W1_TEXT, SBR_W1_LONGTEXT, true)
    set_callbacks(DecOpen, DecClose)

    add_submodule()
        set_description("WHA (Wavelet Hierarchical Audio) container demuxer")
        set_capability("demux", 200)
        set_category(CAT_INPUT)
        set_subcategory(SUBCAT_INPUT_DEMUX)
        add_shortcut("wha")
        set_callbacks(DemuxOpen, DemuxClose)
vlc_module_end()
