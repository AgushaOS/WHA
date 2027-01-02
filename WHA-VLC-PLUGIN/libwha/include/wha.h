#ifndef WHA_H
#define WHA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(WHA_STATIC)
#define WHA_API
#elif defined(_WIN32)
#define WHA_API __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define WHA_API __attribute__((visibility("default")))
#else
#define WHA_API
#endif

#define WHA_HEADER_SIZE             32
#define WHA_CONTAINER_VERSION       30
#define WHA_BLOCK_VERSION           44
#define WHA_MAX_BITRATE_KBPS        452.0f
#define WHA_DEFAULT_BITRATE_KBPS    128.0f
#define WHA_MAX_BLOCK_PAYLOAD       0x3FFF
#define WHA_MAX_PACKET_SIZE         (2 + WHA_MAX_BLOCK_PAYLOAD)

/* Coding flags stored in byte 5 of the 32-byte WHA1 header */
#define WHA_FLAG_SPEED_MODE         0x01
#define WHA_FLAG_NO_MS              0x02
#define WHA_FLAG_NO_IS              0x04
#define WHA_FLAG_NO_SBR             0x08
#define WHA_FLAG_BLOCK_MODE_SHIFT   4
#define WHA_FLAG_BLOCK_MODE_MASK    0x30
#define WHA_FLAG_HAS_METADATA       0x40

/* Optional OpusTags-style VorbisComment chunk immediately following the 32-byte
   WHA1 header when WHA_FLAG_HAS_METADATA is set in coding_flags:
     [8 bytes "WHATags\0"][uint32_t LE payload_size][VorbisComment body] */
#define WHA_TAGS_MAGIC              "WHATags"
#define WHA_TAGS_MAGIC_SIZE         8
#define WHA_TAGS_HEADER_SIZE        12
#define WHA_TAGS_MAX_SIZE           (64u * 1024u * 1024u)

#define WHA_BLOCK_MODE_AUTO         0
#define WHA_BLOCK_MODE_LONG_ONLY    1
#define WHA_BLOCK_MODE_SHORT_ONLY   2

/* Return / status codes */
#define WHA_OK                      0
#define WHA_EAGAIN                  1
#define WHA_EOF                     2
#define WHA_EINVAL                 -1
#define WHA_ENOMEM                 -2
#define WHA_ECORRUPT               -3
#define WHA_EINTERNAL              -4

typedef struct WhaEncoder WhaEncoder;
typedef struct WhaDecoder WhaDecoder;

typedef struct WhaEncoderConfig {
    uint32_t sample_rate;
    int      channels;          /* 1 (mono) or 2 (stereo) */
    float    bitrate_kbps;      /* <= 0 uses default (128), max 452 */
    int      speed_mode;        /* 0 = quality (default), 1 = speed (disable POW) */
    int      block_mode;        /* WHA_BLOCK_MODE_AUTO / LONG_ONLY / SHORT_ONLY */
    int      enable_ms;         /* 1 = enabled (default), 0 = disabled */
    int      enable_is;         /* 1 = enabled (default), 0 = disabled */
    int      enable_sbr;        /* 1 = enabled (default), 0 = disabled */
    int      is_base;           /* -1 = adaptive (default), 0 = off, >0 = fixed */
    float    sbr_w0;            /* default 1.0f */
    float    sbr_w1;            /* default 9.0f */
} WhaEncoderConfig;

typedef struct WhaPacket {
    const uint8_t *data;        /* 2-byte LE block header + payload */
    size_t         size;        /* total bytes in data */
    int64_t        pts;         /* start frame index (in samples) */
    int            duration;    /* duration in samples (exact on tail block) */
    int            hop;         /* nominal WHA hop size (976 or 1952) */
    int            is_long;     /* 1 = long (2048), 0 = short (1024) */
    int            is_full;     /* 1 = full block, 0 = partial tail block */
    int            discard_padding; /* trailing OLA padding samples to discard on final block, else 0 */
} WhaPacket;

typedef struct WhaDecoderConfig {
    int   sbr_override;         /* 0 = use header SBR weights, 1 = override */
    float sbr_w0;
    float sbr_w1;
} WhaDecoderConfig;

/* Encoder API */
WHA_API void        wha_encoder_config_default(WhaEncoderConfig *cfg);
WHA_API WhaEncoder *wha_encoder_create(const WhaEncoderConfig *cfg);
WHA_API void        wha_encoder_destroy(WhaEncoder *enc);

/* Write the 32-byte WHA1 container/extradata header. */
WHA_API int         wha_encoder_get_header(const WhaEncoder *enc,
                                           uint8_t out_header[WHA_HEADER_SIZE]);

/* Feed interleaved float32 PCM samples (num_frames * channels floats).
   Pass pcm == NULL (or num_frames == 0) to enter EOF / flush mode. */
WHA_API int         wha_encoder_send_pcm(WhaEncoder *enc,
                                         const float *pcm,
                                         size_t num_frames);

/* Pull the next encoded WHA block packet.
   pkt->data remains valid until the next call on enc. */
WHA_API int         wha_encoder_receive_packet(WhaEncoder *enc,
                                               WhaPacket *pkt);

WHA_API uint32_t    wha_encoder_get_block_count(const WhaEncoder *enc);
WHA_API uint64_t    wha_encoder_get_total_frames(const WhaEncoder *enc);

/* Decoder API */
WHA_API void        wha_decoder_config_default(WhaDecoderConfig *cfg);
WHA_API WhaDecoder *wha_decoder_create(const uint8_t *header,
                                       size_t header_size,
                                       const WhaDecoderConfig *cfg);
WHA_API void        wha_decoder_destroy(WhaDecoder *dec);
WHA_API int         wha_decoder_reset(WhaDecoder *dec);

/* Feed one WHA block packet (2-byte LE block header + payload).
   Pass data == NULL or size == 0 to signal EOF and flush OLA + POW tail. */
WHA_API int         wha_decoder_send_packet(WhaDecoder *dec,
                                            const uint8_t *data,
                                            size_t size);

/* Pull decoded interleaved float32 PCM frames.
   *out_pcm remains valid until the next call on dec. */
WHA_API int         wha_decoder_receive_pcm(WhaDecoder *dec,
                                            const float **out_pcm,
                                            size_t *out_frames);

WHA_API size_t      wha_decoder_pending_frames(const WhaDecoder *dec);

WHA_API uint32_t    wha_decoder_get_sample_rate(const WhaDecoder *dec);
WHA_API int         wha_decoder_get_channels(const WhaDecoder *dec);
WHA_API float       wha_decoder_get_bitrate_kbps(const WhaDecoder *dec);
WHA_API uint32_t    wha_decoder_get_total_frames(const WhaDecoder *dec);
WHA_API uint8_t     wha_decoder_get_coding_flags(const WhaDecoder *dec);

#ifdef __cplusplus
}
#endif

#endif /* WHA_H */
