/*
 * libwha streaming decoder — wraps WHA decoder/ internals with a C API.
 * Compiled with the exact performance flags from setup.sh.
 */

/* Pre-include all standard / system headers at global scope so that
   including decoder/ headers inside an isolated namespace causes zero ODR
   conflicts with wha_encoder.cpp (even under -flto=auto). */
#include <bits/stdc++.h>
#include <immintrin.h>
#include <fftw3.h>
#ifdef __linux__
#include <unistd.h>
#endif

#include "wha.h"
#include "wha_internal.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace wha_dec_detail {

#include "wavelet.h"
#include "entropy_decoder.h"
#include "dequantize.h"
#include "joint_stereo.h"
#include "postfilter.h"
#include "pred_state.h"
#include "codec_utils.h"
#include "sbr_decode.h"
#include "overlap_add.h"
#include "pow_filter.h"
#include "table.h"
#include "kidx_huff.h"
#include "entropy_models.h"

static constexpr int IS_TBL_LO = -7;
static constexpr int IS_TBL_HI =  7;

static inline int span_quad_pos_bits(int nq) {
    int b = 0;
    int v = nq - 1;
    while (v > 0) { ++b; v >>= 1; }
    return b;
}

struct PairHuffLutEntry {
    int8_t  v0;
    int8_t  v1;
    uint8_t len;
    uint8_t pad;
};

struct QuadHuffEntry {
    uint8_t symbol;
    uint8_t length;
};

static PairHuffLutEntry g_huff_pair_lut[1 << PAIR_HUFF_MAX_LEN];
static PairHuffLutEntry g_huff_pair25_lut[PAIR25_HUFF_TABLES][1 << PAIR25_HUFF_MAX_LEN];
static PairHuffLutEntry g_huff_pair49_lut[PAIR49_HUFF_TABLES][1 << PAIR49_HUFF_MAX_LEN];
static QuadHuffEntry    g_quad_lut[QUAD_HUFF_TABLES][1 << QUAD_HUFF_MAX_LEN];
static int8_t           g_quad_sym_vals[81][4];

static HuffLutEntry8 g_kidx_lut[KIDX_COEFF_HUFF_SLOTS][1 << KIDX_HUFF_MAX_LEN];
static HuffLutEntry8 g_wpt_lut[WPT_COEFF_HUFF_SLOTS][1 << 9];

static inline void fill_prefix_lut_dyn(HuffLutEntry8* lut, int bits, int sym, int code, int len) {
    const int prefix = code << (bits - len);
    const int cnt = 1 << (bits - len);
    for (int s = 0; s < cnt; ++s) {
        lut[prefix + s].symbol = static_cast<int8_t>(sym);
        lut[prefix + s].length = static_cast<uint8_t>(len);
    }
}

static void build_huffman_luts()
{
    static std::once_flag once;
    std::call_once(once, []() {
        std::memset(g_kidx_lut, 0, sizeof(g_kidx_lut));
        for (int s = 0; s < KIDX_COEFF_HUFF_SLOTS; ++s) {
            for (int i = KIDX_HUFF_SLOT_OFF[s]; i < KIDX_HUFF_SLOT_OFF[s + 1]; ++i) {
                const KidxHuffSym& e = KIDX_COEFF_HUFF_SYMS[i];
                fill_prefix_lut_dyn(g_kidx_lut[s], KIDX_HUFF_MAX_LEN, e.sym, e.code, e.len);
            }
        }

        std::memset(g_wpt_lut, 0, sizeof(g_wpt_lut));
        for (int slot = 0; slot < WPT_COEFF_HUFF_SLOTS; ++slot) {
            const WptHuffSlotDesc& d = WPT_COEFF_HUFF_SLOT[slot];
            for (int sym = d.lo; sym <= d.hi; ++sym) {
                const int idx = d.offset + (sym - d.lo);
                const int len = WPT_COEFF_HUFF_LEN[idx];
                if (len > 0)
                    fill_prefix_lut_dyn(g_wpt_lut[slot], d.max_len, sym, WPT_COEFF_HUFF_CODE[idx], len);
            }
        }

        std::memset(g_huff_pair_lut, 0, sizeof(g_huff_pair_lut));
        for (int i = 0; i < 9; ++i) {
            const int len = PAIR_HUFF_LEN[i];
            const int prefix = static_cast<int>(PAIR_HUFF_CODE[i]) << (PAIR_HUFF_MAX_LEN - len);
            const int cnt = 1 << (PAIR_HUFF_MAX_LEN - len);
            const int8_t v0 = static_cast<int8_t>(i / 3 - 1);
            const int8_t v1 = static_cast<int8_t>(i % 3 - 1);
            for (int s = 0; s < cnt; ++s) {
                g_huff_pair_lut[prefix + s] = { v0, v1, static_cast<uint8_t>(len), 0 };
            }
        }

        for (int sym = 0; sym < 81; ++sym) {
            g_quad_sym_vals[sym][0] = static_cast<int8_t>((sym / 27) - 1);
            g_quad_sym_vals[sym][1] = static_cast<int8_t>(((sym / 9) % 3) - 1);
            g_quad_sym_vals[sym][2] = static_cast<int8_t>(((sym / 3) % 3) - 1);
            g_quad_sym_vals[sym][3] = static_cast<int8_t>((sym % 3) - 1);
        }

        std::memset(g_quad_lut, 0, sizeof(g_quad_lut));
        for (int t = 0; t < QUAD_HUFF_TABLES; ++t) {
            for (int sym = 0; sym < 81; ++sym) {
                const int l = QUAD_HUFF_LEN[t][sym];
                const int c = QUAD_HUFF_CODE[t][sym];
                const int first = c << (QUAD_HUFF_MAX_LEN - l);
                const int cnt = 1 << (QUAD_HUFF_MAX_LEN - l);
                for (int k = 0; k < cnt; ++k)
                    g_quad_lut[t][first + k] = { static_cast<uint8_t>(sym), static_cast<uint8_t>(l) };
            }
        }

        std::memset(g_huff_pair25_lut, 0, sizeof(g_huff_pair25_lut));
        for (int t = 0; t < PAIR25_HUFF_TABLES; ++t) {
            for (int i = 0; i < 25; ++i) {
                const int len = PAIR25_HUFF_LEN[t][i];
                const int prefix = static_cast<int>(PAIR25_HUFF_CODE[t][i]) << (PAIR25_HUFF_MAX_LEN - len);
                const int cnt = 1 << (PAIR25_HUFF_MAX_LEN - len);
                const int8_t v0 = static_cast<int8_t>(i / 5 - 2);
                const int8_t v1 = static_cast<int8_t>(i % 5 - 2);
                for (int s = 0; s < cnt; ++s) {
                    g_huff_pair25_lut[t][prefix + s] = { v0, v1, static_cast<uint8_t>(len), 0 };
                }
            }
        }

        std::memset(g_huff_pair49_lut, 0, sizeof(g_huff_pair49_lut));
        for (int t = 0; t < PAIR49_HUFF_TABLES; ++t) {
            for (int i = 0; i < 49; ++i) {
                const int len = PAIR49_HUFF_LEN[t][i];
                const int prefix = static_cast<int>(PAIR49_HUFF_CODE[t][i]) << (PAIR49_HUFF_MAX_LEN - len);
                const int cnt = 1 << (PAIR49_HUFF_MAX_LEN - len);
                const int8_t v0 = static_cast<int8_t>(i / 7 - 3);
                const int8_t v1 = static_cast<int8_t>(i % 7 - 3);
                for (int s = 0; s < cnt; ++s) {
                    g_huff_pair49_lut[t][prefix + s] = { v0, v1, static_cast<uint8_t>(len), 0 };
                }
            }
        }
    });
}

struct ParamHuffDec {
    HuffDec<HUFF_LONG_LEN> scale[SCALE_MODES][HUFF_CTX];
    HuffDec<9>             mode_ms;
    HuffDec<9>             active;
    ParamHuffDec() {
        for (int m = 0; m < SCALE_MODES; ++m)
            for (int c = 0; c < HUFF_CTX; ++c) scale[m][c].build(SCALE_HUFF_LEN[m][c]);
        mode_ms.build(MODE_MS_HUFF_LEN);
        active.build(ACTIVE_HUFF_LEN);
    }
};
static const ParamHuffDec g_param_huff;

template <int BITS>
static inline int huff_decode(BitReaderMSB& r, const HuffDec<BITS>& t) {
    const uint16_t e = t.e[r.peek_bits(BITS)];
    if (__builtin_expect((e >> 8) == 0, 0))
        throw std::runtime_error("Invalid parameter Huffman code");
    r.skip_bits(e >> 8);
    return e & 0xFF;
}

static inline int huffman_decode_active(BitReaderMSB& r) {
    return huff_decode(r, g_param_huff.active);
}

static inline int huffman_decode_mode_ms(BitReaderMSB& r) {
    return huff_decode(r, g_param_huff.mode_ms);
}

static inline void decode_huffman_pair_vec(BitReaderMSB& r, int32_t* out, int n) {
    r.decode_pair_lut_vec<PAIR_HUFF_MAX_LEN>(g_huff_pair_lut, out, n);
}

static inline void decode_huffman_quad_vec(BitReaderMSB& r, int tbl_idx, int32_t* out, int n) {
    r.decode_quad_flat_vec<QUAD_HUFF_MAX_LEN>(g_quad_lut[tbl_idx], g_quad_sym_vals, out, n);
}

static inline void decode_huffman_span_quad_vec(BitReaderMSB& r, int32_t* out, int n) {
    if (n <= 0) return;
    std::memset(out, 0, static_cast<size_t>(n) * sizeof(int32_t));
    const int nq = (n + 3) >> 2;
    const int pb = span_quad_pos_bits(nq);
    int first = 0, last = 0;
    if (pb > 0) {
        first = static_cast<int>(r.read_bits(pb));
        last  = static_cast<int>(r.read_bits(pb));
    }
    if (first > last) return;
    if (last >= nq)
        throw std::runtime_error("Invalid span-quad bounds");
    const int start = first << 2;
    const int span_samples = std::min(n - start, (last - first + 1) << 2);
    decode_huffman_quad_vec(r, 3, out + start, span_samples);
}

static inline void decode_huffman_pair25_vec(BitReaderMSB& r, int tbl_idx, int32_t* out, int n) {
    r.decode_pair_lut_vec<PAIR25_HUFF_MAX_LEN>(g_huff_pair25_lut[tbl_idx], out, n);
}

static inline void decode_huffman_span_pair25_vec(BitReaderMSB& r, int32_t* out, int n) {
    if (n <= 0) return;
    std::memset(out, 0, static_cast<size_t>(n) * sizeof(int32_t));
    const int np = (n + 1) >> 1;
    const int pb = span_quad_pos_bits(np);
    int first = 0, last = 0;
    if (pb > 0) {
        first = static_cast<int>(r.read_bits(pb));
        last  = static_cast<int>(r.read_bits(pb));
    }
    if (first > last) return;
    if (last >= np)
        throw std::runtime_error("Invalid span-pair25 bounds");
    const int start = first << 1;
    const int span_samples = std::min(n - start, (last - first + 1) << 1);
    decode_huffman_pair25_vec(r, 3, out + start, span_samples);
}

static inline void decode_huffman_pair49_vec(BitReaderMSB& r, int tbl_idx, int32_t* out, int n) {
    r.decode_pair_lut_vec<PAIR49_HUFF_MAX_LEN>(g_huff_pair49_lut[tbl_idx], out, n);
}

static inline void decode_kidx_huff_vec(BitReaderMSB& r, size_t n, int slot,
                                        std::vector<uint32_t>& out) {
    out.resize(n);
    if (!r.decode_kidx_lut_vec<KIDX_HUFF_MAX_LEN>(g_kidx_lut[slot], out.data(), n))
        throw std::runtime_error("Invalid kidx Huffman code");
}

static inline void decode_wpt_huff_vec(BitReaderMSB& r, int slot,
                                       int32_t* out, int n) {
    const HuffLutEntry8* lut = g_wpt_lut[slot];
    switch (WPT_COEFF_HUFF_SLOT[slot].max_len) {
        case 3: r.decode_huff_lut_vec<3>(lut, out, n); break;
        case 4: r.decode_huff_lut_vec<4>(lut, out, n); break;
        case 5: r.decode_huff_lut_vec<5>(lut, out, n); break;
        case 6: r.decode_huff_lut_vec<6>(lut, out, n); break;
        case 7: r.decode_huff_lut_vec<7>(lut, out, n); break;
        case 8: r.decode_huff_lut_vec<8>(lut, out, n); break;
        default: r.decode_huff_lut_vec<9>(lut, out, n); break;
    }
}

struct WindowCache {
    std::vector<float> window, window_sq;
    int bs = 0, lo = -1, ro = -1;
};

struct DecoderImpl {
    uint8_t  coding_flags = 0;
    float    sbr_w0 = 1.0f;
    float    sbr_w1 = 9.0f;
    uint32_t sr = 44100;
    int      num_channels = 2;
    uint32_t block_count = 0;
    float    target_kbps = 128.0f;
    uint32_t total_frames = 0;

    bool speed_mode = false;
    bool enable_ms  = true;
    bool enable_is  = true;
    bool enable_sbr = true;
    int  block_mode = 0;
    bool stereo     = true;

    float overlap_factor = 1.0f;
    float step_multiplier = 1.0f;

    PWPT wpt;
    ModeState long_state, short_state;
    CabacState cabac;
    std::unique_ptr<PowCodec> pow_dec;
    std::unique_ptr<SpectralFloorPostProcessor> postproc;

    /* Compact direct-OLA tail buffer: only the right_overlap (<= 96 frames)
       overlaps with the next block; the flat middle (95% of each block) has
       window == 1.0f and is written directly without accum/weight/division. */
    alignas(32) float ola_tail_accum[96 * 2] = {};
    alignas(32) float ola_tail_weight[96] = {};
    int ola_tail_len = 0;

    std::vector<int> band_shapes_long;
    std::vector<int> band_shapes_short;
    WindowCache win_long, win_short;

    std::vector<uint8_t> mode_ms, active0, active1;
    std::vector<std::array<float, 4>> is_r;
    std::vector<std::array<bool, 4>>  is_inv;
    std::vector<uint8_t> is_use_segmented;
    std::vector<float> steps0, steps1;
    std::vector<std::vector<int32_t>> quant0, quant1;
    std::vector<std::vector<float>>   ch0_bands, ch1_bands;
    std::vector<std::vector<float>>   recon_chs;

    SBRDecodeResult sbr;
    std::vector<std::vector<float>> sbr_carrier;
    std::vector<uint8_t> sbr_mode;
    std::vector<int> idx_list_scratch;
    std::vector<uint32_t> k_sub_vals0, k_sub_vals1, kidx_changed_scratch;
    std::vector<uint8_t> kidx_reuse_scratch;

    std::vector<float> ola_buf;
    std::vector<float> pow_buf;
    std::vector<float> pcm_pending;
    std::vector<float> pcm_view;

    uint32_t bi = 0;
    int prev_block_size = 1024;
    uint64_t frames_emitted = 0;
    bool eof = false;

    DecoderImpl(const uint8_t *hdr, size_t hdr_size, const WhaDecoderConfig *cfg) {
        build_huffman_luts();

        if (!hdr || hdr_size < WHA_HEADER_SIZE)
            throw std::runtime_error("WHA header too short");
        if (hdr[0] != 'W' || hdr[1] != 'H' || hdr[2] != 'A' || hdr[3] != '1')
            throw std::runtime_error("Invalid WHA magic");
        if (hdr[4] != WHA_CONTAINER_VERSION)
            throw std::runtime_error("Unsupported WHA container version");
        if (hdr[27] != WHA_BLOCK_VERSION)
            throw std::runtime_error("Unsupported WHA block format version");

        auto get_u32 = [](const uint8_t *p) -> uint32_t {
            return static_cast<uint32_t>(p[0])
                 | (static_cast<uint32_t>(p[1]) << 8)
                 | (static_cast<uint32_t>(p[2]) << 16)
                 | (static_cast<uint32_t>(p[3]) << 24);
        };
        auto get_f32 = [&](const uint8_t *p) -> float {
            uint32_t u = get_u32(p);
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            return f;
        };

        coding_flags = hdr[5];
        float container_sbr_w0 = get_f32(hdr + 6);
        float container_sbr_w1 = get_f32(hdr + 10);
        sr           = get_u32(hdr + 14);
        num_channels = static_cast<int>(hdr[18]);
        block_count  = get_u32(hdr + 19);
        target_kbps  = get_f32(hdr + 23);
        total_frames = get_u32(hdr + 28);

        if (sr == 0 || num_channels < 1 || num_channels > 2)
            throw std::runtime_error("Invalid WHA audio parameters");

        speed_mode = (coding_flags & WHA_FLAG_SPEED_MODE) != 0;
        enable_ms  = (coding_flags & WHA_FLAG_NO_MS) == 0;
        enable_is  = (coding_flags & WHA_FLAG_NO_IS) == 0;
        enable_sbr = (coding_flags & WHA_FLAG_NO_SBR) == 0;
        block_mode = (coding_flags >> WHA_FLAG_BLOCK_MODE_SHIFT) & 0x03;
        stereo     = (num_channels == 2);

        if (cfg && cfg->sbr_override) {
            sbr_w0 = cfg->sbr_w0;
            sbr_w1 = cfg->sbr_w1;
        } else {
            sbr_w0 = container_sbr_w0;
            sbr_w1 = container_sbr_w1;
        }

        const float per_channel_kbps = target_kbps / static_cast<float>(num_channels);
        overlap_factor  = (per_channel_kbps <= 0.0f) ? (2.0f / 3.0f) : 1.0f;
        step_multiplier = (per_channel_kbps < 96.0f) ? 16.0f : 1.0f;

        band_shapes_long  = compute_band_shapes(2048, 5);
        band_shapes_short = compute_band_shapes(1024, 4);

        quant0.reserve(32); quant1.reserve(32);
        ch0_bands.reserve(32); ch1_bands.reserve(32);
        is_r.reserve(32); is_inv.reserve(32); is_use_segmented.reserve(32);
        steps0.reserve(32); steps1.reserve(32);
        k_sub_vals0.reserve(32); k_sub_vals1.reserve(32);
        kidx_changed_scratch.reserve(32); kidx_reuse_scratch.reserve(32);
        recon_chs.resize(num_channels);

        ola_buf.reserve(4096 * static_cast<size_t>(num_channels));
        pow_buf.reserve(4096 * static_cast<size_t>(num_channels));
        pcm_pending.reserve(4096 * static_cast<size_t>(num_channels));
        pcm_view.reserve(4096 * static_cast<size_t>(num_channels));

        ola_tail_len = 0;

        if (!speed_mode) {
            std::lock_guard<std::mutex> lock(wha_internal::fftw_plan_mutex());
            wha_internal::preload_fftw_wisdom();
            pow_dec = std::make_unique<PowCodec>(num_channels, 0.85f, false, per_channel_kbps);
            if (shouldApplySpectralFloor(num_channels, target_kbps)) {
                SpectralFloorPostFX::Config pp_cfg;
                postproc = std::make_unique<SpectralFloorPostProcessor>(num_channels, pp_cfg);
            }
        }
    }

    ~DecoderImpl() {
        if (pow_dec || postproc) {
            std::lock_guard<std::mutex> lock(wha_internal::fftw_plan_mutex());
            pow_dec.reset();
            postproc.reset();
        }
    }

    void reset() {
        long_state  = ModeState{};
        short_state = ModeState{};
        cabac       = CabacState{};
        ola_tail_len = 0;
        if (pow_dec) pow_dec->reset();
        if (postproc) {
            std::lock_guard<std::mutex> lock(wha_internal::fftw_plan_mutex());
            SpectralFloorPostFX::Config pp_cfg;
            postproc = std::make_unique<SpectralFloorPostProcessor>(num_channels, pp_cfg);
        }
        ola_buf.clear();
        pow_buf.clear();
        pcm_pending.clear();
        pcm_view.clear();
        bi = 0;
        prev_block_size = 1024;
        frames_emitted = 0;
        eof = false;
    }

    void clamp_pending_appended(size_t old_pending_floats) {
        const size_t ch = static_cast<size_t>(num_channels);
        const size_t added_frames = (pcm_pending.size() - old_pending_floats) / ch;
        if (added_frames == 0) return;
        if (total_frames > 0 && frames_emitted + added_frames > total_frames) {
            const size_t keep = (total_frames > frames_emitted)
                ? static_cast<size_t>(total_frames - frames_emitted) : 0;
            pcm_pending.resize(old_pending_floats + keep * ch);
            frames_emitted += keep;
        } else {
            frames_emitted += added_frames;
        }
    }

    void emit_samples(const float *samples, size_t frames) {
        if (frames == 0) return;
        if (total_frames > 0 && frames_emitted + frames > total_frames) {
            frames = (total_frames > frames_emitted)
                ? static_cast<size_t>(total_frames - frames_emitted) : 0;
            if (frames == 0) return;
        }
        const float *data_to_write = samples;
        size_t frames_to_write = frames;
        if (postproc) {
            int n_out = postproc->process(samples, static_cast<int>(frames));
            if (n_out <= 0) return;
            data_to_write = postproc->out_data();
            frames_to_write = static_cast<size_t>(n_out);
        }
        if (total_frames > 0 && frames_emitted + frames_to_write > total_frames) {
            frames_to_write = (total_frames > frames_emitted)
                ? static_cast<size_t>(total_frames - frames_emitted) : 0;
            if (frames_to_write == 0) return;
        }
        const size_t n_floats = frames_to_write * static_cast<size_t>(num_channels);
        const size_t old_sz = pcm_pending.size();
        pcm_pending.resize(old_sz + n_floats);
        std::memcpy(pcm_pending.data() + old_sz, data_to_write, n_floats * sizeof(float));
        frames_emitted += frames_to_write;
    }

    void flush_ola_buf() {
        if (ola_buf.empty()) return;
        const size_t frames = ola_buf.size() / static_cast<size_t>(num_channels);
        if (!speed_mode && pow_dec) {
            if (!postproc) {
                /* Direct write into pcm_pending: avoids intermediate pow_buf copy. */
                const size_t old_sz = pcm_pending.size();
                pow_dec->process(ola_buf.data(), frames, pcm_pending);
                clamp_pending_appended(old_sz);
            } else {
                pow_buf.clear();
                pow_dec->process(ola_buf.data(), frames, pow_buf);
                if (!pow_buf.empty())
                    emit_samples(pow_buf.data(), pow_buf.size() / static_cast<size_t>(num_channels));
            }
        } else {
            emit_samples(ola_buf.data(), frames);
        }
        ola_buf.clear();
    }

    void direct_ola_block(const std::vector<std::vector<float>>& chs,
                          int block_size, int left_overlap, int right_overlap,
                          const std::vector<float>& window,
                          const std::vector<float>& window_sq,
                          std::vector<float>& dst_vec)
    {
        const int hop = block_size - right_overlap;
        const int ov  = std::min(left_overlap, ola_tail_len);
        const size_t ch = static_cast<size_t>(num_channels);
        const size_t old_sz = dst_vec.size();
        dst_vec.resize(old_sz + static_cast<size_t>(hop) * ch);
        float* __restrict out = dst_vec.data() + old_sz;
        const float* __restrict win    = window.data();
        const float* __restrict win_sq = window_sq.data();

        if (num_channels == 2) {
            const float* __restrict l = chs[0].data();
            const float* __restrict r = chs[1].data();

            /* 1. Left overlap region [0, ov): mix with previous block's right tail */
            for (int i = 0; i < ov; ++i) {
                const float w  = win[i];
                const float wt = ola_tail_weight[i] + win_sq[i];
                const float inv_wt = (wt > 1e-9f) ? (1.0f / wt) : 0.0f;
                out[2 * i]     = (ola_tail_accum[2 * i]     + l[i] * w) * inv_wt;
                out[2 * i + 1] = (ola_tail_accum[2 * i + 1] + r[i] * w) * inv_wt;
            }
            /* If left_overlap > ola_tail_len (never on valid stream), handle remainder */
            for (int i = ov; i < left_overlap; ++i) {
                const float wt = win_sq[i];
                const float inv_wt = (wt > 1e-9f) ? (win[i] / wt) : 0.0f;
                out[2 * i]     = l[i] * inv_wt;
                out[2 * i + 1] = r[i] * inv_wt;
            }

            /* 2. Flat middle [left_overlap, hop): window == 1.0f, pure AVX2 interleave */
            int i = left_overlap;
#if defined(__AVX2__)
            for (; i + 8 <= hop; i += 8) {
                const __m256 a  = _mm256_loadu_ps(l + i);
                const __m256 b  = _mm256_loadu_ps(r + i);
                const __m256 lo = _mm256_unpacklo_ps(a, b);
                const __m256 hi = _mm256_unpackhi_ps(a, b);
                _mm256_storeu_ps(out + 2 * i,     _mm256_permute2f128_ps(lo, hi, 0x20));
                _mm256_storeu_ps(out + 2 * i + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
            }
#endif
            for (; i < hop; ++i) {
                out[2 * i]     = l[i];
                out[2 * i + 1] = r[i];
            }

            /* 3. Save right tail [hop, block_size) for overlap with next block */
            for (int j = 0; j < right_overlap; ++j) {
                const int idx = hop + j;
                const float w = win[idx];
                ola_tail_accum[2 * j]     = l[idx] * w;
                ola_tail_accum[2 * j + 1] = r[idx] * w;
                ola_tail_weight[j]        = win_sq[idx];
            }
            ola_tail_len = right_overlap;
        } else {
            const float* __restrict s = chs[0].data();
            for (int i = 0; i < ov; ++i) {
                const float wt = ola_tail_weight[i] + win_sq[i];
                const float inv_wt = (wt > 1e-9f) ? (1.0f / wt) : 0.0f;
                out[i] = (ola_tail_accum[i] + s[i] * win[i]) * inv_wt;
            }
            for (int i = ov; i < left_overlap; ++i) {
                const float wt = win_sq[i];
                out[i] = (wt > 1e-9f) ? (s[i] * win[i] / wt) : 0.0f;
            }
            if (hop > left_overlap) {
                std::memcpy(out + left_overlap, s + left_overlap,
                            static_cast<size_t>(hop - left_overlap) * sizeof(float));
            }
            for (int j = 0; j < right_overlap; ++j) {
                const int idx = hop + j;
                ola_tail_accum[j]  = s[idx] * win[idx];
                ola_tail_weight[j] = win_sq[idx];
            }
            ola_tail_len = right_overlap;
        }
    }

    void direct_ola_flush_tail(std::vector<float>& dst_vec) {
        if (ola_tail_len <= 0) return;
        const size_t ch = static_cast<size_t>(num_channels);
        const size_t old_sz = dst_vec.size();
        dst_vec.resize(old_sz + static_cast<size_t>(ola_tail_len) * ch);
        float* __restrict out = dst_vec.data() + old_sz;
        if (num_channels == 2) {
            for (int i = 0; i < ola_tail_len; ++i) {
                const float wt = ola_tail_weight[i];
                const float inv_wt = (wt > 1e-9f) ? (1.0f / wt) : 0.0f;
                out[2 * i]     = ola_tail_accum[2 * i]     * inv_wt;
                out[2 * i + 1] = ola_tail_accum[2 * i + 1] * inv_wt;
            }
        } else {
            for (int i = 0; i < ola_tail_len; ++i) {
                const float wt = ola_tail_weight[i];
                out[i] = (wt > 1e-9f) ? (ola_tail_accum[i] / wt) : 0.0f;
            }
        }
        ola_tail_len = 0;
    }

    void flush_eof() {
        if (eof) return;
        eof = true;
        if ((speed_mode || !pow_dec) && !postproc) {
            const size_t old_sz = pcm_pending.size();
            direct_ola_flush_tail(pcm_pending);
            clamp_pending_appended(old_sz);
            return;
        }
        direct_ola_flush_tail(ola_buf);
        flush_ola_buf();
        if (!speed_mode && pow_dec) {
            if (!postproc) {
                const size_t old_sz = pcm_pending.size();
                pow_dec->flush(pcm_pending);
                clamp_pending_appended(old_sz);
            } else {
                pow_buf.clear();
                pow_dec->flush(pow_buf);
                if (!pow_buf.empty())
                    emit_samples(pow_buf.data(), pow_buf.size() / static_cast<size_t>(num_channels));
            }
        }
        if (postproc) {
            int n_out = postproc->flush();
            if (n_out > 0) {
                size_t frames_to_write = static_cast<size_t>(n_out);
                if (total_frames > 0 && frames_emitted + frames_to_write > total_frames)
                    frames_to_write = (total_frames > frames_emitted)
                        ? static_cast<size_t>(total_frames - frames_emitted) : 0;
                if (frames_to_write > 0) {
                    const size_t n_floats = frames_to_write * static_cast<size_t>(num_channels);
                    const size_t old_sz = pcm_pending.size();
                    pcm_pending.resize(old_sz + n_floats);
                    std::memcpy(pcm_pending.data() + old_sz, postproc->out_data(), n_floats * sizeof(float));
                    frames_emitted += frames_to_write;
                }
            }
        }
    }

    void decode_packet(const uint8_t *data, size_t size) {
        if (!data || size == 0) {
            flush_eof();
            return;
        }
        if (size < 2)
            throw std::runtime_error("WHA packet truncated");

        const uint16_t len16 = static_cast<uint16_t>(data[0])
                             | (static_cast<uint16_t>(data[1]) << 8);
        const bool   use_long_block = (len16 & 0x8000) == 0;
        const bool   block_is_full  = (len16 & 0x4000) != 0;
        const size_t block_len      = static_cast<size_t>(len16 & 0x3FFF);

        if (block_len == 0 || block_len >= 0x4000 || size < 2 + block_len)
            throw std::runtime_error("Invalid WHA block length");

        const uint8_t *payload = data + 2;

        const int level         = use_long_block ? 5 : 4;
        const int block_size    = use_long_block ? 2048 : 1024;
        const int right_overlap = use_long_block ? static_cast<int>(96 * overlap_factor)
                                                 : static_cast<int>(48 * overlap_factor);
        int left_overlap        = (prev_block_size == 2048) ? static_cast<int>(96 * overlap_factor)
                                                            : static_cast<int>(48 * overlap_factor);
        if (bi == 0) left_overlap = 0;
        const int hop = block_size - right_overlap;
        const int total_bands = 1 << level;
        const std::vector<int>& band_shapes = use_long_block ? band_shapes_long : band_shapes_short;
        const int expected_band_count = total_bands;

        ModeState& pred_state = use_long_block ? long_state : short_state;
        pred_state.ensure(expected_band_count);
        pred_state.begin_block(bi);
        bool can_state_pred = false;
        if (pred_state.ready && bi > pred_state.last_bi) {
            uint32_t age = bi - pred_state.last_bi;
            if (age <= SAME_MODE_PRED_MAX_AGE) can_state_pred = true;
        }
        const bool can_cell_pred = pred_state.ready && bi > pred_state.last_bi;

        WindowCache& wc = use_long_block ? win_long : win_short;
        if (wc.bs != block_size || wc.lo != left_overlap || wc.ro != right_overlap) {
            make_window(wc.window, wc.window_sq, block_size, left_overlap, right_overlap);
            wc.bs = block_size; wc.lo = left_overlap; wc.ro = right_overlap;
        }
        const std::vector<float>& window    = wc.window;
        const std::vector<float>& window_sq = wc.window_sq;

        BitReaderMSB payload_reader(payload, block_len);

        const int sbr_end = (enable_sbr && block_is_full)
                            ? (16 * expected_band_count / 16) : 0;
        const bool use_is_blk = enable_is && stereo && (target_kbps < 510.0f) &&
                                (get_is_start_band(target_kbps, total_bands) < expected_band_count);
        const int pan_start_blk = pan_sbr_start(target_kbps, num_channels, sbr_end > 0,
                                                use_is_blk, expected_band_count);
        const int mask_band_count = (pan_start_blk < expected_band_count)
            ? pan_start_blk : expected_band_count;

        mode_ms.assign(expected_band_count, 0);
        active0.assign(expected_band_count, 0);
        if (stereo) active1.assign(expected_band_count, 0);

        auto decode_full_mask = [&](std::vector<uint8_t>& out,
                                    const std::vector<uint8_t>& prev,
                                    auto decode_nibble) {
            if (can_state_pred) {
                if (payload_reader.read_bits(1) != 0) {
                    for (int i = 0; i < mask_band_count; ++i)
                        out[i] = (i < (int)prev.size() && prev[i]) ? 1 : 0;
                    return;
                }
                const bool use_xor = payload_reader.read_bits(1) != 0;
                for (int i = 0; i < mask_band_count; i += 4) {
                    const int nibble = decode_nibble(payload_reader);
                    for (int s = 0; s < 4; ++s) {
                        const int idx = i + s;
                        if (idx < mask_band_count) {
                            uint8_t bit = static_cast<uint8_t>((nibble >> (3 - s)) & 1);
                            if (use_xor && idx < (int)prev.size())
                                bit ^= prev[idx];
                            out[idx] = bit;
                        }
                    }
                }
            } else {
                if (payload_reader.read_bits(1) != 0) {
                    std::fill_n(out.begin(), mask_band_count, (uint8_t)0);
                    return;
                }
                for (int i = 0; i < mask_band_count; i += 4) {
                    const int nibble = decode_nibble(payload_reader);
                    for (int s = 0; s < 4; ++s) {
                        const int idx = i + s;
                        if (idx < mask_band_count)
                            out[idx] = static_cast<uint8_t>((nibble >> (3 - s)) & 1);
                    }
                }
            }
        };

        decode_full_mask(mode_ms, pred_state.prev_mode_ms, huffman_decode_mode_ms);
        decode_full_mask(active0, pred_state.prev_active0, huffman_decode_active);

        if (stereo) {
            int is_start = get_is_start_band(target_kbps, total_bands);
            auto& idx_list = idx_list_scratch;
            idx_list.clear();
            for (int i = 0; i < expected_band_count; ++i) {
                bool is_is_band = use_is_blk && (i >= is_start) && !mode_ms[i];
                if (!is_is_band) idx_list.push_back(i);
            }
            const int non_is_count = (int)idx_list.size();
            std::fill_n(active1.begin(), expected_band_count, (uint8_t)0);
            if (non_is_count > 0) {
                if (can_state_pred) {
                    if (payload_reader.read_bits(1) != 0) {
                        for (int j = 0; j < non_is_count; ++j) {
                            const int band = idx_list[j];
                            active1[band] = (band < (int)pred_state.prev_active1.size() &&
                                             pred_state.prev_active1[band]) ? 1 : 0;
                        }
                    } else {
                        const bool use_xor = payload_reader.read_bits(1) != 0;
                        int bit_idx = 0;
                        const int n_nibbles = (non_is_count + 3) / 4;
                        for (int j = 0; j < n_nibbles; ++j) {
                            const int nibble = huffman_decode_active(payload_reader);
                            for (int s = 0; s < 4 && bit_idx < non_is_count; ++s, ++bit_idx) {
                                const int band = idx_list[bit_idx];
                                uint8_t bit = static_cast<uint8_t>((nibble >> (3 - s)) & 1);
                                if (use_xor && band < (int)pred_state.prev_active1.size())
                                    bit ^= pred_state.prev_active1[band];
                                active1[band] = bit;
                            }
                        }
                    }
                } else {
                    if (payload_reader.read_bits(1) == 0) {
                        int bit_idx = 0;
                        const int n_nibbles = (non_is_count + 3) / 4;
                        for (int j = 0; j < n_nibbles; ++j) {
                            const int nibble = huffman_decode_active(payload_reader);
                            for (int s = 0; s < 4 && bit_idx < non_is_count; ++s, ++bit_idx) {
                                const int band = idx_list[bit_idx];
                                active1[band] = static_cast<uint8_t>((nibble >> (3 - s)) & 1);
                            }
                        }
                    }
                }
            }
        }

        int active_count0 = 0, active_count1 = 0;
        for (int i = 0; i < expected_band_count; ++i) {
            if (active0[i]) active_count0++;
            if (stereo && active1[i]) active_count1++;
        }

        steps0.assign(expected_band_count, 0.0f);
        steps1.assign(expected_band_count, 0.0f);

        auto decode_scales_batch = [&](
            std::vector<float>& steps,
            const std::vector<uint8_t>& active,
            int active_count,
            const int ch)
        {
            if (active_count == 0) return;

            std::vector<uint32_t>& prev_scale = ch ? pred_state.prev_scale1 : pred_state.prev_scale0;
            int mode = 1;
            if (active_count > 1 && payload_reader.read_bits(1) != 0)
                mode = payload_reader.read_bits(1) == 0 ? 0 : 2;

            AdaptiveState ac;
            ScaleTrend trend;
            int pos = 0;
            int prev_f = 0, prev_f_bits = QUANT_BITS_MAX, prev_f_band = 0;
            for (int i = 0; i < expected_band_count; ++i) {
                if (!active[i]) continue;
                const int bits = scale_bits(i, expected_band_count);
                const bool hp = pred_state.has_scale(ch, i);
                const int pt = hp ? static_cast<int>(prev_scale[i]) : 0;
                int v;
                if (!hp && pos == 0) {
                    v = static_cast<int>(payload_reader.read_bits(bits));
                } else {
                    const int p = hp ? trend.predict(SCALE_WEIGHT[mode], pt, bits)
                                     : wpt_gain_pred_idx(prev_f, prev_f_bits, prev_f_band, bits, i, expected_band_count);
                    const int sym = huff_decode(payload_reader, g_param_huff.scale[mode][ac.ctx(SCALE_CTX)]);
                    const uint32_t u = SCALE_BUCKETS.base[sym] +
                        static_cast<uint32_t>(payload_reader.read_bits(SCALE_BUCKETS.extra[sym]));
                    ac.update(u);
                    v = std::clamp(p + zigzag_decode(u), 0, (1 << bits) - 1);
                }
                if (hp) trend.update(v, pt, bits);
                const uint32_t idx = static_cast<uint32_t>(v);
                steps[i] = idx_to_step(idx, bits);
                if (i < (int)prev_scale.size()) pred_state.set_scale(ch, i, idx, bi);
                prev_f = v;
                prev_f_bits = bits;
                prev_f_band = i;
                ++pos;
            }
        };

        decode_scales_batch(steps0, active0, active_count0, 0);
        if (stereo)
            decode_scales_batch(steps1, active1, active_count1, 1);

        if (step_multiplier != 1.0f) {
            for (float& s : steps0) s *= step_multiplier;
            if (stereo) {
                for (float& s : steps1) s *= step_multiplier;
            }
        }

        const auto decode_kidx_list = [&](size_t n, std::vector<uint32_t>& out) {
            const int slot = static_cast<int>(payload_reader.read_bits(3));
            if (slot >= 8)
                throw std::runtime_error("Invalid kidx Huffman slot");
            if (slot == 0 && payload_reader.read_bits(1) != 0) {
                out.resize(n);
                for (size_t i = 0; i < n; ++i)
                    out[i] = static_cast<uint32_t>(payload_reader.read_bits(4));
            } else {
                decode_kidx_huff_vec(payload_reader, n, slot, out);
            }
        };

        const auto decode_k_sub_modes = [&](const std::vector<uint8_t>& active,
                                            int active_count,
                                            const std::vector<uint8_t>& previous_valid,
                                            const std::vector<uint8_t>& previous_modes,
                                            std::vector<uint32_t>& values) {
            values.clear();
            if (active_count == 0) return;
            values.reserve(static_cast<size_t>(active_count));

            int valid_count = 0;
            if (can_cell_pred) {
                for (int band = 0; band < expected_band_count; ++band) {
                    if (active[band] && band < (int)previous_valid.size() &&
                        previous_valid[band] && band < (int)previous_modes.size())
                        ++valid_count;
                }
            }
            const bool use_prediction = (can_cell_pred && valid_count > 0) &&
                                        (payload_reader.read_bits(1) != 0);
            if (!use_prediction) {
                decode_kidx_list(static_cast<size_t>(active_count), values);
                return;
            }

            const bool can_all_same = (valid_count == active_count) && (valid_count <= 7);
            if (can_all_same && payload_reader.read_bits(1) != 0) {
                for (int band = 0; band < expected_band_count; ++band)
                    if (active[band]) values.push_back(previous_modes[band]);
                return;
            }

            kidx_reuse_scratch.clear();
            kidx_reuse_scratch.reserve(static_cast<size_t>(active_count));
            int changed_count = 0;
            for (int band = 0; band < expected_band_count; ++band) {
                if (!active[band])
                    continue;
                const bool has_prev = band < (int)previous_valid.size() &&
                    previous_valid[band] && band < (int)previous_modes.size();
                const bool reuse_previous = has_prev && (payload_reader.read_bits(1) == 0);
                kidx_reuse_scratch.push_back(reuse_previous ? 1 : 0);
                if (!reuse_previous)
                    ++changed_count;
            }

            kidx_changed_scratch.clear();
            if (changed_count > 0)
                decode_kidx_list(static_cast<size_t>(changed_count), kidx_changed_scratch);

            size_t reuse_idx = 0;
            size_t changed_idx = 0;
            for (int band = 0; band < expected_band_count; ++band) {
                if (!active[band])
                    continue;
                if (kidx_reuse_scratch[reuse_idx++])
                    values.push_back(previous_modes[band]);
                else
                    values.push_back(kidx_changed_scratch[changed_idx++]);
            }
            if (values.size() != static_cast<size_t>(active_count))
                throw std::runtime_error("kidx prediction count mismatch");
        };

        decode_k_sub_modes(active0, active_count0, pred_state.k_valid0,
                           pred_state.prev_k_sub0, k_sub_vals0);
        if (stereo)
            decode_k_sub_modes(active1, active_count1, pred_state.k_valid1,
                               pred_state.prev_k_sub1, k_sub_vals1);

        quant0.resize(expected_band_count);
        quant1.resize(expected_band_count);
        ch0_bands.resize(expected_band_count);
        ch1_bands.resize(expected_band_count);

        auto decode_wpt_band = [&](uint32_t sym, int32_t* out, int n) {
            if (sym == 0) {
                decode_huffman_pair_vec(payload_reader, out, n);
            } else if (sym <= 3) {
                decode_huffman_quad_vec(payload_reader, static_cast<int>(sym - 1), out, n);
            } else if (sym == 4) {
                decode_huffman_span_quad_vec(payload_reader, out, n);
            } else if (sym <= 7) {
                decode_huffman_pair25_vec(payload_reader, static_cast<int>(sym - 5), out, n);
            } else if (sym == 8) {
                decode_huffman_pair49_vec(payload_reader, 0, out, n);
            } else if (sym == 9) {
                decode_wpt_huff_vec(payload_reader, 0, out, n);
            } else if (sym == 10) {
                decode_huffman_pair49_vec(payload_reader, 1, out, n);
            } else if (sym == 11) {
                decode_huffman_span_pair25_vec(payload_reader, out, n);
            } else if (sym <= 18) {
                int k_rice = static_cast<int>(sym) - 12;
                if (k_rice < 0) throw std::runtime_error("Invalid k_rice");
                if (k_rice > 7) k_rice = 7;
                payload_reader.decode_rice_signed_vec(out, n, k_rice);
            } else if (sym <= 22) {
                decode_wpt_huff_vec(payload_reader, static_cast<int>(sym) - 18, out, n);
            } else {
                throw std::runtime_error("Invalid WPT band mode");
            }
        };

        int k_idx0 = 0;
        for (int i = 0; i < expected_band_count; ++i) {
            if (!active0[i]) continue;
            if (k_idx0 >= (int)k_sub_vals0.size())
                throw std::runtime_error("k_sub_vals0 OOB");
            uint32_t sym = k_sub_vals0[k_idx0++];
            quant0[i].resize(band_shapes[i]);
            decode_wpt_band(sym, quant0[i].data(), band_shapes[i]);
        }

        if (stereo) {
            int k_idx1 = 0;
            for (int i = 0; i < expected_band_count; ++i) {
                if (!active1[i]) continue;
                if (k_idx1 >= (int)k_sub_vals1.size())
                    throw std::runtime_error("k_sub_vals1 OOB");
                uint32_t sym = k_sub_vals1[k_idx1++];
                quant1[i].resize(band_shapes[i]);
                decode_wpt_band(sym, quant1[i].data(), band_shapes[i]);
            }
        }

        is_r.resize(expected_band_count);
        is_inv.resize(expected_band_count);
        is_use_segmented.assign(expected_band_count, 0);

        bool is_used = false;
        auto& is_indices = idx_list_scratch;
        is_indices.clear();
        if (use_is_blk) {
            const int is_start = get_is_start_band(target_kbps, total_bands);
            const int segmented_threshold = get_is_segmented_threshold(target_kbps, total_bands);
            for (int i = is_start; i < expected_band_count; ++i) {
                if (!mode_ms[i]) {
                    is_indices.push_back(i);
                    is_use_segmented[i] = (i < segmented_threshold) ? 1 : 0;
                }
            }
            if (!is_indices.empty()) is_used = true;
        }

        bool has_sbr_blk = false;
        if (enable_sbr && sbr_end > 0) {
            for (int i = 0; i < sbr_end; ++i)
                if (!active0[i]) { has_sbr_blk = true; break; }
        }

        std::array<int8_t, 4> dec_is_coeff[64];
        sbr.used = false;
        sbr.indices.clear();
        if (is_used || has_sbr_blk) {
            BacDec<BitReaderMSB> bac(payload_reader);
            if (is_used) {
                cabac_decode_is(bac, cabac, is_indices, is_use_segmented,
                                dec_is_coeff, is_inv.data(), pan_start_blk,
                                can_cell_pred, pred_state);
                for (int idx : is_indices) {
                    const int bits = get_r_bits(idx);
                    if (is_use_segmented[idx]) {
                        for (int s = 0; s < 4; ++s)
                            is_r[idx][s] = dequantize_r_centered(dec_is_coeff[idx][s], bits);
                    } else {
                        is_r[idx].fill(dequantize_r_centered(dec_is_coeff[idx][0], bits));
                    }
                }
            }
            if (has_sbr_blk) {
                sbr_decode_cabac(sbr, bac, cabac, active0, sbr_end, expected_band_count,
                                 can_cell_pred, pred_state);
            }
        }

        for (int i = 0; i < expected_band_count; ++i) {
            ch0_bands[i].resize(band_shapes[i]);
            if (active0[i]) {
                dequantize_band(quant0[i], steps0[i], ch0_bands[i]);
            } else {
                std::fill(ch0_bands[i].begin(), ch0_bands[i].end(), 0.0f);
            }

            if (stereo) {
                ch1_bands[i].resize(band_shapes[i]);
                if (active1[i]) {
                    dequantize_band(quant1[i], steps1[i], ch1_bands[i]);
                } else {
                    std::fill(ch1_bands[i].begin(), ch1_bands[i].end(), 0.0f);
                }
            }
        }

        if (stereo) {
            const int is_start = get_is_start_band(target_kbps, total_bands);
            sbr_mode.assign(expected_band_count, (uint8_t)SbrStereoMode::LR);
            for (int i = 0; i < expected_band_count; ++i) {
                if (mode_ms[i])
                    sbr_mode[i] = (uint8_t)SbrStereoMode::MS;
                else if (is_used && i >= is_start)
                    sbr_mode[i] = (uint8_t)SbrStereoMode::IS;
            }

            if (sbr.used) {
                if ((int)sbr_carrier.size() < expected_band_count)
                    sbr_carrier.resize(expected_band_count);
                for (int i = 0; i < expected_band_count; ++i) {
                    if (active0[i] && sbr_mode[i] == (uint8_t)SbrStereoMode::IS) {
                        const size_t n = ch0_bands[i].size();
                        sbr_carrier[i].resize(n);
                        if (n > 0)
                            std::memcpy(sbr_carrier[i].data(), ch0_bands[i].data(), n * sizeof(float));
                    }
                }
            }

            for (int i = 0; i < expected_band_count; ++i) {
                if (!active0[i] && !active1[i]) continue;
                if (sbr_mode[i] == (uint8_t)SbrStereoMode::IS) {
                    if (active0[i])
                        apply_is_inplace(ch0_bands[i], ch1_bands[i], is_r[i], is_inv[i], is_use_segmented[i] != 0);
                } else if (sbr_mode[i] == (uint8_t)SbrStereoMode::MS) {
                    if (!active1[i]) {
                        if (!ch0_bands[i].empty())
                            std::memcpy(ch1_bands[i].data(), ch0_bands[i].data(), ch0_bands[i].size() * sizeof(float));
                    } else {
                        ms_to_lr_inplace(ch0_bands[i], ch1_bands[i]);
                    }
                }
            }
        }

        if (sbr.used) {
            const SbrStereoInfo sbr_stereo{sbr_carrier, active1, sbr_mode,
                                           is_r, is_inv, is_use_segmented};
            sbr_synthesize(ch0_bands, ch1_bands, stereo ? &sbr_stereo : nullptr,
                           active0, band_shapes, sbr, sbr_end, bi, sbr_w0, sbr_w1);
        }

        recon_chs.resize(num_channels);
        for (int ch = 0; ch < num_channels; ++ch) {
            auto& bands = (ch == 0) ? ch0_bands : ch1_bands;
            wpt.iwpt_into(bands, (int)sr, level, target_kbps, num_channels, recon_chs[ch]);
            if (recon_chs[ch].size() < (size_t)block_size)
                recon_chs[ch].resize(block_size, 0.0f);
            else
                recon_chs[ch].resize(block_size);
        }

        if ((speed_mode || !pow_dec) && !postproc) {
            /* Direct OLA into pcm_pending: avoids intermediate ola_buf and OLA accum copies. */
            const size_t old_sz = pcm_pending.size();
            direct_ola_block(recon_chs, block_size, left_overlap, right_overlap,
                             window, window_sq, pcm_pending);
            clamp_pending_appended(old_sz);
        } else {
            direct_ola_block(recon_chs, block_size, left_overlap, right_overlap,
                             window, window_sq, ola_buf);
            flush_ola_buf();
        }

        {
            size_t k_idx0_c = 0, k_idx1_c = 0;
            for (int i = 0; i < expected_band_count; ++i) {
                if (active0[i])
                    pred_state.set_k_sub(0, i, static_cast<uint8_t>(k_sub_vals0[k_idx0_c++]), bi);
                if (stereo && active1[i])
                    pred_state.set_k_sub(1, i, static_cast<uint8_t>(k_sub_vals1[k_idx1_c++]), bi);
            }
        }
        pred_state.prev_active0.assign(expected_band_count, 0);
        pred_state.prev_active1.assign(expected_band_count, 0);
        pred_state.prev_mode_ms.assign(expected_band_count, 0);
        for (int i = 0; i < expected_band_count; ++i) {
            if (active0[i]) pred_state.prev_active0[i] = 1;
            if (stereo && active1[i]) pred_state.prev_active1[i] = 1;
            if (mode_ms[i]) pred_state.prev_mode_ms[i] = 1;
        }
        for (int idx : sbr.indices) {
            if (idx >= 0 && idx < expected_band_count) {
                pred_state.set_sbr(idx, sbr.rms_idx[idx], sbr.noise_flag[idx] != 0,
                                   sbr.shape_mask[idx], bi);
            }
        }
        if (is_used) {
            cabac_update_is_ema(pred_state, is_indices, is_use_segmented,
                                dec_is_coeff, is_inv.data(), pan_start_blk, can_cell_pred);
            for (int idx : is_indices) {
                std::array<uint8_t, 4> inv{};
                if (is_use_segmented[idx]) {
                    for (int segment = 0; segment < 4; ++segment)
                        inv[segment] = (idx < pan_start_blk && is_inv[idx][segment]) ? 1 : 0;
                } else {
                    inv.fill((idx < pan_start_blk && is_inv[idx][0]) ? 1 : 0);
                }
                pred_state.set_is(idx, dec_is_coeff[idx], inv, bi);
            }
        }
        pred_state.ready = true;
        pred_state.last_bi = bi;
        prev_block_size = block_size;
        ++bi;
    }

    int receive_pcm(const float **out_pcm, size_t *out_frames) {
        if (!pcm_pending.empty()) {
            pcm_view.swap(pcm_pending);
            pcm_pending.clear();
            *out_pcm    = pcm_view.data();
            *out_frames = pcm_view.size() / static_cast<size_t>(num_channels);
            return WHA_OK;
        }
        *out_pcm = nullptr;
        *out_frames = 0;
        return eof ? WHA_EOF : WHA_EAGAIN;
    }
};

} // namespace wha_dec_detail

struct WhaDecoder {
    wha_dec_detail::DecoderImpl impl;
    WhaDecoder(const uint8_t *hdr, size_t hdr_size, const WhaDecoderConfig *cfg)
        : impl(hdr, hdr_size, cfg) {}
};

extern "C" {

void wha_decoder_config_default(WhaDecoderConfig *cfg) {
    if (!cfg) return;
    cfg->sbr_override = 0;
    cfg->sbr_w0 = 1.0f;
    cfg->sbr_w1 = 9.0f;
}

WhaDecoder *wha_decoder_create(const uint8_t *header,
                               size_t header_size,
                               const WhaDecoderConfig *cfg)
{
    if (!header || header_size < WHA_HEADER_SIZE) return nullptr;
    try {
        return new WhaDecoder(header, header_size, cfg);
    } catch (...) {
        return nullptr;
    }
}

void wha_decoder_destroy(WhaDecoder *dec) {
    delete dec;
}

int wha_decoder_reset(WhaDecoder *dec) {
    if (!dec) return WHA_EINVAL;
    try {
        dec->impl.reset();
        return WHA_OK;
    } catch (...) {
        return WHA_EINTERNAL;
    }
}

int wha_decoder_send_packet(WhaDecoder *dec, const uint8_t *data, size_t size) {
    if (!dec) return WHA_EINVAL;
    try {
        dec->impl.decode_packet(data, size);
        return WHA_OK;
    } catch (const std::bad_alloc &) {
        return WHA_ENOMEM;
    } catch (...) {
        return WHA_ECORRUPT;
    }
}

int wha_decoder_receive_pcm(WhaDecoder *dec, const float **out_pcm, size_t *out_frames) {
    if (!dec || !out_pcm || !out_frames) return WHA_EINVAL;
    return dec->impl.receive_pcm(out_pcm, out_frames);
}

uint32_t wha_decoder_get_sample_rate(const WhaDecoder *dec) {
    return dec ? dec->impl.sr : 0;
}

int wha_decoder_get_channels(const WhaDecoder *dec) {
    return dec ? dec->impl.num_channels : 0;
}

float wha_decoder_get_bitrate_kbps(const WhaDecoder *dec) {
    return dec ? dec->impl.target_kbps : 0.0f;
}

uint32_t wha_decoder_get_total_frames(const WhaDecoder *dec) {
    return dec ? dec->impl.total_frames : 0;
}

uint8_t wha_decoder_get_coding_flags(const WhaDecoder *dec) {
    return dec ? dec->impl.coding_flags : 0;
}

} // extern "C"
