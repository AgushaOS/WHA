#pragma once
#include <vector>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <cstring>
#include <climits>
#include <array>
#include <utility>
#include <immintrin.h>
#include "codec_utils.h"
#include "sbr_common.h"
#include "pred_state.h"
#include "entropy_decoder.h"

extern float SBR_W0;
extern float SBR_W1;

inline void get_sbr_shape_weights(uint8_t mask, float w0, float w1, float out[4]) {
    float sum = 0.0f;
    float v[4];
    for (int i = 0; i < 4; ++i) {
        v[i] = (mask & (1 << i)) ? w1 : w0;
        sum += v[i];
    }
    for (int i = 0; i < 4; ++i) out[i] = v[i] / sum;
}

struct SBRDecodeResult {
    std::vector<uint8_t>  noise_flag;
    std::vector<float>    rms;
    std::vector<uint32_t> rms_idx;
    std::vector<uint8_t>  shape_mask;
    std::vector<int>      indices;
    bool                  used = false;

    void ensure_size(int bands) {
        if (bands < 0) bands = 0;
        const size_t nb = (size_t)bands;
        if (noise_flag.size() < nb) {
            noise_flag.resize(nb, 0);
            rms.resize(nb, 0.0f);
            rms_idx.resize(nb, 0u);
            shape_mask.resize(nb, 0);
        }
        if (indices.capacity() < nb) indices.reserve(nb);
    }

    void reset(int bands) {
        if (bands < 0) bands = 0;
        const size_t nb = (size_t)bands;
        noise_flag.assign(nb, 0);
        rms.assign(nb, 0.0f);
        rms_idx.assign(nb, 0u);
        shape_mask.assign(nb, 0);
        indices.clear();
        if (indices.capacity() < nb) indices.reserve(nb);
        used = false;
    }
};

struct SbrHuffEntry { uint8_t sym; uint8_t len; };
struct SbrSubDesc   { uint16_t offset; uint8_t bits; uint8_t pad; };

struct SbrLuts {
    static constexpr int PRIM_BITS = 6;
    static constexpr int PRIM_SIZE = 1 << PRIM_BITS;
    static constexpr int MAX_SUBS  = 64;
    static constexpr int MAX_SUB_ENTRIES = 256;

    SbrHuffEntry rms_prim[SBR_PRED_MODES][PRIM_SIZE];
    SbrHuffEntry shape_prim[16][PRIM_SIZE];
    SbrHuffEntry sub_entries[MAX_SUB_ENTRIES];
    SbrSubDesc   sub_desc[MAX_SUBS];
    int          sub_count = 0;
    int          sub_pos   = 0;

    template <int N>
    void build_table(SbrHuffEntry (&prim)[PRIM_SIZE], const uint8_t (&len)[N]) {
        const auto codes = sbr_canonical_codes(len);
        std::memset(prim, 0, sizeof(prim));
        uint8_t pfx_max_rem[PRIM_SIZE] = {};
        for (int sym = 0; sym < N; ++sym) {
            const int l = len[sym];
            if (l <= PRIM_BITS) {
                const int first = codes[sym] << (PRIM_BITS - l);
                const int cnt = 1 << (PRIM_BITS - l);
                for (int k = 0; k < cnt; ++k)
                    prim[first + k] = { (uint8_t)sym, (uint8_t)l };
            } else {
                const int rem = l - PRIM_BITS;
                const int pfx = codes[sym] >> rem;
                if (rem > pfx_max_rem[pfx]) pfx_max_rem[pfx] = (uint8_t)rem;
            }
        }
        int pfx_to_sub[PRIM_SIZE];
        for (int p = 0; p < PRIM_SIZE; ++p) {
            if (pfx_max_rem[p] == 0) { pfx_to_sub[p] = -1; continue; }
            const int bits = pfx_max_rem[p];
            const int cnt = 1 << bits;
            const int sid = sub_count++;
            sub_desc[sid] = { (uint16_t)sub_pos, (uint8_t)bits, 0 };
            prim[p] = { (uint8_t)sid, 0 };
            std::memset(sub_entries + sub_pos, 0, (size_t)cnt * sizeof(SbrHuffEntry));
            pfx_to_sub[p] = sid;
            sub_pos += cnt;
        }
        for (int sym = 0; sym < N; ++sym) {
            const int l = len[sym];
            if (l <= PRIM_BITS) continue;
            const int rem = l - PRIM_BITS;
            const int pfx = codes[sym] >> rem;
            const SbrSubDesc& sd = sub_desc[pfx_to_sub[pfx]];
            const int tail = codes[sym] & ((1 << rem) - 1);
            const int first = tail << (sd.bits - rem);
            const int cnt = 1 << (sd.bits - rem);
            for (int k = 0; k < cnt; ++k)
                sub_entries[sd.offset + first + k] = { (uint8_t)sym, (uint8_t)rem };
        }
    }

    SbrLuts() {
        for (int m = 0; m < SBR_PRED_MODES; ++m)
            build_table(rms_prim[m], SBR_RMS_LEN[m]);
        for (int c = 0; c < 16; ++c)
            build_table(shape_prim[c], SBR_SHAPE_LEN[c]);
    }
};

inline const SbrLuts& sbr_luts() {
    static const SbrLuts luts;
    return luts;
}

inline int sbr_read_symbol_2lvl(BitReaderMSB& reader, const SbrLuts& luts,
                                const SbrHuffEntry* prim)
{
    const SbrHuffEntry e = prim[reader.peek_bits(SbrLuts::PRIM_BITS)];
    if (__builtin_expect(e.len != 0, 1)) {
        reader.skip_bits(e.len);
        return e.sym;
    }
    reader.skip_bits(SbrLuts::PRIM_BITS);
    const SbrSubDesc& sd = luts.sub_desc[e.sym];
    const SbrHuffEntry e2 = luts.sub_entries[sd.offset + reader.peek_bits(sd.bits)];
    if (__builtin_expect(e2.len == 0, 0))
        throw std::runtime_error("Invalid SBR Huffman code");
    reader.skip_bits(e2.len);
    return e2.sym;
}

inline void sbr_decode_v23(SBRDecodeResult& result,
                           BitReaderMSB& reader,
                           const std::vector<uint8_t>& active0,
                           int sbr_end, int expected_bands,
                           bool can_state_pred,
                           const ModeState& pred_state)
{
    result.used = false;
    result.indices.clear();
    if (sbr_end <= 0) return;

    for (int i = 0; i < sbr_end; ++i)
        if (!active0[i]) result.indices.push_back(i);
    if (result.indices.empty()) return;

    result.ensure_size(expected_bands);
    result.used = true;
    const SbrLuts& luts = sbr_luts();
    const ScaleExp10Tables& exp_tbl = get_scale_exp10_tables();

    const size_t pvalid_sz = pred_state.prev_sbr_valid.size();
    const uint8_t* pvalid = pred_state.prev_sbr_valid.data();
    const uint8_t* pnoise = pred_state.prev_sbr_noise.data();
    const uint8_t* pshape = pred_state.prev_sbr_shape.data();
    const uint32_t* prms  = pred_state.prev_sbr_rms.data();

    const int count = (int)result.indices.size();
    const bool any_residual = reader.read_bits(1) != 0;
    bool any_history = false;
    if (!any_residual) {
        for (int idx : result.indices) {
            const bool hist = can_state_pred && (size_t)idx < pvalid_sz && pvalid[idx];
            result.noise_flag[idx] = hist ? (pnoise[idx] != 0 ? 1 : 0) : 1;
            any_history |= hist;
        }
    } else {
        const bool use_huff = (count >= 8) && (reader.read_bits(1) == 0);
        if (use_huff) {
            const HuffLutEntry8* inv_lut = get_is_inv_huff_lut();
            int pos = 0;
            while (pos < count) {
                const HuffLutEntry8 e = inv_lut[reader.peek_bits(7)];
                if (__builtin_expect(e.length == 0, 0))
                    throw std::runtime_error("Invalid SBR noise Huffman code");
                reader.skip_bits(e.length);
                const int nibble = e.symbol;
                for (int s = 0; s < 4 && pos < count; ++s, ++pos) {
                    const int idx = result.indices[pos];
                    const bool hist = can_state_pred && (size_t)idx < pvalid_sz && pvalid[idx];
                    int flag = hist ? (pnoise[idx] != 0) : 1;
                    flag ^= ((nibble >> (3 - s)) & 1);
                    result.noise_flag[idx] = (uint8_t)flag;
                    any_history |= hist;
                }
            }
        } else {
            for (int idx : result.indices) {
                const bool hist = can_state_pred && (size_t)idx < pvalid_sz && pvalid[idx];
                int flag = hist ? (pnoise[idx] != 0) : 1;
                flag ^= (int)reader.read_bits(1);
                result.noise_flag[idx] = (uint8_t)flag;
                any_history |= hist;
            }
        }
    }

    const int raw_mode = any_history ? (int)reader.read_bits(2) : SBR_MODE_FREQ;
    const bool rms_all_zero = (raw_mode == 3);
    const int mode = rms_all_zero ? 0 : raw_mode;

    const SbrHuffEntry* rms_prim = luts.rms_prim[mode];
    const int half_bands = expected_bands / 2;
    int prev_bits = 0, prev_value = 0, prev_hist = -1;
    bool first = true;

    for (int idx : result.indices) {
        const bool high_prec = (idx < half_bands);
        const int bits = high_prec ? 8 : SBR_RMS_BITS;
        const int max_idx = (1 << bits) - 1;
        const int time = (can_state_pred && (size_t)idx < pvalid_sz && pvalid[idx])
            ? (int)prms[idx] : -1;
        int p;
        if (first) {
            p = (mode == SBR_MODE_FREQ) ? -1 : time;
            first = false;
        } else {
            const int freq = sbr_convert_index(prev_value, prev_bits, bits);
            if (mode == SBR_MODE_FREQ || time < 0)
                p = freq;
            else if (mode == 0 || prev_hist < 0)
                p = time;
            else {
                const int slope = time - sbr_convert_index(prev_hist, prev_bits, bits);
                p = std::clamp(freq + slope, 0, max_idx);
            }
        }
        int value;
        if (rms_all_zero) {
            value = std::clamp(p, 0, max_idx);
        } else if (p < 0) {
            value = (int)reader.read_bits(bits);
        } else {
            const int sym = sbr_read_symbol_2lvl(reader, luts, rms_prim);
            value = sym == SBR_RMS_ESC ? (int)reader.read_bits(bits)
                                       : p + zigzag_decode((uint32_t)sym);
            value = std::clamp(value, 0, max_idx);
        }
        result.rms_idx[idx] = (uint32_t)value;
        result.rms[idx] = high_prec ? exp_tbl.lut8[value] : exp_tbl.lut6[value];
        prev_bits = bits;
        prev_value = value;
        prev_hist = time;
    }

    const bool shape_all_match = reader.read_bits(1) != 0;
    if (shape_all_match) {
        for (int idx : result.indices) {
            const bool hist = can_state_pred && (size_t)idx < pvalid_sz && pvalid[idx];
            result.shape_mask[idx] = hist ? (pshape[idx] & 0x0Fu) : 0u;
        }
    } else {
        int context = 0;
        for (int idx : result.indices) {
            context = sbr_read_symbol_2lvl(reader, luts, luts.shape_prim[context]);
            result.shape_mask[idx] = (uint8_t)context;
        }
    }
}

inline uint64_t sbr_hash64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline void sbr_noise_bits(uint32_t block_idx, uint32_t band_idx,
                           uint64_t* words, int count)
{
    const uint64_t base =
        (uint64_t(block_idx) << 32) ^
        (uint64_t(band_idx) * 0xD6E8FEB86659FD93ULL);
    for (int k = 0; k < count; ++k)
        words[k] = sbr_hash64(base ^ (uint64_t(k) * 0xA0761D6478BD642FULL));
}

template <bool ADD>
inline void sbr_fill_noise(float* __restrict dst, const uint64_t* __restrict words,
                           int start, int end, float gain)
{
    int j = start;
    const auto scalar = [&](int k) {
        const float v = ((words[k >> 6] >> (k & 63)) & 1) ? gain : -gain;
        dst[k] = ADD ? dst[k] + v : v;
    };
#ifdef __AVX2__
    for (; j < end && (j & 7); ++j) scalar(j);
    const __m256i shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    const __m256i msb = _mm256_set1_epi32(INT_MIN);
    const __m256 g = _mm256_set1_ps(gain);
    for (; j + 8 <= end; j += 8) {
        const __m256i w = _mm256_set1_epi32((int)(uint32_t)(words[j >> 6] >> (j & 63)));
        const __m256i sign = _mm256_andnot_si256(_mm256_sllv_epi32(w, shifts), msb);
        __m256 v = _mm256_xor_ps(g, _mm256_castsi256_ps(sign));
        if constexpr (ADD) v = _mm256_add_ps(v, _mm256_loadu_ps(dst + j));
        _mm256_storeu_ps(dst + j, v);
    }
#endif
    for (; j < end; ++j) scalar(j);
}

template <bool ADD>
inline void sbr_fill_noise_stereo(float* __restrict dst0, float* __restrict dst1,
                                  const uint64_t* __restrict words,
                                  int start, int end, float g0, float g1)
{
    int j = start;
    const auto scalar = [&](int k) {
        const bool pos = ((words[k >> 6] >> (k & 63)) & 1) != 0;
        const float v0 = pos ? g0 : -g0;
        const float v1 = pos ? g1 : -g1;
        dst0[k] = ADD ? dst0[k] + v0 : v0;
        dst1[k] = ADD ? dst1[k] + v1 : v1;
    };
#ifdef __AVX2__
    for (; j < end && (j & 7); ++j) scalar(j);
    const __m256i shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    const __m256i msb = _mm256_set1_epi32(INT_MIN);
    const __m256 vg0 = _mm256_set1_ps(g0);
    const __m256 vg1 = _mm256_set1_ps(g1);
    for (; j + 8 <= end; j += 8) {
        const __m256i w = _mm256_set1_epi32((int)(uint32_t)(words[j >> 6] >> (j & 63)));
        const __m256 sign = _mm256_castsi256_ps(_mm256_andnot_si256(_mm256_sllv_epi32(w, shifts), msb));
        __m256 v0 = _mm256_xor_ps(vg0, sign);
        __m256 v1 = _mm256_xor_ps(vg1, sign);
        if constexpr (ADD) {
            v0 = _mm256_add_ps(v0, _mm256_loadu_ps(dst0 + j));
            v1 = _mm256_add_ps(v1, _mm256_loadu_ps(dst1 + j));
        }
        _mm256_storeu_ps(dst0 + j, v0);
        _mm256_storeu_ps(dst1 + j, v1);
    }
#endif
    for (; j < end; ++j) scalar(j);
}

inline void sbr_stats(const float* a, const float* b, int n,
                      float& ea, float& eb, float& dot)
{
    int j = 0;
    ea = eb = dot = 0.0f;
#ifdef __AVX2__
    const auto hsum = [](__m256 v) {
        __m128 q = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        q = _mm_add_ps(q, _mm_movehl_ps(q, q));
        return _mm_cvtss_f32(_mm_add_ss(q, _mm_shuffle_ps(q, q, 1)));
    };
    __m256 va = _mm256_setzero_ps(), vb = va, vd = va;
    if (a == b) {
        for (; j + 8 <= n; j += 8) {
            const __m256 x = _mm256_loadu_ps(a + j);
            va = _mm256_add_ps(va, _mm256_mul_ps(x, x));
        }
        ea = eb = dot = hsum(va);
    } else {
        for (; j + 8 <= n; j += 8) {
            const __m256 x = _mm256_loadu_ps(a + j), y = _mm256_loadu_ps(b + j);
            va = _mm256_add_ps(va, _mm256_mul_ps(x, x));
            vb = _mm256_add_ps(vb, _mm256_mul_ps(y, y));
            vd = _mm256_add_ps(vd, _mm256_mul_ps(x, y));
        }
        ea = hsum(va); eb = hsum(vb); dot = hsum(vd);
    }
#endif
    for (; j < n; ++j) {
        ea += a[j] * a[j];
        eb += b[j] * b[j];
        dot += a[j] * b[j];
    }
}

static inline void sbr_scale1(const float* __restrict a, float* __restrict o0, int len, float g) {
    int j = 0;
#ifdef __AVX2__
    const __m256 vg = _mm256_set1_ps(g);
    for (; j + 8 <= len; j += 8)
        _mm256_storeu_ps(o0 + j, _mm256_mul_ps(_mm256_loadu_ps(a + j), vg));
#endif
    for (; j < len; ++j) o0[j] = a[j] * g;
}

static inline void sbr_scale2(const float* __restrict a, const float* __restrict b,
                              float* __restrict o0, float* __restrict o1,
                              int len, float g0, float g1) {
    int j = 0;
#ifdef __AVX2__
    const __m256 vg0 = _mm256_set1_ps(g0);
    const __m256 vg1 = _mm256_set1_ps(g1);
    if (a == b) {
        for (; j + 8 <= len; j += 8) {
            const __m256 va = _mm256_loadu_ps(a + j);
            _mm256_storeu_ps(o0 + j, _mm256_mul_ps(va, vg0));
            _mm256_storeu_ps(o1 + j, _mm256_mul_ps(va, vg1));
        }
    } else {
        for (; j + 8 <= len; j += 8) {
            _mm256_storeu_ps(o0 + j, _mm256_mul_ps(_mm256_loadu_ps(a + j), vg0));
            _mm256_storeu_ps(o1 + j, _mm256_mul_ps(_mm256_loadu_ps(b + j), vg1));
        }
    }
#endif
    for (; j < len; ++j) {
        o0[j] = a[j] * g0;
        o1[j] = b[j] * g1;
    }
}

enum class SbrStereoMode : uint8_t { LR, MS, IS };

struct SbrStereoInfo {
    const std::vector<std::vector<float>>&  carrier;
    const std::vector<uint8_t>&             active1;
    const std::vector<uint8_t>&             mode;
    const std::vector<std::array<float,4>>& is_r;
    const std::vector<std::array<bool,4>>&  is_inv;
    const std::vector<uint8_t>&             is_segmented;
};

inline void sbr_synthesize(
    std::vector<std::vector<float>>& ch0_bands,
    std::vector<std::vector<float>>& ch1_bands,
    const SbrStereoInfo*             st,
    const std::vector<uint8_t>&      active0,
    const std::vector<int>&          band_shapes,
    const SBRDecodeResult&           sbr,
    int                              sbr_end,
    uint32_t                         block_idx,
    float                            w0,
    float                            w1)
{
    if (!sbr.used) return;

    const int band_count = (int)ch0_bands.size();

    sbr_end = std::min({
        sbr_end,
        band_count,
        (int)active0.size(),
        (int)band_shapes.size(),
        (int)sbr.noise_flag.size(),
        (int)sbr.rms.size(),
        (int)sbr.shape_mask.size()
    });

    if (sbr_end <= 0) return;

    static thread_local float cached_w0 = -1.0f, cached_w1 = -1.0f;
    static thread_local float shape_weights_tbl[16][4];
    if (cached_w0 != w0 || cached_w1 != w1) {
        cached_w0 = w0;
        cached_w1 = w1;
        for (int m = 0; m < 16; ++m)
            get_sbr_shape_weights(static_cast<uint8_t>(m), w0, w1, shape_weights_tbl[m]);
    }

    static thread_local int prev_src_small[64];
    static thread_local int prev_src_bands = 0;
    static thread_local std::vector<int> prev_src_heap;
    int* previous_source = prev_src_small;
    if (band_count <= 64) {
        if (prev_src_bands != band_count) {
            std::fill_n(prev_src_small, band_count, -1);
            prev_src_bands = band_count;
        }
    } else {
        if ((int)prev_src_heap.size() != band_count)
            prev_src_heap.assign(band_count, -1);
        previous_source = prev_src_heap.data();
    }

    int avail_stack[64];
    uint8_t used_stack[64];
    std::vector<int> avail_heap;
    std::vector<uint8_t> used_heap;
    int* available_sources = avail_stack;
    uint8_t* source_used = used_stack;
    if (band_count > 64) {
        avail_heap.resize(band_count);
        used_heap.resize(band_count);
        available_sources = avail_heap.data();
        source_used = used_heap.data();
    }

    int avail_count = 0;
    for (int j = 0; j < band_count; ++j) {
        source_used[j] = 0;
        if (active0[j] && !ch0_bands[j].empty())
            available_sources[avail_count++] = j;
    }

    alignas(32) float wrap_a_stack[64], wrap_b_stack[64];
    uint64_t noise_stack[4];
    static thread_local std::vector<float> wrap_a_heap, wrap_b_heap;
    static thread_local std::vector<uint64_t> noise_heap;

    constexpr int IDEAL_DISTANCE = 2;
    constexpr float MIN_SIDE_RATIO = 0.01f;
    constexpr float MAX_SIDE_RATIO = 0.5f;

    for (int i : sbr.indices) {
        if (i >= sbr_end)
            break;

        const int N = band_shapes[i];
        if (N <= 0)
            continue;

        const float target_rms = sbr.rms[i];
        int source_band = -1;

        if (!sbr.noise_flag[i] && avail_count > 0) {
            const int target_plus = i + IDEAL_DISTANCE;
            const int prev_s = previous_source[i];
            auto find_source = [&]() {
                int best_dist = INT_MAX;
                for (int k = 0; k < avail_count; ++k) {
                    const int src = available_sources[k];
                    if (source_used[src] || src == prev_s)
                        continue;
                    const int d = src - target_plus;
                    const int dist = d * d;
                    if (dist < best_dist) {
                        best_dist = dist;
                        source_band = src;
                        if (dist == 0)
                            break;
                    }
                }
            };

            find_source();
            if (source_band < 0) {
                std::memset(source_used, 0, (size_t)band_count);
                find_source();
            }
        }

        const SbrStereoMode mode =
            st ? static_cast<SbrStereoMode>(st->mode[i]) : SbrStereoMode::LR;
        const float target_energy = target_rms * target_rms * (float)N;
        const float* weights = shape_weights_tbl[sbr.shape_mask[i] & 0x0F];

        float* __restrict out0 = ch0_bands[i].data();
        float* __restrict out1 = st ? ch1_bands[i].data() : nullptr;

        if (source_band < 0) {
            const int nwords = (N + 63) >> 6;
            uint64_t* w = noise_stack;
            if (nwords > 4) {
                noise_heap.resize(nwords);
                w = noise_heap.data();
            }
            sbr_noise_bits(block_idx, (uint32_t)i, w, nwords);

            const int starts[4] = { 0, N >> 2, (2 * N) >> 2, (3 * N) >> 2 };
            const int ends[4]   = { N >> 2, (2 * N) >> 2, (3 * N) >> 2, N };
            alignas(16) float g0_arr[4], g1_arr[4];

#ifdef __AVX2__
            const __m128 vse = _mm_mul_ps(_mm_set1_ps(target_energy), _mm_loadu_ps(weights));
            const __m128 vden = _mm_add_ps(
                _mm_set_ps((float)(ends[3] - starts[3]), (float)(ends[2] - starts[2]),
                           (float)(ends[1] - starts[1]), (float)(ends[0] - starts[0])),
                _mm_set1_ps(1e-12f));
            if (mode == SbrStereoMode::IS) {
                const bool seg = st->is_segmented[i] != 0;
                const float r0 = std::clamp(st->is_r[i][0], 0.0f, 1.0f);
                const __m128 vr = seg
                    ? _mm_set_ps(std::clamp(st->is_r[i][3], 0.0f, 1.0f),
                                 std::clamp(st->is_r[i][2], 0.0f, 1.0f),
                                 std::clamp(st->is_r[i][1], 0.0f, 1.0f), r0)
                    : _mm_set1_ps(r0);
                const __m128 v1mr = _mm_sub_ps(_mm_set1_ps(1.0f), vr);
                _mm_store_ps(g0_arr, _mm_sqrt_ps(_mm_div_ps(_mm_mul_ps(vse, v1mr), vden)));
                _mm_store_ps(g1_arr, _mm_sqrt_ps(_mm_div_ps(_mm_mul_ps(vse, vr), vden)));
                for (int s = 0; s < 4; ++s) {
                    const float g1 = st->is_inv[i][seg ? s : 0] ? -g1_arr[s] : g1_arr[s];
                    sbr_fill_noise_stereo<false>(out0, out1, w, starts[s], ends[s], g0_arr[s], g1);
                }
            } else {
                _mm_store_ps(g0_arr, _mm_sqrt_ps(_mm_div_ps(vse, vden)));
                if (mode == SbrStereoMode::MS) {
                    for (int s = 0; s < 4; ++s)
                        sbr_fill_noise_stereo<true>(out0, out1, w, starts[s], ends[s], g0_arr[s], g0_arr[s]);
                } else {
                    for (int s = 0; s < 4; ++s)
                        sbr_fill_noise<false>(out0, w, starts[s], ends[s], g0_arr[s]);
                }
            }
#else
            for (int s = 0; s < 4; ++s) {
                const float seg_e = target_energy * weights[s];
                const float len = (float)(ends[s] - starts[s]) + 1e-12f;
                if (mode == SbrStereoMode::IS) {
                    const int k = st->is_segmented[i] ? s : 0;
                    const float r = std::clamp(st->is_r[i][k], 0.0f, 1.0f);
                    const float g0 = sqrtf(seg_e * (1.0f - r) / len);
                    const float g1 = sqrtf(seg_e * r / len) * (st->is_inv[i][k] ? -1.0f : 1.0f);
                    sbr_fill_noise_stereo<false>(out0, out1, w, starts[s], ends[s], g0, g1);
                } else if (mode == SbrStereoMode::MS) {
                    const float g = sqrtf(seg_e / len);
                    sbr_fill_noise_stereo<true>(out0, out1, w, starts[s], ends[s], g, g);
                } else {
                    sbr_fill_noise<false>(out0, w, starts[s], ends[s], sqrtf(seg_e / len));
                }
            }
#endif
            continue;
        }

        source_used[source_band] = 1;
        previous_source[i] = source_band;

        const bool is_src = st && st->mode[source_band] == (uint8_t)SbrStereoMode::IS;
        const bool stereo_src = st && !is_src && st->active1[source_band];

        const std::vector<float>& a_vec = is_src ? st->carrier[source_band] : ch0_bands[source_band];
        const std::vector<float>& b_vec = stereo_src ? ch1_bands[source_band] : a_vec;

        const float* src_a = a_vec.data();
        const float* src_b = b_vec.data();
        const int M = (int)std::min(a_vec.size(), b_vec.size());
        if (__builtin_expect(M < N, 0)) {
            float* wa = wrap_a_stack;
            float* wb = wrap_b_stack;
            if (N > 64) {
                wrap_a_heap.resize(N);
                wrap_b_heap.resize(N);
                wa = wrap_a_heap.data();
                wb = wrap_b_heap.data();
            }
            if (M == 0) {
                std::memset(wa, 0, (size_t)N * sizeof(float));
                wb = wa;
            } else if (!stereo_src) {
                int idx = 0;
                for (int j = 0; j < N; ++j) { wa[j] = a_vec[idx]; if (++idx == M) idx = 0; }
                wb = wa;
            } else {
                int idx = 0;
                for (int j = 0; j < N; ++j) {
                    wa[j] = a_vec[idx];
                    wb[j] = b_vec[idx];
                    if (++idx == M) idx = 0;
                }
            }
            src_a = wa;
            src_b = wb;
        }

        const bool fill_right_lr = st && stereo_src && !st->active1[i];
        const bool ms_active1 = st && st->active1[i];

        for (int s = 0; s < 4; ++s) {
            const int start = (s * N) >> 2;
            const int end = ((s + 1) * N) >> 2;
            const int len = end - start;
            const float seg_e = target_energy * weights[s];

            const float* a = src_a + start;
            const float* b = src_b + start;
            float ea, eb, dot;
            sbr_stats(a, b, len, ea, eb, dot);
            if (a != b) {
                if (ea < MIN_SIDE_RATIO * eb)      { a = b; ea = eb; dot = eb; }
                else if (eb < MIN_SIDE_RATIO * ea) { b = a; eb = ea; dot = ea; }
            }

            float* __restrict o0 = out0 + start;
            float* __restrict o1 = out1 ? out1 + start : nullptr;

            if (mode == SbrStereoMode::IS) {
                const int k = st->is_segmented[i] ? s : 0;
                const float r = std::clamp(st->is_r[i][k], 0.0f, 1.0f);
                const bool flip = (dot < 0.0f) != st->is_inv[i][k];
                const float g0 = sqrtf(seg_e * (1.0f - r) / (ea + 1e-12f));
                const float g1 = sqrtf(seg_e * r / (eb + 1e-12f)) * (flip ? -1.0f : 1.0f);
                sbr_scale2(a, b, o0, o1, len, g0, g1);
            } else if (mode == SbrStereoMode::MS) {
                if (a == b) {
                    const float g = sqrtf(seg_e / (ea + 1e-12f));
                    int j = 0;
#ifdef __AVX2__
                    const __m256 vg = _mm256_set1_ps(g);
                    for (; j + 8 <= len; j += 8) {
                        const __m256 vm = _mm256_mul_ps(_mm256_loadu_ps(a + j), vg);
                        _mm256_storeu_ps(o0 + j, _mm256_add_ps(_mm256_loadu_ps(o0 + j), vm));
                        _mm256_storeu_ps(o1 + j, _mm256_add_ps(_mm256_loadu_ps(o1 + j), vm));
                    }
#endif
                    for (; j < len; ++j) {
                        const float m = a[j] * g;
                        o0[j] += m;
                        o1[j] += m;
                    }
                } else {
                    const float sg = dot < 0.0f ? -1.0f : 1.0f;
                    const float em = 0.25f * (ea + eb + 2.0f * sg * dot);
                    const float es = 0.25f * (ea + eb - 2.0f * sg * dot);
                    const float g = sqrtf(seg_e / (em + 1e-12f));
                    const float width = es > MAX_SIDE_RATIO * em
                        ? sqrtf(MAX_SIDE_RATIO * em / es) : 1.0f;
                    const float mid_gain = 0.5f * g;
                    const float side_gain = ms_active1 ? 0.0f : mid_gain * width;
                    int j = 0;
#ifdef __AVX2__
                    const __m256 vmg = _mm256_set1_ps(mid_gain);
                    const __m256 vsg = _mm256_set1_ps(sg);
                    const __m256 vside = _mm256_set1_ps(side_gain);
                    for (; j + 8 <= len; j += 8) {
                        const __m256 vx = _mm256_loadu_ps(a + j);
                        const __m256 vy = _mm256_mul_ps(vsg, _mm256_loadu_ps(b + j));
                        const __m256 vm = _mm256_mul_ps(_mm256_add_ps(vx, vy), vmg);
                        const __m256 vs = _mm256_mul_ps(_mm256_sub_ps(vx, vy), vside);
                        _mm256_storeu_ps(o0 + j, _mm256_add_ps(_mm256_loadu_ps(o0 + j), _mm256_add_ps(vm, vs)));
                        _mm256_storeu_ps(o1 + j, _mm256_add_ps(_mm256_loadu_ps(o1 + j), _mm256_sub_ps(vm, vs)));
                    }
#endif
                    for (; j < len; ++j) {
                        const float x = a[j], y = sg * b[j];
                        const float m = (x + y) * mid_gain;
                        const float side = (x - y) * side_gain;
                        o0[j] += m + side;
                        o1[j] += m - side;
                    }
                }
            } else {
                const float g = sqrtf(seg_e / (ea + 1e-12f));
                if (fill_right_lr)
                    sbr_scale2(a, b, o0, o1, len, g, g);
                else
                    sbr_scale1(a, o0, len, g);
            }
        }
    }
}
