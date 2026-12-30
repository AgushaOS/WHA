#pragma once
#include "entropy_models.h"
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
#include "cabac_is_sbr.h"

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
    std::vector<int>      prev_src_long;
    std::vector<int>      prev_src_short;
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

inline void sbr_decode_cabac(SBRDecodeResult& result,
                             BacDec<BitReaderMSB>& bac,
                             CabacState& cabac,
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
    cabac_decode_sbr(bac, cabac, result.indices, expected_bands,
                     result.noise_flag.data(), result.rms_idx.data(), result.shape_mask.data(),
                     can_state_pred, pred_state);
    for (int idx : result.indices) {
        const int bits = sbr_bits(idx, expected_bands);
        result.rms[idx] = idx_to_step(result.rms_idx[idx], bits);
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

struct SbrWptTransfer {
    const float* A;
    const float* T_self;
    const float* T_lo;
    const float* T_hi;
};

static inline SbrWptTransfer sbr_get_wpt_transfer(int band_count) {
    static constexpr float A32[32] = {
        0.03353f, 0.13621f, 0.44836f, 0.16398f, 0.46030f, 1.79455f, 0.54765f, 0.19496f,
        0.39118f, 2.16630f, 7.18554f, 1.84025f, 0.65592f, 1.81750f, 0.63784f, 0.23490f,
        0.31623f, 1.88533f, 7.07333f, 2.62383f, 7.36257f, 28.75892f, 8.66877f, 1.56365f,
        0.77969f, 2.19123f, 7.17963f, 1.84057f, 0.65582f, 1.79293f, 0.54465f, 0.13405f
    };
    static constexpr float T_self32[32] = {
        1.0221f, 1.0181f, 0.9468f, 1.0118f, 0.9661f, 0.9502f, 0.9925f, 0.9484f,
        0.8908f, 1.0200f, 0.9543f, 0.9467f, 1.0115f, 0.9481f, 0.9718f, 0.8115f,
        0.7397f, 1.0164f, 0.9497f, 1.0101f, 0.9679f, 0.9590f, 0.9982f, 0.8734f,
        0.9480f, 1.0152f, 0.9535f, 0.9462f, 1.0113f, 0.9472f, 0.9943f, 1.0126f
    };
    static constexpr float T_lo32[32] = {
        0.0000f, 0.0172f, 0.0253f, 0.0539f, 0.0484f, 0.0150f, 0.0864f, 0.0610f,
        0.1044f, 0.0135f, 0.0256f, 0.0559f, 0.1564f, 0.0220f, 0.0822f, 0.0530f,
        0.2224f, 0.0130f, 0.0237f, 0.0557f, 0.0491f, 0.0165f, 0.0883f, 0.0682f,
        0.2521f, 0.0252f, 0.0259f, 0.0538f, 0.1577f, 0.0257f, 0.0865f, 0.0700f
    };
    static constexpr float T_hi32[32] = {
        0.0386f, 0.0598f, 0.0168f, 0.1304f, 0.0271f, 0.0183f, 0.0151f, 0.2292f,
        0.0353f, 0.0588f, 0.0083f, 0.0399f, 0.0284f, 0.0192f, 0.0114f, 0.3387f,
        0.0386f, 0.0604f, 0.0121f, 0.1285f, 0.0291f, 0.0170f, 0.0074f, 0.0930f,
        0.0305f, 0.0601f, 0.0081f, 0.0386f, 0.0281f, 0.0168f, 0.0087f, 0.0000f
    };
    static constexpr float A16[16] = {
        0.06703f, 0.27233f, 0.89649f, 0.32790f, 0.92030f, 3.58898f, 1.09526f, 0.38982f,
        0.78193f, 4.33278f, 14.37243f, 3.68060f, 1.31179f, 3.58541f, 1.08876f, 0.26780f
    };
    static constexpr float T_self16[16] = {
        1.0213f, 1.0181f, 0.9473f, 1.0119f, 0.9666f, 0.9515f, 0.9928f, 0.9487f,
        0.8911f, 1.0218f, 0.9574f, 0.9476f, 1.0113f, 0.9493f, 0.9947f, 1.0106f
    };
    static constexpr float T_lo16[16] = {
        0.0000f, 0.0172f, 0.0254f, 0.0543f, 0.0487f, 0.0154f, 0.0871f, 0.0615f,
        0.1050f, 0.0140f, 0.0261f, 0.0567f, 0.1571f, 0.0233f, 0.0860f, 0.0683f
    };
    static constexpr float T_hi16[16] = {
        0.0380f, 0.0594f, 0.0158f, 0.1298f, 0.0270f, 0.0176f, 0.0141f, 0.2282f,
        0.0348f, 0.0594f, 0.0084f, 0.0389f, 0.0288f, 0.0169f, 0.0088f, 0.0000f
    };
    if (band_count == 32) return { A32, T_self32, T_lo32, T_hi32 };
    if (band_count == 16) return { A16, T_self16, T_lo16, T_hi16 };
    return { nullptr, nullptr, nullptr, nullptr };
}

static inline void sbr_suppress_upper_edge(float* __restrict x, int n, bool odd_band, float alpha) {
    if (n < 4 || alpha <= 0.0f) return;
    float e_in = 0.0f;
    for (int j = 0; j < n; ++j) e_in += x[j] * x[j];
    if (e_in <= 1e-24f) return;
    const float c = odd_band ? (-0.5f * alpha) : (0.5f * alpha);
    float tmp[128];
    std::vector<float> heap;
    float* y = tmp;
    if (n > 128) { heap.resize(n); y = heap.data(); }
    float e_out = 0.0f;
    {
        const float v = x[0] + c * (x[0] + x[1]);
        y[0] = v;
        e_out += v * v;
    }
    for (int j = 1; j < n - 1; ++j) {
        const float v = x[j] + c * (x[j - 1] + x[j + 1]);
        y[j] = v;
        e_out += v * v;
    }
    {
        const float v = x[n - 1] + c * (x[n - 2] + x[n - 1]);
        y[n - 1] = v;
        e_out += v * v;
    }
    if (e_out > 1e-24f) {
        const float g = sqrtf(e_in / e_out);
        for (int j = 0; j < n; ++j) x[j] = y[j] * g;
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
    SBRDecodeResult&                 sbr,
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

    std::vector<int>& prev_src_vec = (band_count > 16) ? sbr.prev_src_long : sbr.prev_src_short;
    if ((int)prev_src_vec.size() != band_count)
        prev_src_vec.assign(band_count, -1);
    int* previous_source = prev_src_vec.data();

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

    float rms_comp[64];
    float edge_alpha[64];
    const int n_comp = std::min(band_count, 64);
    std::fill_n(rms_comp, n_comp, 1.0f);
    std::fill_n(edge_alpha, n_comp, 0.0f);

    const SbrWptTransfer wt = sbr_get_wpt_transfer(band_count);
    if (wt.A && band_count <= 64) {
        float D[64] = {};
        float X[64] = {};
        uint8_t is_sbr_b[64] = {};
        uint8_t need_energy[64] = {};
        for (int i : sbr.indices) {
            if (i < sbr_end) {
                is_sbr_b[i] = 1;
                if (i > 0) need_energy[i - 1] = 1;
                if (i + 1 < band_count) need_energy[i + 1] = 1;
            }
        }
        for (int b = 0; b < band_count; ++b) {
            const int nb = band_shapes[b];
            if (nb <= 0) continue;
            float u = 0.0f;
            if (is_sbr_b[b]) {
                const float r = sbr.rms[b];
                const SbrStereoMode bm = st ? static_cast<SbrStereoMode>(st->mode[b]) : SbrStereoMode::LR;
                u = (st && bm == SbrStereoMode::IS) ? (0.5f * r * r) : (r * r);
            } else if (need_energy[b] && active0[b]) {
                float e0 = 0.0f, e1 = 0.0f, dot_unused = 0.0f;
                if (st) {
                    sbr_stats(ch0_bands[b].data(), ch1_bands[b].data(), nb, e0, e1, dot_unused);
                    u = 0.5f * (e0 + e1) / (float)nb;
                } else {
                    sbr_stats(ch0_bands[b].data(), ch0_bands[b].data(), nb, e0, e1, dot_unused);
                    u = e0 / (float)nb;
                }
            } else {
                continue;
            }
            D[b] = u / wt.A[b];
            X[b] = D[b];
        }

        float t_lo_eff[64];
        for (int b = 0; b < band_count; ++b) t_lo_eff[b] = wt.T_lo[b];
        for (int i : sbr.indices) {
            if (i >= sbr_end || i + 1 >= band_count) break;
            if (wt.T_lo[i + 1] > 0.08f && D[i] > 1e-24f && D[i + 1] < 0.5f * D[i]) {
                const float ratio = D[i + 1] / D[i];
                const float a = std::clamp((0.5f - ratio) * 1.9f, 0.0f, 0.95f);
                edge_alpha[i] = a;
                t_lo_eff[i + 1] = wt.T_lo[i + 1] * (1.0f - 0.72f * a);
            }
        }

        for (int pass = 0; pass < 2; ++pass) {
            for (int i : sbr.indices) {
                if (i >= sbr_end) break;
                const float w_lo = (i > 0 && !is_sbr_b[i - 1]) ? 0.70f : 1.0f;
                const float w_hi = (i + 1 < band_count && !is_sbr_b[i + 1]) ? 0.70f : 1.0f;
                const float leak_lo = (i > 0) ? w_lo * t_lo_eff[i] * X[i - 1] : 0.0f;
                const float leak_hi = (i + 1 < band_count) ? w_hi * wt.T_hi[i] * X[i + 1] : 0.0f;
                const float target = (D[i] - leak_lo - leak_hi) / wt.T_self[i];
                X[i] = std::clamp(target, 0.0f, D[i]);
            }
        }
        for (int i : sbr.indices) {
            if (i >= sbr_end) break;
            rms_comp[i] = (D[i] > 1e-24f) ? sqrtf(X[i] / D[i]) : 0.0f;
        }
    }

    constexpr int IDEAL_DISTANCE = 2;
    constexpr float MIN_SIDE_RATIO = 0.01f;
    constexpr float MAX_SIDE_RATIO = 0.5f;

    for (int i : sbr.indices) {
        if (i >= sbr_end)
            break;

        const int N = band_shapes[i];
        if (N <= 0)
            continue;

        const float target_rms = sbr.rms[i] * (i < 64 ? rms_comp[i] : 1.0f);
        int source_band = -1;

        if (!sbr.noise_flag[i] && avail_count > 0) {
            const int target_plus = i + IDEAL_DISTANCE;
            const int prev_s = previous_source[i];
            auto find_source = [&](bool allow_prev) {
                int best_dist = INT_MAX;
                for (int k = 0; k < avail_count; ++k) {
                    const int src = available_sources[k];
                    if (source_used[src] || (!allow_prev && src == prev_s))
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

            find_source(false);
            if (source_band < 0) {
                std::memset(source_used, 0, (size_t)band_count);
                find_source(false);
            }
            if (source_band < 0) {
                find_source(true);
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
                } else if (out1 && !st->active1[i]) {
                    for (int s = 0; s < 4; ++s)
                        sbr_fill_noise_stereo<false>(out0, out1, w, starts[s], ends[s], g0_arr[s], g0_arr[s]);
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
                } else if (out1 && !st->active1[i]) {
                    const float g = sqrtf(seg_e / len);
                    sbr_fill_noise_stereo<false>(out0, out1, w, starts[s], ends[s], g, g);
                } else {
                    sbr_fill_noise<false>(out0, w, starts[s], ends[s], sqrtf(seg_e / len));
                }
            }
#endif
            if (i < 64 && edge_alpha[i] > 0.0f) {
                const bool odd_b = (i & 1) != 0;
                sbr_suppress_upper_edge(out0, N, odd_b, edge_alpha[i]);
                if (out1 && (mode == SbrStereoMode::IS || mode == SbrStereoMode::MS || !st->active1[i]))
                    sbr_suppress_upper_edge(out1, N, odd_b, edge_alpha[i]);
            }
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
        const bool flip_parity = ((source_band ^ i) & 1) != 0;
        if (__builtin_expect(M < N || flip_parity, 0)) {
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
                if (M >= N && flip_parity) {
                    int j = 0;
#ifdef __AVX2__
                    const __m256 vsgn = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
                    for (; j + 8 <= N; j += 8)
                        _mm256_storeu_ps(wa + j, _mm256_xor_ps(_mm256_loadu_ps(src_a + j), vsgn));
#endif
                    for (; j < N; ++j) wa[j] = (j & 1) ? -src_a[j] : src_a[j];
                } else {
                    int idx = 0;
                    for (int j = 0; j < N; ++j) {
                        const float v = a_vec[idx];
                        wa[j] = (flip_parity && (j & 1)) ? -v : v;
                        if (++idx == M) idx = 0;
                    }
                }
                wb = wa;
            } else {
                if (M >= N && flip_parity) {
                    int j = 0;
#ifdef __AVX2__
                    const __m256 vsgn = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
                    for (; j + 8 <= N; j += 8) {
                        _mm256_storeu_ps(wa + j, _mm256_xor_ps(_mm256_loadu_ps(src_a + j), vsgn));
                        _mm256_storeu_ps(wb + j, _mm256_xor_ps(_mm256_loadu_ps(src_b + j), vsgn));
                    }
#endif
                    for (; j < N; ++j) {
                        wa[j] = (j & 1) ? -src_a[j] : src_a[j];
                        wb[j] = (j & 1) ? -src_b[j] : src_b[j];
                    }
                } else {
                    int idx = 0;
                    for (int j = 0; j < N; ++j) {
                        const float va = a_vec[idx], vb = b_vec[idx];
                        const bool neg = flip_parity && (j & 1);
                        wa[j] = neg ? -va : va;
                        wb[j] = neg ? -vb : vb;
                        if (++idx == M) idx = 0;
                    }
                }
            }
            src_a = wa;
            src_b = wb;
        }

        const bool fill_right_lr = st && !st->active1[i];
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
                const float g0 = sqrtf(seg_e / (ea + 1e-12f));
                if (fill_right_lr) {
                    const float g1 = (a == b) ? g0 : sqrtf(seg_e / (eb + 1e-12f));
                    sbr_scale2(a, b, o0, o1, len, g0, g1);
                } else {
                    sbr_scale1(a, o0, len, g0);
                }
            }
        }
        if (i < 64 && edge_alpha[i] > 0.0f) {
            const bool odd_b = (i & 1) != 0;
            sbr_suppress_upper_edge(out0, N, odd_b, edge_alpha[i]);
            if (out1 && (mode == SbrStereoMode::IS || mode == SbrStereoMode::MS || fill_right_lr))
                sbr_suppress_upper_edge(out1, N, odd_b, edge_alpha[i]);
        }
    }
}
