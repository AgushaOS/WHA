#pragma once
#include <vector>
#include <array>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <climits>
#include <immintrin.h>
#include "codec_utils.h"
#include "sbr_common.h"
#include "pred_state.h"
#include "entropy_encoder.h"
#include "entropy_models.h"
#include "cabac_is_sbr.h"
#include "stats_dump.h"

extern float SBR_W0;
extern float SBR_W1;

inline void get_sbr_shape_weights(uint8_t mask, float w0, float w1, float out[4]) {
    float sum = 0.0f;

    for (int i = 0; i < 4; ++i) {
        out[i] = (mask & (1 << i)) ? w1 : w0;
        sum += out[i];
    }

    const float inv_sum = 1.0f / sum;

    for (int i = 0; i < 4; ++i)
        out[i] *= inv_sum;
}

struct SBREncodeResult {
    std::vector<uint8_t>  noise_flag;
    std::vector<uint32_t> rms_idx;
    std::vector<uint8_t>  shape_mask;
    int                   sbr_end = 0;
};

struct SbrAnalyzeShapeTable {
    alignas(32) float weights[4][16];
    alignas(32) float weight_norm[16];
    float cached_w0 = -1.0f;
    float cached_w1 = -1.0f;

    void ensure(float w0, float w1) {
        if (cached_w0 == w0 && cached_w1 == w1) return;
        cached_w0 = w0;
        cached_w1 = w1;
        for (int m = 0; m < 16; ++m) {
            float w[4];
            get_sbr_shape_weights((uint8_t)m, w0, w1, w);
            float norm = 0.0f;
            for (int s = 0; s < 4; ++s) {
                weights[s][m] = w[s];
                norm += w[s] * w[s];
            }
            weight_norm[m] = norm;
        }
    }
};

template <typename ActiveVec>
inline void sbr_analyze_into(
    const std::vector<std::vector<float>>& ch0_original,
    const ActiveVec&                       active0,
    int sbr_end,
    int band_count,
    float w0,
    float w1,
    SBREncodeResult& result,
    int pan_start = INT_MAX,
    const std::vector<std::vector<float>>* left = nullptr,
    const std::vector<std::vector<float>>* right = nullptr)
{
    result.sbr_end = sbr_end;
    if ((int)result.noise_flag.size() != band_count) {
        result.noise_flag.assign(band_count, 0);
        result.rms_idx.assign(band_count, 0);
        result.shape_mask.assign(band_count, 0);
    }
    if (sbr_end <= 0) return;

    constexpr float sparsity_limit = 0.35f;

    static thread_local SbrAnalyzeShapeTable table;
    table.ensure(w0, w1);

    const int limit = std::min({
        sbr_end,
        band_count,
        (int)ch0_original.size(),
        (int)active0.size()
    });

    for (int i = 0; i < limit; ++i) {
        if (active0[i])
            continue;

        const bool pan = i >= pan_start;
        const float* src[2] = { pan ? (*left)[i].data() : ch0_original[i].data(),
                                pan ? (*right)[i].data() : nullptr };
        const int chans = pan ? 2 : 1;
        const int N = pan ? (int)(*left)[i].size() : (int)ch0_original[i].size();

        if (N == 0) {
            result.noise_flag[i] = 0;
            result.rms_idx[i] = 0;
            result.shape_mask[i] = 0;
            continue;
        }

        float seg_max[4];
        float sum_sq = 0.0f;
        float sum_abs = 0.0f;

#ifdef __AVX2__
        const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
        __m256 vabs_tot = _mm256_setzero_ps();
        __m256 vsq_tot  = _mm256_setzero_ps();
        for (int s = 0; s < 4; ++s) {
            const int start = (s * N) >> 2;
            const int end = ((s + 1) * N) >> 2;
            float local_max = 0.0f;
            for (int c = 0; c < chans; ++c) {
                const float* __restrict x = src[c];
                int j = start;
                if (end - start >= 8) {
                    __m256 vmax = _mm256_setzero_ps();
                    for (; j + 8 <= end; j += 8) {
                        const __m256 v = _mm256_loadu_ps(x + j);
                        const __m256 a = _mm256_and_ps(v, abs_mask);
                        vmax = _mm256_max_ps(vmax, a);
                        vabs_tot = _mm256_add_ps(vabs_tot, a);
                        vsq_tot  = _mm256_add_ps(vsq_tot, _mm256_mul_ps(v, v));
                    }
                    __m128 q = _mm_max_ps(_mm256_castps256_ps128(vmax),
                                          _mm256_extractf128_ps(vmax, 1));
                    q = _mm_max_ps(q, _mm_movehl_ps(q, q));
                    const float m = _mm_cvtss_f32(_mm_max_ss(q, _mm_shuffle_ps(q, q, 1)));
                    if (m > local_max) local_max = m;
                }
                for (; j < end; ++j) {
                    const float a = fabsf(x[j]);
                    sum_sq += a * a;
                    sum_abs += a;
                    if (a > local_max) local_max = a;
                }
            }
            seg_max[s] = local_max;
        }
        const auto hsum = [](__m256 v) {
            __m128 q = _mm_add_ps(_mm256_castps256_ps128(v),
                                  _mm256_extractf128_ps(v, 1));
            q = _mm_add_ps(q, _mm_movehl_ps(q, q));
            return _mm_cvtss_f32(_mm_add_ss(q, _mm_shuffle_ps(q, q, 1)));
        };
        sum_abs += hsum(vabs_tot);
        sum_sq  += hsum(vsq_tot);
#else
        for (int s = 0; s < 4; ++s) {
            const int start = (s * N) >> 2;
            const int end = ((s + 1) * N) >> 2;
            float local_max = 0.0f;
            for (int c = 0; c < chans; ++c) {
                for (int j = start; j < end; ++j) {
                    const float a = fabsf(src[c][j]);
                    sum_sq += a * a;
                    sum_abs += a;
                    if (a > local_max) local_max = a;
                }
            }
            seg_max[s] = local_max;
        }
#endif

        if (sum_sq == 0.0f) {
            result.shape_mask[i] = 0;
            result.noise_flag[i] = 0;
            result.rms_idx[i] = 0;
            continue;
        }

        const float inv_max =
            1.0f / (seg_max[0] + seg_max[1] +
                    seg_max[2] + seg_max[3] + 1e-12f);

        float p[4];
        float target_norm = 0.0f;
        for (int s = 0; s < 4; ++s) {
            p[s] = seg_max[s] * inv_max;
            target_norm += p[s] * p[s];
        }

        uint8_t best_mask = 0;
#ifdef __AVX2__
        __m256 err[2];
        const __m256 vp0 = _mm256_set1_ps(p[0]);
        const __m256 vp1 = _mm256_set1_ps(p[1]);
        const __m256 vp2 = _mm256_set1_ps(p[2]);
        const __m256 vp3 = _mm256_set1_ps(p[3]);
        const __m256 vtn = _mm256_set1_ps(target_norm);
        for (int h = 0; h < 2; ++h) {
            const int off = 8 * h;
            __m256 dot = _mm256_mul_ps(vp0, _mm256_load_ps(table.weights[0] + off));
            dot = _mm256_add_ps(dot, _mm256_mul_ps(vp1, _mm256_load_ps(table.weights[1] + off)));
            dot = _mm256_add_ps(dot, _mm256_mul_ps(vp2, _mm256_load_ps(table.weights[2] + off)));
            dot = _mm256_add_ps(dot, _mm256_mul_ps(vp3, _mm256_load_ps(table.weights[3] + off)));
            err[h] = _mm256_sub_ps(
                _mm256_add_ps(vtn, _mm256_load_ps(table.weight_norm + off)),
                _mm256_add_ps(dot, dot));
        }
        __m256 lo = _mm256_min_ps(err[0], err[1]);
        lo = _mm256_min_ps(lo, _mm256_permute2f128_ps(lo, lo, 1));
        lo = _mm256_min_ps(lo, _mm256_permute_ps(lo, 0x4E));
        lo = _mm256_min_ps(lo, _mm256_permute_ps(lo, 0xB1));
        const unsigned hit =
            (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(err[0], lo, _CMP_EQ_OQ)) |
            (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(err[1], lo, _CMP_EQ_OQ)) << 8;
        if (hit) best_mask = (uint8_t)__builtin_ctz(hit);
#else
        float best_err = 1e9f;
        for (int m = 0; m < 16; ++m) {
            float dot = 0.0f;
            for (int s = 0; s < 4; ++s)
                dot += p[s] * table.weights[s][m];
            const float e = target_norm + table.weight_norm[m] - 2.0f * dot;
            if (e < best_err) { best_err = e; best_mask = (uint8_t)m; }
        }
#endif

        result.shape_mask[i] = best_mask;

        const float rms = sqrtf(sum_sq / (float)N);

        result.noise_flag[i] =
            (sum_abs * sum_abs >
             sparsity_limit * (float)(N * chans) * sum_sq) ? 1 : 0;

        const int sb = sbr_bits(i, band_count);
        result.rms_idx[i] = sbr_rms_to_index(rms, sb);
    }
}

inline SBREncodeResult sbr_analyze(
    const std::vector<std::vector<float>>& ch0_original,
    const std::vector<bool>&               active0,
    int sbr_end,
    int band_count,
    float w0,
    float w1)
{
    SBREncodeResult result;
    sbr_analyze_into(ch0_original, active0, sbr_end, band_count, w0, w1, result);
    return result;
}

inline void sbr_write_cabac(
    BacEnc<BitWriterMSB>& bac,
    CabacState& cabac,
    const SBREncodeResult& sbr,
    const std::vector<int>& sbr_indices,
    bool can_state_pred,
    const ModeState& pred_state)
{
    if (sbr_indices.empty()) return;
    cabac_encode_sbr(bac, cabac, sbr_indices,
                     static_cast<int>(sbr.noise_flag.size()),
                     sbr.noise_flag.data(), sbr.rms_idx.data(), sbr.shape_mask.data(),
                     can_state_pred, pred_state);
}
