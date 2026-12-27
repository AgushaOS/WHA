#pragma once
#include <vector>
#include <array>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <immintrin.h>
#include "codec_utils.h"
#include "sbr_common.h"
#include "pred_state.h"
#include "entropy_encoder.h"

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
    SBREncodeResult& result)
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

        const float* __restrict x = ch0_original[i].data();
        const int N = (int)ch0_original[i].size();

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
            int j = start;
            float local_max = 0.0f;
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
                local_max = _mm_cvtss_f32(_mm_max_ss(q, _mm_shuffle_ps(q, q, 1)));
            }
            for (; j < end; ++j) {
                const float a = fabsf(x[j]);
                sum_sq += a * a;
                sum_abs += a;
                if (a > local_max) local_max = a;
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
            for (int j = start; j < end; ++j) {
                const float a = fabsf(x[j]);
                sum_sq += a * a;
                sum_abs += a;
                if (a > local_max) local_max = a;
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
             sparsity_limit * (float)N * sum_sq) ? 1 : 0;

        const int sb = get_scale_bits_sbr(i, band_count);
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

constexpr std::array<std::array<uint16_t, 16>, 16> sbr_make_shape_codes() {
    std::array<std::array<uint16_t, 16>, 16> t{};
    for (int c = 0; c < 16; ++c)
        t[c] = sbr_canonical_codes(SBR_SHAPE_LEN[c]);
    return t;
}

inline void sbr_write_to_stream(
    BitWriterMSB& writer,
    const SBREncodeResult& sbr,
    const std::vector<int>& sbr_indices,
    bool can_state_pred,
    const ModeState& pred_state)
{
    const int count = std::min((int)sbr_indices.size(), SBR_MAX_BANDS);
    if (count == 0)
        return;

    const int bands = (int)sbr.noise_flag.size();
    const int half_bands = bands / 2;
    const size_t pvalid_sz = pred_state.prev_sbr_valid.size();
    const uint8_t* pvalid = pred_state.prev_sbr_valid.data();
    const uint8_t* pnoise = pred_state.prev_sbr_noise.data();
    const uint32_t* prms  = pred_state.prev_sbr_rms.data();

    const uint8_t* pshape = pred_state.prev_sbr_shape.data();

    uint8_t residual[SBR_MAX_BANDS];
    uint8_t sbits[SBR_MAX_BANDS];
    int16_t cur_rms[SBR_MAX_BANDS];
    int16_t hist_rms[SBR_MAX_BANDS];

    bool any_residual = false, any_history = false, shape_all_match = true;
    for (int n = 0; n < count; ++n) {
        const int idx = sbr_indices[n];
        const bool hist = can_state_pred && (size_t)idx < pvalid_sz && pvalid[idx];
        sbits[n] = (idx < half_bands) ? 8 : (uint8_t)SBR_RMS_BITS;
        cur_rms[n] = (int16_t)sbr.rms_idx[idx];
        hist_rms[n] = hist ? (int16_t)prms[idx] : -1;
        const int predicted = hist ? (pnoise[idx] != 0) : 1;
        residual[n] = (uint8_t)((sbr.noise_flag[idx] != 0) ^ predicted);
        any_residual |= residual[n] != 0;
        any_history |= hist;
        const uint8_t psh = hist ? (pshape[idx] & 0x0Fu) : 0u;
        if ((sbr.shape_mask[idx] & 0x0Fu) != psh) shape_all_match = false;
    }
    writer.write_bits_masked(any_residual ? 1u : 0u, 1);
    if (any_residual) {
        if (count >= 8) {
            int hc = 0, nb = 0, nbb = 0;
            for (int n = 0; n < count; ++n) {
                nb = (nb << 1) | residual[n];
                if (++nbb == 4) { hc += IS_INV_HUFF_LEN[nb]; nb = 0; nbb = 0; }
            }
            if (nbb) hc += IS_INV_HUFF_LEN[nb << (4 - nbb)];
            const bool use_huff = (hc < count);
            writer.write_bits_masked(use_huff ? 0u : 1u, 1);
            if (use_huff) {
                nb = 0; nbb = 0;
                for (int n = 0; n < count; ++n) {
                    nb = (nb << 1) | residual[n];
                    if (++nbb == 4) {
                        writer.write_bits_masked(IS_INV_HUFF_CODE[nb], IS_INV_HUFF_LEN[nb]);
                        nb = 0; nbb = 0;
                    }
                }
                if (nbb) {
                    nb <<= (4 - nbb);
                    writer.write_bits_masked(IS_INV_HUFF_CODE[nb], IS_INV_HUFF_LEN[nb]);
                }
            } else {
                for (int n = 0; n < count; ++n)
                    writer.write_bits_masked(residual[n], 1);
            }
        } else {
            for (int n = 0; n < count; ++n)
                writer.write_bits_masked(residual[n], 1);
        }
    }

    int16_t predicted[SBR_PRED_MODES][SBR_MAX_BANDS];
    int cost[SBR_PRED_MODES] = {};
    const int first_mode = any_history ? 0 : SBR_MODE_FREQ;
    const int last_mode = any_history ? SBR_PRED_MODES - 1 : SBR_MODE_FREQ;
    bool rms_mode0_all_zero = any_history;

    for (int mode = first_mode; mode <= last_mode; ++mode) {
        int prev_bits = 0, prev_value = 0, prev_hist = -1;
        for (int n = 0; n < count; ++n) {
            const int bits = sbits[n];
            const int time = hist_rms[n];
            int p;
            if (n == 0) {
                p = (mode == SBR_MODE_FREQ) ? -1 : time;
            } else {
                const int freq = sbr_convert_index(prev_value, prev_bits, bits);
                if (mode == SBR_MODE_FREQ || time < 0)
                    p = freq;
                else if (mode == 0 || prev_hist < 0)
                    p = time;
                else {
                    const int slope = time - sbr_convert_index(prev_hist, prev_bits, bits);
                    p = std::clamp(freq + slope, 0, (1 << bits) - 1);
                }
            }
            predicted[mode][n] = (int16_t)p;
            const int cur = cur_rms[n];
            if (mode == 0 && (p < 0 || cur != p)) rms_mode0_all_zero = false;
            if (p < 0) {
                cost[mode] += bits;
            } else {
                const int sym = std::min((int)zigzag_encode(cur - p), SBR_RMS_ESC);
                cost[mode] += SBR_RMS_LEN[mode][sym];
                if (sym == SBR_RMS_ESC)
                    cost[mode] += bits;
            }
            prev_bits = bits;
            prev_value = cur;
            prev_hist = time;
        }
    }

    if (rms_mode0_all_zero) {
        writer.write_bits_masked(3u, 2);
    } else {
        int best = first_mode;
        for (int mode = first_mode + 1; mode <= last_mode; ++mode)
            if (cost[mode] < cost[best]) best = mode;
        if (any_history)
            writer.write_bits_masked((uint32_t)best, 2);

        static constexpr std::array<uint16_t, SBR_RMS_SYMS> rms_codes[SBR_PRED_MODES] = {
            sbr_canonical_codes(SBR_RMS_LEN[0]),
            sbr_canonical_codes(SBR_RMS_LEN[1]),
            sbr_canonical_codes(SBR_RMS_LEN[2])
        };
        for (int n = 0; n < count; ++n) {
            const int cur = cur_rms[n];
            const int bits = sbits[n];
            const int p = predicted[best][n];
            if (p < 0) {
                writer.write_bits_masked((uint32_t)cur, bits);
                continue;
            }
            const int sym = std::min((int)zigzag_encode(cur - p), SBR_RMS_ESC);
            writer.write_bits_masked(rms_codes[best][sym], SBR_RMS_LEN[best][sym]);
            if (sym == SBR_RMS_ESC)
                writer.write_bits_masked((uint32_t)cur, bits);
        }
    }

    writer.write_bits_masked(shape_all_match ? 1u : 0u, 1);
    if (!shape_all_match) {
        static constexpr auto shape_codes = sbr_make_shape_codes();
        unsigned context = 0;
        for (int n = 0; n < count; ++n) {
            const unsigned mask = sbr.shape_mask[sbr_indices[n]] & 0x0Fu;
            writer.write_bits_masked(shape_codes[context][mask], SBR_SHAPE_LEN[context][mask]);
            context = mask;
        }
    }
}
