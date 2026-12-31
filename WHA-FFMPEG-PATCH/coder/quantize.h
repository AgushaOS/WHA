#ifndef QUANTIZE_H
#define QUANTIZE_H
 
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include "simd_utils.h"
#include "codec_utils.h"
 
inline float percentile95_abs_fast(const float* __restrict arr, size_t len) {
    if (len == 0) return 0.0f;
    const size_t idx = len * 95 / 100;
    const size_t k_from_top = len - 1 - idx; 
    if (__builtin_expect(k_from_top < 4, 1)) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (size_t i = 0; i < len; ++i) {
            const float a = std::abs(arr[i]);
            if (a > t3) {
                if (a > t1) {
                    if (a > t0) { t3 = t2; t2 = t1; t1 = t0; t0 = a; }
                    else        { t3 = t2; t2 = t1; t1 = a; }
                } else {
                    if (a > t2) { t3 = t2; t2 = a; }
                    else        { t3 = a; }
                }
            }
        }
        return (k_from_top == 3) ? t3 : (k_from_top == 2) ? t2 : (k_from_top == 1) ? t1 : t0;
    }
    static thread_local std::vector<float> tmp;
    tmp.resize(len);
    for (size_t i = 0; i < len; ++i) tmp[i] = std::abs(arr[i]);
    std::nth_element(tmp.begin(), tmp.begin() + idx, tmp.end());
    return tmp[idx];
}

inline float percentile95_abs(const std::vector<float>& arr) {
    return percentile95_abs_fast(arr.data(), arr.size());
}

inline void percentiles_1bit_fast(const float* __restrict arr, size_t len,
                                  float& p90_out, float& p95_out, float& p98_out) {
    if (len == 0) { p90_out = p95_out = p98_out = 0.0f; return; }
    const size_t idx90 = len * 90 / 100;
    const size_t idx95 = len * 95 / 100;
    const size_t idx98 = (len >= 2) ? (len - 2) : 0;
    const size_t k90 = len - 1 - idx90; 
    const size_t k95 = len - 1 - idx95; 
    const size_t k98 = len - 1 - idx98; 
    if (__builtin_expect(k90 < 8, 1)) {
        float top[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        for (size_t i = 0; i < len; ++i) {
            const float a = std::abs(arr[i]);
            if (a > top[7]) {
                int j = 6;
                while (j >= 0 && a > top[j]) {
                    top[j + 1] = top[j];
                    --j;
                }
                top[j + 1] = a;
            }
        }
        p90_out = top[k90];
        p95_out = top[k95];
        p98_out = top[k98];
        return;
    }
    static thread_local std::vector<float> tmp;
    tmp.resize(len);
    for (size_t i = 0; i < len; ++i) tmp[i] = std::abs(arr[i]);
    std::nth_element(tmp.begin(), tmp.begin() + idx90, tmp.end());
    p90_out = tmp[idx90];
    std::nth_element(tmp.begin() + idx90 + 1, tmp.begin() + idx95, tmp.end());
    p95_out = tmp[idx95];
    std::nth_element(tmp.begin() + idx95 + 1, tmp.begin() + idx98, tmp.end());
    p98_out = tmp[idx98];
}
 
inline float compute_powerlaw_deadzone(
    float inv_step,
    float step,
    float rms,
    float target_kbps)
{
    if (step < 1e-12f)
        return 0.0f;
 
    if (target_kbps > 128.0f)
        return 0.55f * step;
 
    const float energy_ratio = rms * inv_step;
    if (energy_ratio >= 3.0f)
        return 0.75f * step;
 
    float mult = 0.55f + 0.10f * fast_log2f_pos(1.0f + energy_ratio);
    mult = std::clamp(mult, 0.50f, 0.75f);
    return mult * step;
}
 
struct TemporalMaskingState {
    std::vector<float> prev_effective_rms;
    bool initialized = false;
 
    float decay_factor = 0.85f;
};
 
struct QuantResult {
    std::vector<float> scales;
    std::vector<std::vector<int32_t>> quantized_per_level;
    std::vector<uint32_t> scale_idx;
};
 
inline TemporalMaskingState* tm_state = nullptr;
 
static inline int32_t fast_round_to_i32(float x) {
    static constexpr float HALF_M1 = 0.4999999701976776123046875f;
    return static_cast<int32_t>(x + (x < 0.0f ? -HALF_M1 : HALF_M1));
}
 
#ifdef WHA_AVX2
static inline __m256 fast_log2_ps_pos(__m256 x) {
    const __m256i bias = _mm256_set1_epi32(0x3f3504f3);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256i bits = _mm256_castps_si256(x);
    const __m256i e = _mm256_srai_epi32(_mm256_sub_epi32(bits, bias), 23);
    const __m256 m = _mm256_castsi256_ps(_mm256_sub_epi32(bits, _mm256_slli_epi32(e, 23)));
    const __m256 u = _mm256_sub_ps(m, one);
    __m256 p = _mm256_fmadd_ps(u, _mm256_set1_ps(-0.310f), _mm256_set1_ps(0.4808983f));
    p = _mm256_fmadd_ps(u, p, _mm256_set1_ps(-0.7213475f));
    p = _mm256_fmadd_ps(u, p, _mm256_set1_ps(1.4426950f));
    return _mm256_fmadd_ps(u, p, _mm256_cvtepi32_ps(e));
}
#endif
 
inline void quantize_single_channel_into(
    const std::vector<std::vector<float>>& coeffs,
    const std::vector<int>& bits_per_level,
    float target_kbps,
    float true_num_channels,
    QuantResult& out)
{
    const int band_count = static_cast<int>(coeffs.size());
    if (band_count == 0) {
        out.scales.clear();
        out.scale_idx.clear();
        out.quantized_per_level.clear();
        return;
    }
 
    if (tm_state && !tm_state->initialized) {
        tm_state->prev_effective_rms.assign(band_count, 0.0f);
        tm_state->initialized = true;
    }
 
    out.scales.resize(band_count);
    out.scale_idx.resize(band_count);
    out.quantized_per_level.resize(band_count);
 
    float deadzone_scale = 1.0f;
    if (target_kbps > 64.0f && target_kbps <= 128.0f) {
        float t = (target_kbps - 96.0f) / (320.0f - 96.0f);
        t = std::clamp(t, 0.0f, 1.0f);
        deadzone_scale = 1.0f - t * std::sqrt(t);
    }
    deadzone_scale = std::clamp(deadzone_scale, 0.0f, 1.0f);
 
    const int block_size = std::max(4, 256 / band_count);
    const float inv_bs = 1.0f / static_cast<float>(block_size);
    static thread_local std::vector<float> block_data;
    const bool low_bitrate = (target_kbps / true_num_channels < 96.0f);
    const float mult = low_bitrate ? 16.0f : 1.0f;
    const float inv_mult = low_bitrate ? (1.0f / 16.0f) : 1.0f;
    const bool const_deadzone = (target_kbps > 128.0f) && !tm_state;
 
#ifdef WHA_AVX2
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 vhalf_m1  = _mm256_set1_ps(0.4999999701976776123046875f);
#endif
 
    for (int l = 0; l < band_count; ++l) {
        const int bbits = bits_per_level[l];
        const int sbits = scale_bits(l, band_count);
        const ScaleStepTable& steps = g_scale_quant_tables[sbits];
        const size_t len = coeffs[l].size();
        auto& output = out.quantized_per_level[l];
        if (len == 0 || bbits <= 0) {
            out.scales[l] = 0.0f;
            out.scale_idx[l] = 0u;
            output.resize(len);
            if (len > 0) std::memset(output.data(), 0, len * sizeof(int32_t));
            if (tm_state) tm_state->prev_effective_rms[l] = 0.0f;
            continue;
        }
 
        const float* __restrict arr = coeffs[l].data();
        if (bbits == 1) {
            float band_energy = 0.0f;
            size_t ei = 0;
#ifdef WHA_AVX2
            __m256 vsq = _mm256_setzero_ps();
            for (; ei + 8 <= len; ei += 8) {
                const __m256 v = _mm256_loadu_ps(arr + ei);
                vsq = _mm256_fmadd_ps(v, v, vsq);
            }
            band_energy = simd::hsum(vsq);
#endif
            for (; ei < len; ++ei) band_energy += arr[ei] * arr[ei];

            float p90 = 0.0f, p95 = 0.0f, p98 = 0.0f;
            percentiles_1bit_fast(arr, len, p90, p95, p98);
            const float s_pct = std::max(0.5f * (p90 + p95), 0.65f * p98);

            output.resize(len);
            int32_t* __restrict dst = output.data();
            if (s_pct < 1e-12f) {
                out.scales[l] = 0.0f;
                out.scale_idx[l] = 0u;
                std::memset(dst, 0, len * sizeof(int32_t));
                if (tm_state) tm_state->prev_effective_rms[l] = 0.0f;
                continue;
            }

            const float thresh = 0.60f * s_pct;
            float sum_abs_kept = 0.0f;
            int kept_count = 0;
            size_t qi = 0;
#ifdef WHA_AVX2
            const __m256 vth = _mm256_set1_ps(thresh);
            const __m256i vpos1 = _mm256_set1_epi32(1);
            const __m256i vneg1 = _mm256_set1_epi32(-1);
            const __m256i vsign_i = _mm256_set1_epi32(static_cast<int>(0x80000000u));
            __m256 vsum_abs = _mm256_setzero_ps();
            __m256i vkept = _mm256_setzero_si256();
            for (; qi + 8 <= len; qi += 8) {
                const __m256 v = _mm256_loadu_ps(arr + qi);
                const __m256 av = _mm256_andnot_ps(sign_mask, v);
                const __m256 keep = _mm256_cmp_ps(av, vth, _CMP_GE_OQ);
                const __m256i keep_i = _mm256_castps_si256(keep);
                const __m256i is_neg = _mm256_srai_epi32(_mm256_and_si256(_mm256_castps_si256(v), vsign_i), 31);
                const __m256i sgn = _mm256_blendv_epi8(vpos1, vneg1, is_neg);
                const __m256i q = _mm256_and_si256(sgn, keep_i);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + qi), q);
                vsum_abs = _mm256_add_ps(vsum_abs, _mm256_and_ps(av, keep));
                vkept = _mm256_sub_epi32(vkept, keep_i);
            }
            sum_abs_kept = simd::hsum(vsum_abs);
            {
                __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(vkept), _mm256_extracti128_si256(vkept, 1));
                s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
                s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
                kept_count = _mm_cvtsi128_si32(s128);
            }
#endif
            for (; qi < len; ++qi) {
                const float v = arr[qi];
                const float av = std::abs(v);
                if (av >= thresh) {
                    dst[qi] = (v >= 0.0f) ? 1 : -1;
                    sum_abs_kept += av;
                    ++kept_count;
                } else {
                    dst[qi] = 0;
                }
            }

            if (kept_count > 0) {
                const float inv_k = 1.0f / static_cast<float>(kept_count);
                const float s_mse = sum_abs_kept * inv_k;
                const float s_e   = std::sqrt(band_energy * inv_k);
                const float new_step = std::min(s_e, 1.15f * s_mse);
                const uint32_t new_idx = get_scale_idx(new_step * inv_mult, sbits);
                out.scale_idx[l] = new_idx;
                out.scales[l]    = steps.lut[new_idx];
            } else {
                out.scale_idx[l] = 0u;
                out.scales[l]    = 0.0f;
            }
            if (tm_state) tm_state->prev_effective_rms[l] = std::sqrt(band_energy / static_cast<float>(len) + 1e-12f);
            continue;
        }

        const int num_blocks = static_cast<int>((len + block_size - 1) / block_size);
        float max_abs = 0.0f;
        float band_energy = 0.0f;
 
        if (const_deadzone) {
#ifdef WHA_AVX2
            size_t i = 0;
            __m256 vmax = _mm256_setzero_ps();
            __m256 vsq  = _mm256_setzero_ps();
            for (; i + 8 <= len; i += 8) {
                const __m256 v = _mm256_loadu_ps(arr + i);
                vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, v));
                vsq  = _mm256_fmadd_ps(v, v, vsq);
            }
            max_abs = simd::hmax(vmax);
            band_energy = simd::hsum(vsq);
            for (; i < len; ++i) {
                const float v = arr[i];
                const float av = std::abs(v);
                if (av > max_abs) max_abs = av;
                band_energy += v * v;
            }
#else
            for (size_t i = 0; i < len; ++i) {
                const float v = arr[i];
                const float av = std::abs(v);
                if (av > max_abs) max_abs = av;
                band_energy += v * v;
            }
#endif
        } else {
            if (static_cast<int>(block_data.size()) < num_blocks)
                block_data.resize(num_blocks);
#ifdef WHA_AVX2
            if (block_size == 8 && (len & 7u) == 0) {
                __m256 vmax = _mm256_setzero_ps();
                for (int b = 0; b < num_blocks; ++b) {
                    const __m256 v = _mm256_loadu_ps(arr + static_cast<size_t>(b) * 8);
                    const __m256 av = _mm256_andnot_ps(sign_mask, v);
                    vmax = _mm256_max_ps(vmax, av);
                    const float e = simd::hsum(_mm256_mul_ps(v, v));
                    block_data[b] = e;
                    band_energy += e;
                }
                max_abs = simd::hmax(vmax);
            } else if (block_size == 16 && (len & 15u) == 0) {
                __m256 vmax = _mm256_setzero_ps();
                for (int b = 0; b < num_blocks; ++b) {
                    const float* p = arr + static_cast<size_t>(b) * 16;
                    const __m256 v0 = _mm256_loadu_ps(p);
                    const __m256 v1 = _mm256_loadu_ps(p + 8);
                    vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, v0));
                    vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, v1));
                    const __m256 sq = _mm256_fmadd_ps(v0, v0, _mm256_mul_ps(v1, v1));
                    const float e = simd::hsum(sq);
                    block_data[b] = e;
                    band_energy += e;
                }
                max_abs = simd::hmax(vmax);
            } else
#endif
            {
                for (int b = 0; b < num_blocks; ++b) {
                    const size_t start = static_cast<size_t>(b) * block_size;
                    const size_t end = std::min(start + block_size, len);
                    float sum_sq = 0.0f;
                    for (size_t i = start; i < end; ++i) {
                        const float v = arr[i];
                        const float av = std::abs(v);
                        if (av > max_abs) max_abs = av;
                        sum_sq += v * v;
                    }
                    block_data[b] = sum_sq;
                    band_energy += sum_sq;
                }
            }
        }
 
        const float peak = max_abs;
        if (bbits == 2)
            max_abs *= 0.5f;
        if (max_abs < 1e-12f)
            max_abs = 1.0f;
 
        const int max_int = (1 << (bbits - 1)) - 1;
        const float want = (max_abs * inv_mult) / static_cast<float>(max_int);
        const int   idx  = get_scale_idx_ceil(want, sbits);
        const float dq   = steps.lut[idx];
        const float step = dq * mult;
        const float inv_step = steps.inv_lut[idx] * inv_mult;
        out.scale_idx[l] = static_cast<uint32_t>(idx);
        out.scales[l]    = dq * static_cast<float>(max_int);
 
        output.resize(len);
        int32_t* __restrict dst = output.data();
 
        const auto finish_energy_match = [&](float q_energy) {
            if (q_energy <= 0.0f) return;
            const float new_step = std::min(std::sqrt(band_energy / q_energy), peak);
            const uint32_t new_idx = get_scale_idx(new_step * inv_mult, sbits);
            out.scale_idx[l] = new_idx;
            out.scales[l]    = steps.lut[new_idx] * static_cast<float>(max_int);
        };
 
        if (const_deadzone) {
            const float dz = (step < 1e-12f) ? 0.0f : (0.55f * step * deadzone_scale);
            size_t i = 0;
            float q_energy = 0.0f;
#ifdef WHA_AVX2
            const __m256 vinv = _mm256_set1_ps(inv_step);
            const __m256 vdz = _mm256_set1_ps(dz);
            __m256 vqe = _mm256_setzero_ps();
            for (; i + 8 <= len; i += 8) {
                const __m256 v = _mm256_loadu_ps(arr + i);
                const __m256 av = _mm256_andnot_ps(sign_mask, v);
                const __m256 keep = _mm256_cmp_ps(av, vdz, _CMP_GE_OQ);
                const __m256 scaled = _mm256_mul_ps(v, vinv);
                const __m256 adj = _mm256_or_ps(_mm256_and_ps(scaled, sign_mask), vhalf_m1);
                const __m256i q = _mm256_cvttps_epi32(_mm256_add_ps(scaled, adj));
                const __m256i masked = _mm256_and_si256(q, _mm256_castps_si256(keep));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), masked);
                const __m256 qf = _mm256_cvtepi32_ps(masked);
                vqe = _mm256_fmadd_ps(qf, qf, vqe);
            }
            q_energy = simd::hsum(vqe);
#endif
            for (; i < len; ++i) {
                const float v = arr[i];
                const int32_t qv = (std::abs(v) < dz) ? 0 : fast_round_to_i32(v * inv_step);
                dst[i] = qv;
                const float qf = static_cast<float>(qv);
                q_energy += qf * qf;
            }
            finish_energy_match(q_energy);
            continue;
        }
 
        const float step_dz_scale = (step < 1e-12f) ? 0.0f : (step * deadzone_scale);
#ifdef WHA_AVX2
        if (!tm_state && num_blocks == 8 && block_size == 8 && len == 64) {
            const __m256 vsq = _mm256_loadu_ps(block_data.data());
            const __m256 vrms = _mm256_sqrt_ps(_mm256_fmadd_ps(vsq, _mm256_set1_ps(inv_bs), _mm256_set1_ps(1e-12f)));
            const __m256 v1pe = _mm256_fmadd_ps(vrms, _mm256_set1_ps(inv_step), _mm256_set1_ps(1.0f));
            const __m256 vlg  = fast_log2_ps_pos(v1pe);
            __m256 vmult = _mm256_fmadd_ps(_mm256_set1_ps(0.10f), vlg, _mm256_set1_ps(0.55f));
            vmult = _mm256_min_ps(_mm256_max_ps(vmult, _mm256_set1_ps(0.50f)), _mm256_set1_ps(0.75f));
            _mm256_storeu_ps(block_data.data(), _mm256_mul_ps(vmult, _mm256_set1_ps(step_dz_scale)));
        } else
#endif
        {
            float current_prev_rms = tm_state ? tm_state->prev_effective_rms[l] : 0.0f;
            for (int b = 0; b < num_blocks; ++b) {
                const size_t block_start = static_cast<size_t>(b) * block_size;
                const size_t block_length = std::min(static_cast<size_t>(block_size), len - block_start);
                const float inv_len = (block_length == static_cast<size_t>(block_size))
                    ? inv_bs : (1.0f / static_cast<float>(block_length));
                const float block_rms = std::sqrt(block_data[b] * inv_len + 1e-12f);
                float effective_rms = block_rms;
                if (tm_state) {
                    const float masked_rms = current_prev_rms * tm_state->decay_factor;
                    effective_rms = std::max(block_rms, masked_rms);
                    current_prev_rms = effective_rms;
                }
                block_data[b] = compute_powerlaw_deadzone(inv_step, step, effective_rms, target_kbps) * deadzone_scale;
            }
            if (tm_state)
                tm_state->prev_effective_rms[l] = current_prev_rms;
        }
 
        float q_energy = 0.0f;
#ifdef WHA_AVX2
        const __m256 vinv = _mm256_set1_ps(inv_step);
        if (block_size == 8 && (len & 7u) == 0) {
            __m256 vqe = _mm256_setzero_ps();
            for (int b = 0; b < num_blocks; ++b) {
                const __m256 v = _mm256_loadu_ps(arr + static_cast<size_t>(b) * 8);
                const __m256 av = _mm256_andnot_ps(sign_mask, v);
                const __m256 vdz = _mm256_set1_ps(block_data[b]);
                const __m256 keep = _mm256_cmp_ps(av, vdz, _CMP_GE_OQ);
                const __m256 scaled = _mm256_mul_ps(v, vinv);
                const __m256 adj = _mm256_or_ps(_mm256_and_ps(scaled, sign_mask), vhalf_m1);
                const __m256i q = _mm256_cvttps_epi32(_mm256_add_ps(scaled, adj));
                const __m256i masked = _mm256_and_si256(q, _mm256_castps_si256(keep));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + static_cast<size_t>(b) * 8), masked);
                const __m256 qf = _mm256_cvtepi32_ps(masked);
                vqe = _mm256_fmadd_ps(qf, qf, vqe);
            }
            q_energy = simd::hsum(vqe);
        } else if (block_size == 16 && (len & 15u) == 0) {
            __m256 vqe = _mm256_setzero_ps();
            for (int b = 0; b < num_blocks; ++b) {
                const float* p = arr + static_cast<size_t>(b) * 16;
                int32_t* d = dst + static_cast<size_t>(b) * 16;
                const __m256 vdz = _mm256_set1_ps(block_data[b]);
                for (int k = 0; k < 2; ++k) {
                    const __m256 v = _mm256_loadu_ps(p + k * 8);
                    const __m256 av = _mm256_andnot_ps(sign_mask, v);
                    const __m256 keep = _mm256_cmp_ps(av, vdz, _CMP_GE_OQ);
                    const __m256 scaled = _mm256_mul_ps(v, vinv);
                    const __m256 adj = _mm256_or_ps(_mm256_and_ps(scaled, sign_mask), vhalf_m1);
                    const __m256i q = _mm256_cvttps_epi32(_mm256_add_ps(scaled, adj));
                    const __m256i masked = _mm256_and_si256(q, _mm256_castps_si256(keep));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + k * 8), masked);
                    const __m256 qf = _mm256_cvtepi32_ps(masked);
                    vqe = _mm256_fmadd_ps(qf, qf, vqe);
                }
            }
            q_energy = simd::hsum(vqe);
        } else
#endif
        if (len % block_size == 0) {
            for (int b = 0; b < num_blocks; ++b) {
                const float deadzone = block_data[b];
                const size_t start = static_cast<size_t>(b) * block_size;
                const size_t end = start + block_size;
                for (size_t i = start; i < end; ++i) {
                    const float v = arr[i];
                    const int32_t qv = (std::abs(v) < deadzone) ? 0 : fast_round_to_i32(v * inv_step);
                    *dst++ = qv;
                    const float qf = static_cast<float>(qv);
                    q_energy += qf * qf;
                }
            }
        } else {
            int b = 0;
            size_t next_boundary = block_size;
            for (size_t i = 0; i < len; ++i) {
                if (i >= next_boundary) {
                    ++b;
                    next_boundary += block_size;
                }
                const float v = arr[i];
                const int32_t qv = (std::abs(v) < block_data[b]) ? 0 : fast_round_to_i32(v * inv_step);
                *dst++ = qv;
                const float qf = static_cast<float>(qv);
                q_energy += qf * qf;
            }
        }
        finish_energy_match(q_energy);
    }
}
 
inline QuantResult quantize_levels(
    const std::vector<std::vector<std::vector<float>>>& coeffs_channels,
    const std::vector<int>& bits_per_level,
    float target_kbps,
    float true_num_channels)
{
    const int num_channels = static_cast<int>(coeffs_channels.size());
    if (num_channels == 0) return {};
    if (num_channels == 1) {
        QuantResult res;
        quantize_single_channel_into(coeffs_channels[0], bits_per_level, target_kbps, true_num_channels, res);
        return res;
    }
 
    const int band_count = static_cast<int>(coeffs_channels[0].size());
    if (band_count == 0) return {};
 
    if (tm_state && !tm_state->initialized) {
        tm_state->prev_effective_rms.assign(band_count, 0.0f);
        tm_state->initialized = true;
    }
 
    std::vector<float> scales(band_count);
    std::vector<std::vector<int32_t>> quantized_per_level(band_count);
 
    float deadzone_scale = 1.0f;
    if (target_kbps > 64.0f && target_kbps <= 128.0f) {
        float t = (target_kbps - 96.0f) / (320.0f - 96.0f);
        t = std::clamp(t, 0.0f, 1.0f);
        deadzone_scale = 1.0f - std::pow(t, 1.5f);
    }
    deadzone_scale = std::clamp(deadzone_scale, 0.0f, 1.0f);
 
    const int block_size = std::max(4, 256 / band_count);
    static thread_local std::vector<float> block_data;
    const bool low_bitrate = (target_kbps / true_num_channels < 96.0f);
 
    for (int l = 0; l < band_count; ++l) {
        const int bbits = bits_per_level[l];
        const size_t len = coeffs_channels[0][l].size();
        const size_t total_samples = len * static_cast<size_t>(num_channels);
        if (len == 0 || bbits <= 0) {
            scales[l] = 0.0f;
            quantized_per_level[l].assign(total_samples, 0);
            if (tm_state) tm_state->prev_effective_rms[l] = 0.0f;
            continue;
        }
        float max_abs = 0.0f;
        const int num_blocks = static_cast<int>((len + block_size - 1) / block_size);
        block_data.assign(num_blocks, 0.0f);
        for (int ch = 0; ch < num_channels; ++ch) {
            const float* arr = coeffs_channels[ch][l].data();
            for (int b = 0; b < num_blocks; ++b) {
                const size_t start = static_cast<size_t>(b) * block_size;
                const size_t end = std::min(start + block_size, len);
                float sum_sq = block_data[b];
                for (size_t i = start; i < end; ++i) {
                    const float v = arr[i];
                    const float av = std::abs(v);
                    if (av > max_abs) max_abs = av;
                    sum_sq += v * v;
                }
                block_data[b] = sum_sq;
            }
        }
 
        if (bbits == 2) max_abs *= 0.5f;
        if (max_abs < 1e-12f) max_abs = 1.0f;
        const int max_int = (bbits == 1) ? 1 : (1 << (bbits - 1)) - 1;
        const float step = max_abs / static_cast<float>(max_int);
        const float inv_step = 1.0f / step;
 
        float current_prev_rms = tm_state ? tm_state->prev_effective_rms[l] : 0.0f;
        for (int b = 0; b < num_blocks; ++b) {
            const size_t block_start = static_cast<size_t>(b) * block_size;
            const size_t block_length = std::min(static_cast<size_t>(block_size), len - block_start);
            const float block_rms = std::sqrt(
                block_data[b] / static_cast<float>(block_length * num_channels) + 1e-12f);
            float effective_rms = block_rms;
            if (tm_state) {
                const float masked_rms = current_prev_rms * tm_state->decay_factor;
                effective_rms = std::max(block_rms, masked_rms);
                current_prev_rms = effective_rms;
            }
            block_data[b] = compute_powerlaw_deadzone(inv_step, step, effective_rms, target_kbps) * deadzone_scale;
        }
        if (tm_state) tm_state->prev_effective_rms[l] = current_prev_rms;
 
        auto& output = quantized_per_level[l];
        output.resize(total_samples);
        int32_t* dst = output.data();
        for (int ch = 0; ch < num_channels; ++ch) {
            const float* arr = coeffs_channels[ch][l].data();
            for (int b = 0; b < num_blocks; ++b) {
                const float deadzone = block_data[b];
                const size_t start = static_cast<size_t>(b) * block_size;
                const size_t end = std::min(start + block_size, len);
                for (size_t i = start; i < end; ++i) {
                    const float v = arr[i];
                    *dst++ = (std::abs(v) < deadzone) ? 0 : fast_round_to_i32(v * inv_step);
                }
            }
        }
        scales[l] = low_bitrate ? max_abs * (1.0f / 16.0f) : max_abs;
    }
 
    return { std::move(scales), std::move(quantized_per_level) };
}
 
#endif // QUANTIZE_H
 