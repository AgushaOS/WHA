#ifndef QUANTIZE_H
#define QUANTIZE_H

#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include "simd_utils.h"

inline float percentile85_abs(const std::vector<float>& arr) {
    if (arr.empty())
        return 0.0f;

    std::vector<float> tmp(arr.size());

    for (size_t i = 0; i < arr.size(); ++i)
        tmp[i] = std::abs(arr[i]);

    const size_t idx = tmp.size() * 83 / 100;

    std::nth_element(
        tmp.begin(),
        tmp.begin() + idx,
        tmp.end()
    );

    return tmp[idx];
}

inline float compute_powerlaw_deadzone(
    float inv_step,
    float step,
    float rms,
    float target_kbps)
{
    if (step < 1e-12f)
        return 0.0f;

    const float energy_ratio = rms * inv_step;

    float mult =
        0.55f + 0.10f * std::log2f(1.0f + energy_ratio);

    if (target_kbps <= 128.0f) {
        mult = std::clamp(mult, 0.50f, 0.75f);
    } else {
        mult = std::clamp(mult, 0.50f, 0.55f);
    }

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
};

inline TemporalMaskingState* tm_state = nullptr;

static inline int32_t fast_round_to_i32(float x) {
    static constexpr float HALF_M1 = 0.4999999701976776123046875f;
    return static_cast<int32_t>(x + (x < 0.0f ? -HALF_M1 : HALF_M1));
}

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
        out.quantized_per_level.clear();
        return;
    }

    if (tm_state && !tm_state->initialized) {
        tm_state->prev_effective_rms.assign(band_count, 0.0f);
        tm_state->initialized = true;
    }

    out.scales.resize(band_count);
    out.quantized_per_level.resize(band_count);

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

#ifdef WHA_AVX2
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 vhalf_m1  = _mm256_set1_ps(0.4999999701976776123046875f);
#endif

    for (int l = 0; l < band_count; ++l) {
        const int bbits = bits_per_level[l];
        const size_t len = coeffs[l].size();
        auto& output = out.quantized_per_level[l];
        if (len == 0 || bbits <= 0) {
            out.scales[l] = 0.0f;
            output.resize(len);
            if (len > 0) std::memset(output.data(), 0, len * sizeof(int32_t));
            if (tm_state) tm_state->prev_effective_rms[l] = 0.0f;
            continue;
        }

        const float* __restrict arr = coeffs[l].data();
        const int num_blocks = static_cast<int>((len + block_size - 1) / block_size);
        if (static_cast<int>(block_data.size()) < num_blocks)
            block_data.resize(num_blocks);

        float max_abs = 0.0f;
#ifdef WHA_AVX2
        if (block_size == 8 && (len & 7u) == 0) {
            __m256 vmax = _mm256_setzero_ps();
            for (int b = 0; b < num_blocks; ++b) {
                const __m256 v = _mm256_loadu_ps(arr + static_cast<size_t>(b) * 8);
                const __m256 av = _mm256_andnot_ps(sign_mask, v);
                vmax = _mm256_max_ps(vmax, av);
                block_data[b] = simd::hsum(_mm256_mul_ps(v, v));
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
                block_data[b] = simd::hsum(sq);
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
            }
        }

        if (bbits <= 2)
            max_abs *= 0.5f;
        if (max_abs < 1e-12f)
            max_abs = 1.0f;

        const int max_int = (1 << (bbits - 1)) - 1;
        const float step = max_abs / static_cast<float>(max_int);
        const float inv_step = 1.0f / step;

        float current_prev_rms = tm_state ? tm_state->prev_effective_rms[l] : 0.0f;
        const float inv_bs = 1.0f / static_cast<float>(block_size);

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

        output.resize(len);
        int32_t* __restrict dst = output.data();

#ifdef WHA_AVX2
        const __m256 vinv = _mm256_set1_ps(inv_step);
        if (block_size == 8 && (len & 7u) == 0) {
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
            }
        } else if (block_size == 16 && (len & 15u) == 0) {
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
                }
            }
        } else
#endif
        if (len % block_size == 0) {
            for (int b = 0; b < num_blocks; ++b) {
                const float deadzone = block_data[b];
                const size_t start = static_cast<size_t>(b) * block_size;
                const size_t end = start + block_size;
                for (size_t i = start; i < end; ++i) {
                    const float v = arr[i];
                    *dst++ = (std::abs(v) < deadzone) ? 0 : fast_round_to_i32(v * inv_step);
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
                *dst++ = (std::abs(v) < block_data[b]) ? 0 : fast_round_to_i32(v * inv_step);
            }
        }

        out.scales[l] = low_bitrate ? max_abs * (1.0f / 16.0f) : max_abs;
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

        if (bbits <= 2) max_abs *= 0.5f;
        if (max_abs < 1e-12f) max_abs = 1.0f;
        const int max_int = (1 << (bbits - 1)) - 1;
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
