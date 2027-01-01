#pragma once
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include "simd_utils.h"

struct PercPriorState {
    std::vector<std::vector<float>> prev_coeffs;
    std::vector<float> prev_priority;
    std::vector<uint8_t> prev_band_tag;
};

inline void compute_channel_priority_into(
    const std::vector<const std::vector<float>*>& bands,
    std::vector<std::vector<float>>& prev_coeffs,
    const std::vector<int>& coeff_counts,
    float target_kbps,
    int sr,
    int level,
    bool is_side_channel,
    float num_channels,
    std::vector<float>& priority,
    std::vector<float>* prev_priority_state = nullptr,
    const std::vector<uint8_t>* band_tags = nullptr,
    std::vector<uint8_t>* prev_band_tags = nullptr)
{
    constexpr float eps = 1e-12f;

    const int band_count = (int)bands.size();

    if (band_count == 0) {
        priority.clear();
        return;
    }

    const bool reset_all = (prev_coeffs.size() != bands.size());
    if (reset_all) {
        prev_coeffs.resize(bands.size());
        for (int i = 0; i < band_count; ++i)
            prev_coeffs[i] = *bands[i];
    }

    static thread_local std::vector<float> band_sqrt_e;
    static thread_local std::vector<float> band_energy;
    static thread_local std::vector<float> band_max;
    static thread_local std::vector<float> band_l1;
    static thread_local std::vector<float> freq_weight;
    static thread_local int cached_fw_level = -1;
    static thread_local int cached_fw_bands = -1;
    static thread_local std::vector<float> fallback_prev_priority[2];

    std::vector<float>& prev_priority = prev_priority_state
        ? *prev_priority_state
        : fallback_prev_priority[is_side_channel ? 1 : 0];

    const bool has_tags = (band_tags != nullptr && prev_band_tags != nullptr &&
                           (int)band_tags->size() == band_count);
    if (has_tags && (int)prev_band_tags->size() != band_count)
        *prev_band_tags = *band_tags;

    if (has_tags && !reset_all) {
        for (int i = 0; i < band_count; ++i) {
            if ((*band_tags)[i] != (*prev_band_tags)[i])
                prev_coeffs[i] = *bands[i];
        }
    }

    priority.resize(band_count);
    band_sqrt_e.resize(band_count);
    band_energy.resize(band_count);
    band_max.resize(band_count);
    band_l1.resize(band_count);

    float global_energy = 0.0f;

    for (int i = 0; i < band_count; ++i) {
        const auto& band = *bands[i];

        float e = 0.0f;
        float l1 = 0.0f;
        float max_v = 0.0f;

        const float* p = band.data();
        const size_t n = band.size();
        size_t k = 0;
#ifdef WHA_AVX2
        if (n >= 8) {
            const __m256 sign = _mm256_set1_ps(-0.0f);
            __m256 ve = _mm256_setzero_ps(), vl = ve, vm = ve;
            for (; k + 8 <= n; k += 8) {
                const __m256 v = _mm256_loadu_ps(p + k);
                const __m256 a = _mm256_andnot_ps(sign, v);
                ve = _mm256_fmadd_ps(v, v, ve);
                vl = _mm256_add_ps(vl, a);
                vm = _mm256_max_ps(vm, a);
            }
            e = simd::hsum(ve);
            l1 = simd::hsum(vl);
            max_v = simd::hmax(vm);
        }
#endif
        for (; k < n; ++k) {
            const float v = p[k];
            const float a = fabsf(v);

            e += v * v;
            l1 += a;
            max_v = fmaxf(max_v, a);
        }

        band_energy[i] = e;
        band_max[i] = max_v;
        band_l1[i] = l1;

        global_energy += e;
        band_sqrt_e[i] = sqrtf(e + eps);
    }

    const float global_sqrt_e =
        sqrtf(global_energy + eps) + eps;

        if (cached_fw_level != level || cached_fw_bands != band_count) {
        constexpr float K_S = 1.39041770f;
        constexpr float K_D = 0.72706980f;

        const int total_bands = 1 << level;
        float norm_tab[64];
        const int n = std::min(level, 63);
        for (int p = 0; p <= n; ++p)
            norm_tab[p] = powf(K_S, (float)(level - p)) * powf(K_D, (float)p);

        freq_weight.assign(band_count, 1.0f);
        const int freq_count = std::min(total_bands, band_count);
        for (int i = 0; i < freq_count; ++i) {
            const int old_index = i ^ (i >> 1);
            if (old_index < total_bands) {
                const int pc = __builtin_popcount((unsigned)old_index);
                const float w = (pc < 64)
                    ? norm_tab[pc]
                    : (powf(K_S, (float)(level - pc)) * powf(K_D, (float)pc));
                freq_weight[i] = w * 0.75f;
            }
        }
        cached_fw_level = level;
        cached_fw_bands = band_count;
    }


    const bool use_tanh =
        (target_kbps / fmaxf(num_channels, 1.0f) >= 40.0f);

    const float band_scale =
        sqrtf(16.0f / (float)band_count);

    const float smoothing =
        powf(0.30f, 16.0f / (float)band_count);

    for (int i = 0; i < band_count; ++i) {

        const auto& cur = *bands[i];
        const auto& prev = prev_coeffs[i];

        const size_t cur_size = cur.size();
        const size_t prev_size = prev.size();

        const float max_v = band_max[i];
        const float l1 = band_l1[i];
        const float abs_energy = band_energy[i];

        const float mean =
            l1 / (float)std::max<size_t>(cur_size, 1);

        const float peakiness =
            std::clamp(
                (max_v - mean) / (max_v + eps),
                0.0f, 1.0f
            );

        const float band_sqrt = band_sqrt_e[i];

        const float energy_local =
            std::clamp(
                band_sqrt / global_sqrt_e,
                0.0f, 1.0f
            );

        const float structure =
            0.65f * peakiness +
            0.35f * energy_local;

        float corr = 0.0f;
        float norm_prev = 0.0f;
        float norm_cur = (prev_size >= cur_size) ? abs_energy : 0.0f;

        float prev_energy = 0.0f;
        float prev_peak = 0.0f;

        const size_t N = std::min(cur_size, prev_size);
        const bool same_size = (prev_size == cur_size);

        size_t j = 0;
#ifdef WHA_AVX2
        if (N >= 8) {
            const __m256 sign = _mm256_set1_ps(-0.0f);
            __m256 vc = _mm256_setzero_ps(), vp = vc, vm = vc;
            if (__builtin_expect(same_size, 1)) {
                for (; j + 8 <= N; j += 8) {
                    const __m256 pv = _mm256_loadu_ps(prev.data() + j);
                    const __m256 cv = _mm256_loadu_ps(cur.data() + j);
                    vc = _mm256_fmadd_ps(cv, pv, vc);
                    vp = _mm256_fmadd_ps(pv, pv, vp);
                    vm = _mm256_max_ps(vm, _mm256_andnot_ps(sign, pv));
                }
                corr = simd::hsum(vc);
                norm_prev = prev_energy = simd::hsum(vp);
                prev_peak = simd::hmax(vm);
            } else {
                __m256 vn = vc;
                for (; j + 8 <= N; j += 8) {
                    const __m256 pv = _mm256_loadu_ps(prev.data() + j);
                    const __m256 cv = _mm256_loadu_ps(cur.data() + j);
                    vc = _mm256_fmadd_ps(cv, pv, vc);
                    vp = _mm256_fmadd_ps(pv, pv, vp);
                    vn = _mm256_fmadd_ps(cv, cv, vn);
                    vm = _mm256_max_ps(vm, _mm256_andnot_ps(sign, pv));
                }
                corr = simd::hsum(vc);
                norm_prev = prev_energy = simd::hsum(vp);
                norm_cur = simd::hsum(vn);
                prev_peak = simd::hmax(vm);
            }
        }
#endif
        for (size_t k = j; k < prev_size; ++k) {
            const float pv = prev[k];
            const float ap = fabsf(pv);

            prev_energy += pv * pv;
            prev_peak = fmaxf(prev_peak, ap);

            if (k < N) {
                const float cv = cur[k];

                corr += cv * pv;
                norm_prev += pv * pv;
                if (!same_size) norm_cur += cv * cv;
            }
        }

        const float predict =
            std::clamp(
                corr / (sqrtf(norm_prev * norm_cur) + eps),
                0.0f, 1.0f
            );

        const float l2 = band_sqrt;

        const float sparsity =
            std::clamp(
                (l1 * l1) /
                ((float)cur_size * l2 * l2 + eps),
                0.0f, 1.0f
            );

        float inter_scale = 0.5f;

        if (i > 0 && i < band_count - 1) {
            const float e_prev = band_sqrt_e[i - 1];
            const float e_next = band_sqrt_e[i + 1];
            const float e_cur = band_sqrt_e[i];

            const float avg_neighbors =
                0.5f * (e_prev + e_next);

            inter_scale =
                1.0f -
                fabsf(e_cur - avg_neighbors) /
                (avg_neighbors + eps);

            inter_scale =
                std::clamp(inter_scale, 0.0f, 1.0f);
        }

        float tonality = 0.0f;

        if (cur_size >= 16 && abs_energy > eps) {

            double s01 = 0.0;
            double sy0 = 0.0;
            double sy1 = 0.0;
            double ar_energy = 0.0;

            const int count = (int)cur_size;
            const float* __restrict cp = cur.data();

            int k0 = 2;
#ifdef WHA_AVX2
            {
                __m256d v01 = _mm256_setzero_pd(), vy0 = v01, vy1 = v01, ven = v01;
                for (; k0 + 4 <= count; k0 += 4) {
                    const __m256d a = _mm256_cvtps_pd(_mm_loadu_ps(cp + k0 - 1));
                    const __m256d b = _mm256_cvtps_pd(_mm_loadu_ps(cp + k0 - 2));
                    const __m256d y = _mm256_cvtps_pd(_mm_loadu_ps(cp + k0));
                    v01 = _mm256_fmadd_pd(a, b, v01);
                    vy0 = _mm256_fmadd_pd(a, y, vy0);
                    vy1 = _mm256_fmadd_pd(b, y, vy1);
                    ven = _mm256_fmadd_pd(y, y, ven);
                }
                s01 = simd::hsum(v01);
                sy0 = simd::hsum(vy0); sy1 = simd::hsum(vy1); ar_energy = simd::hsum(ven);
            }
#endif
            for (int k = k0; k < count; ++k) {
                const double a = cp[k - 1];
                const double b = cp[k - 2];
                const double y = cp[k];
                s01 += a * b;
                sy0 += a * y;
                sy1 += b * y;
                ar_energy += y * y;
            }

            /* s00 = sum_{k=2}^{n-1} x[k-1]^2 and s11 = sum_{k=2}^{n-1} x[k-2]^2
               derived directly from ar_energy = sum_{k=2}^{n-1} x[k]^2! */
            const double c0 = cp[0], c1 = cp[1];
            const double cn1 = cp[count - 1], cn2 = cp[count - 2];
            double s00 = ar_energy - cn1 * cn1 + c1 * c1;
            double s11 = s00 - cn2 * cn2 + c0 * c0;

            const double s00_raw = s00;
            const double s11_raw = s11;
            const double reg =
                ar_energy * 1e-6 / count;

            s00 += reg;
            s11 += reg;

            const double det =
                s00 * s11 - s01 * s01;

            if (std::fabs(det) > 1e-20) {

                const double a1 =
                    (sy0 * s11 - sy1 * s01) / det;

                const double a2 =
                    (sy1 * s00 - sy0 * s01) / det;

                const double prediction_error =
                    ar_energy +
                    a1 * a1 * s00_raw +
                    a2 * a2 * s11_raw +
                    2.0 * a1 * a2 * s01 -
                    2.0 * a1 * sy0 -
                    2.0 * a2 * sy1;

                const double raw_tonality =
                    1.0 -
                    prediction_error / (ar_energy + eps);

                tonality =
                    std::clamp(
                        (float)raw_tonality,
                        0.0f, 1.0f
                    );
            }
        }

        const float cur_rms =
            sqrtf(abs_energy /
                (float)std::max<size_t>(cur_size, 1));

        const float prev_rms =
            sqrtf(prev_energy /
                (float)std::max<size_t>(prev_size, 1));

        const float noise_floor =
            fmaxf(
                global_sqrt_e /
                sqrtf(
                    (float)std::max<size_t>(
                        1, cur_size * band_count
                    )
                ) * 0.015f,
                1e-9f
            );

        auto fast_log2_pos = [](float x) -> float {
            int32_t bits;
            std::memcpy(&bits, &x, sizeof(bits));
            const int32_t e = (bits - 0x3f3504f3) >> 23;
            bits -= e * (1 << 23);
            float m;
            std::memcpy(&m, &bits, sizeof(m));
            const float t = (m - 1.0f) / (m + 1.0f);
            const float t2 = t * t;
            return static_cast<float>(e) + t * (2.8853900818f + t2 * (0.9617966939f +
                   t2 * (0.5770780164f + t2 * 0.4121985831f)));
        };

        const float rms_ratio =
            (cur_rms + noise_floor) /
            (prev_rms + noise_floor);

        const float energy_attack =
            (rms_ratio <= 1.0f) ? 0.0f : std::min(fast_log2_pos(rms_ratio), 4.0f);

        const float peak_ratio =
            (max_v + noise_floor) /
            (prev_peak + noise_floor);

        const float peak_attack =
            (peak_ratio <= 1.0f) ? 0.0f : std::min(fast_log2_pos(peak_ratio), 4.0f);

        const float cur_crest =
            max_v / (cur_rms + noise_floor);

        const float prev_crest =
            prev_peak / (prev_rms + noise_floor);

        const float crest_ratio = (cur_crest + 1.0f) / (prev_crest + 1.0f);
        const float crest_attack =
            (crest_ratio <= 1.0f) ? 0.0f : std::min(fast_log2_pos(crest_ratio), 2.0f);

        float transient =
            (0.50f * energy_attack +
            0.30f * peak_attack +
            0.20f * crest_attack);

        transient *= band_scale;

        transient =
            std::clamp(transient, 0.0f, 4.0f);

        float p_val =
            0.35f * predict +
            0.55f * sparsity +
            0.20f * structure +
            0.20f * inter_scale +
            0.65f * tonality +
            transient;

        p_val *= freq_weight[i];

        if (use_tanh)
            p_val = tanhf(1.3f * p_val);

        priority[i] = p_val;
    }

    if (prev_priority.size() != priority.size())
        prev_priority = priority;

    for (int i = 0; i < band_count; ++i) {
        if (has_tags && (*band_tags)[i] != (*prev_band_tags)[i])
            continue;
        priority[i] =
            (1.0f - smoothing) * priority[i] +
            smoothing * prev_priority[i];
    }

    prev_priority = priority;
    if (has_tags)
        *prev_band_tags = *band_tags;

    for (int i = 0; i < band_count; ++i) {
        const auto& src = *bands[i];
        auto& dst = prev_coeffs[i];
        if (dst.size() == src.size()) {
            if (!src.empty())
                std::memcpy(dst.data(), src.data(), src.size() * sizeof(float));
        } else {
            dst = src;
        }
    }

    float sum = 0.0f;

    for (float v : priority)
        sum += v;

    if (sum < eps) {
        std::fill(
            priority.begin(),
            priority.end(),
            1.0f / (float)band_count
        );
    }
}

inline std::vector<float> compute_channel_priority(
    const std::vector<const std::vector<float>*>& bands,
    std::vector<std::vector<float>>& prev_coeffs,
    const std::vector<int>& coeff_counts,
    float target_kbps,
    int sr,
    int level,
    bool is_side_channel,
    float num_channels)
{
    std::vector<float> priority;
    compute_channel_priority_into(bands, prev_coeffs, coeff_counts, target_kbps,
                                  sr, level, is_side_channel, num_channels, priority);
    return priority;
}

