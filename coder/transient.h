#pragma once
#include <vector>
#include <cmath>
#include <algorithm>
#include "simd_utils.h"

inline bool detect_transient_block_stereo(
    const std::vector<float>& block,
    int num_channels)
{
    if (num_channels <= 0)
        return false;

    const int N = static_cast<int>(block.size() / num_channels);

    if (N < 64)
        return false;

    constexpr int MAX_N = 2048;
    constexpr int MAX_LEVELS = 6;

    constexpr int HF_WINDOWS = 8;

    constexpr float INV_SQRT2 = 0.70710678118f;
    constexpr float EPSILON = 1e-12f;

    constexpr float PEAK_THRESHOLD = 20.0f;
    constexpr float BASS_DOMINANCE_THRESHOLD = 3.0f;
    constexpr float HF_TRANSIENT_THRESHOLD = 1.75f;

    if (N > MAX_N)
        return false;

    auto check_channel = [&](int channel) -> bool
    {
        float approx[MAX_N];

        float detail_energy[MAX_LEVELS] = {};
        float detail_max[MAX_LEVELS] = {};
        int detail_count[MAX_LEVELS] = {};

        float total_energy = 0.0f;

        const float* __restrict src = block.data() + channel;
        if (num_channels == 2) {
            for (int i = 0; i < N; ++i) approx[i] = src[2 * i];
        } else {
            for (int i = 0; i < N; ++i) approx[i] = src[i * num_channels];
        }
        for (int i = 0; i < N && total_energy < 1e-10f; ++i)
            total_energy += approx[i] * approx[i];

        if (total_energy < 1e-10f)
            return false;

        int len = N;

        for (int level = 0; level < MAX_LEVELS && len >= 2; ++level) {
            const int pairs = len / 2;

            float energy = 0.0f;
            float maximum = 0.0f;

            int i = 0;

#ifdef WHA_AVX2
            {
                const __m256 k = _mm256_set1_ps(INV_SQRT2);
                __m256 ve = _mm256_setzero_ps(), vm = ve;

                for (; i + 8 <= pairs; i += 8) {
                    const __m256 u = _mm256_loadu_ps(approx + 2 * i);
                    const __m256 v = _mm256_loadu_ps(approx + 2 * i + 8);

                    const __m256 x0 = _mm256_shuffle_ps(u, v, 0x88);
                    const __m256 x1 = _mm256_shuffle_ps(u, v, 0xDD);

                    const __m256 a = _mm256_mul_ps(
                        _mm256_add_ps(x0, x1), k);

                    const __m256 d = _mm256_mul_ps(
                        _mm256_sub_ps(x0, x1), k);

                    const __m256 e = _mm256_mul_ps(d, d);

                    _mm256_storeu_ps(
                        approx + i,
                        _mm256_castpd_ps(
                            _mm256_permute4x64_pd(
                                _mm256_castps_pd(a), 0xD8)));

                    ve = _mm256_add_ps(ve, e);
                    vm = _mm256_max_ps(vm, e);
                }

                energy = simd::hsum(ve);
                maximum = simd::hmax(vm);
            }
#endif

            for (; i < pairs; ++i) {
                const float x0 = approx[2 * i];
                const float x1 = approx[2 * i + 1];

                const float a = (x0 + x1) * INV_SQRT2;
                const float d = (x0 - x1) * INV_SQRT2;

                approx[i] = a;

                const float e = d * d;

                energy += e;

                if (e > maximum)
                    maximum = e;
            }

            detail_energy[level] = energy;
            detail_max[level] = maximum;
            detail_count[level] = pairs;

            len = pairs;
        }

        float bass_energy = 0.0f;

        for (int i = 0; i < len; ++i)
            bass_energy += approx[i] * approx[i];

        float rest_energy = 0.0f;

        for (int level = 0; level < MAX_LEVELS; ++level)
            rest_energy += detail_energy[level];

        const float bass_dominance =
            bass_energy / (rest_energy + EPSILON);

        if (bass_dominance >= BASS_DOMINANCE_THRESHOLD)
            return false;

        const int hf_count = detail_count[0];

        if (hf_count < HF_WINDOWS)
            return false;

        float hf_window_energy[HF_WINDOWS] = {};

        for (int window = 0, i = 0; window < HF_WINDOWS; ++window) {
            const int end = ((window + 1) * hf_count + HF_WINDOWS - 1) / HF_WINDOWS;
            float e = 0.0f;
            for (; i < end; ++i) {
                const float x0 = src[(2 * i) * num_channels];
                const float x1 = src[(2 * i + 1) * num_channels];
                const float d = (x0 - x1) * INV_SQRT2;
                e += d * d;
            }
            hf_window_energy[window] = e;
        }

        float hf_total = 0.0f;
        float hf_max = 0.0f;

        for (int i = 0; i < HF_WINDOWS; ++i) {
            const float e = hf_window_energy[i];

            hf_total += e;

            if (e > hf_max)
                hf_max = e;
        }

        const float hf_mean = hf_total / HF_WINDOWS;

        const float hf_transient_score =
            hf_max / (hf_mean + EPSILON);

        if (hf_transient_score < HF_TRANSIENT_THRESHOLD)
            return false;

        float peak_score = 0.0f;

        for (int level = 0; level < MAX_LEVELS; ++level) {
            const int count = detail_count[level];

            if (count <= 0)
                continue;

            const float energy = detail_energy[level];

            if (energy < EPSILON)
                continue;

            const float mean_detail =
                energy / static_cast<float>(count);

            const float detail_peak =
                detail_max[level] / (mean_detail + EPSILON);

            if (detail_peak > peak_score)
                peak_score = detail_peak;
        }

        return peak_score > PEAK_THRESHOLD;
    };

    const bool trans_L = check_channel(0);

    if (num_channels == 1)
        return trans_L;

    const bool trans_R = check_channel(1);

    return trans_L || trans_R;
}

inline bool detect_strong_transient(const std::vector<float>& energy0,
    const std::vector<float>& energy1,
    int band_count, bool stereo, float threshold)
{
    if (band_count < 3) return false;

    float total = 0.0f, high = 0.0f, bass = 0.0f;

    const int high_start = band_count / 4;
    const int bass_end = band_count / 8;

    for (int i = 0; i < band_count; ++i) {
        float e = energy0[i] + (stereo ? energy1[i] : 0.0f);

        total += e;

        if (i >= high_start)
            high += e;

        if (i < bass_end)
            bass += e;
    }

    if (total < 1e-12f) return false;

    const float high_ratio = high / total;
    const float bass_ratio = bass / total;

    return high_ratio > 0.15f && bass_ratio < 0.65f;
}

