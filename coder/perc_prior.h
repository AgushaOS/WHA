#pragma once
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>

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
    constexpr float eps = 1e-12f;

    const int band_count = (int)bands.size();

    if (band_count == 0)
        return {};

    if (prev_coeffs.size() != bands.size()) {
        prev_coeffs.resize(bands.size());

        for (int i = 0; i < band_count; ++i)
            prev_coeffs[i] = *bands[i];
    }

    static thread_local std::vector<float> priority;
    static thread_local std::vector<float> band_sqrt_e;
    static thread_local std::vector<float> band_energy;
    static thread_local std::vector<float> band_max;
    static thread_local std::vector<float> band_l1;
    static thread_local std::vector<float> weight_original;
    static thread_local std::vector<float> freq_weight;
    static thread_local std::vector<float> prev_priority;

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

        for (float v : band) {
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

    const int total_bands = 1 << level;

    float exp2_tab[64];

    {
        const int n = std::min(level, 63);
        const float half_level = 0.5f * (float)level;

        for (int p = 0; p <= n; ++p)
            exp2_tab[p] = exp2f(half_level - (float)p);
    }

    weight_original.resize(total_bands);

    for (int i = 0; i < total_bands; ++i) {
        const int pc = __builtin_popcount((unsigned)i);

        weight_original[i] = (pc < 64)
            ? exp2_tab[pc]
            : exp2f(0.5f * (float)level - (float)pc);
    }

    freq_weight.resize(band_count);

    std::fill(
        freq_weight.begin(),
        freq_weight.end(),
        1.0f
    );

    const int freq_count = std::min(total_bands, band_count);

    for (int i = 0; i < freq_count; ++i) {
        const int old_index = i ^ (i >> 1);

        if (old_index < total_bands)
            freq_weight[i] = weight_original[old_index] * 0.75f;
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
        float norm_cur = 0.0f;

        float prev_energy = 0.0f;
        float prev_peak = 0.0f;

        const size_t N = std::min(cur_size, prev_size);

        for (size_t k = 0; k < prev_size; ++k) {
            const float pv = prev[k];
            const float ap = fabsf(pv);

            prev_energy += pv * pv;
            prev_peak = fmaxf(prev_peak, ap);

            if (k < N) {
                const float cv = cur[k];

                corr += cv * pv;
                norm_prev += pv * pv;
                norm_cur += cv * cv;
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

            double s00 = 0.0;
            double s01 = 0.0;
            double s11 = 0.0;
            double sy0 = 0.0;
            double sy1 = 0.0;
            double ar_energy = 0.0;

            const int count = (int)cur_size;

            for (int k = 2; k < count; ++k) {
                const double a = cur[k - 1];
                const double b = cur[k - 2];
                const double y = cur[k];

                s00 += a * a;
                s01 += a * b;
                s11 += b * b;

                sy0 += a * y;
                sy1 += b * y;

                ar_energy += y * y;
            }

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

                double prediction_error = 0.0;

                for (int k = 2; k < count; ++k) {

                    const double predicted =
                        a1 * cur[k - 1] +
                        a2 * cur[k - 2];

                    const double e =
                        cur[k] - predicted;

                    prediction_error += e * e;
                }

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

        const float rms_ratio =
            (cur_rms + noise_floor) /
            (prev_rms + noise_floor);

        const float energy_attack =
            std::clamp(
                log2f(rms_ratio),
                0.0f, 4.0f
            );

        const float peak_ratio =
            (max_v + noise_floor) /
            (prev_peak + noise_floor);

        const float peak_attack =
            std::clamp(
                log2f(peak_ratio),
                0.0f, 4.0f
            );

        const float cur_crest =
            max_v / (cur_rms + noise_floor);

        const float prev_crest =
            prev_peak / (prev_rms + noise_floor);

        const float crest_attack =
            std::clamp(
                log2f(
                    (cur_crest + 1.0f) /
                    (prev_crest + 1.0f)
                ),
                0.0f, 2.0f
            );

        float transient =
            0.50f * energy_attack +
            0.30f * peak_attack +
            0.20f * crest_attack;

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
        priority[i] =
            (1.0f - smoothing) * priority[i] +
            smoothing * prev_priority[i];
    }

    prev_priority = priority;

    for (int i = 0; i < band_count; ++i)
        prev_coeffs[i] = *bands[i];

    float sum = 0.0f;

    for (float v : priority)
        sum += v;

    if (sum < eps) {
        std::fill(
            priority.begin(),
            priority.end(),
            1.0f / (float)band_count
        );

        return priority;
    }

    return priority;
}