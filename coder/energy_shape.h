#pragma once
#include <vector>
#include <cmath>
#include <algorithm>
#include <bits/stdc++.h>
#include <cstdint>

struct BandEnergy {
    std::vector<float> e0;
    std::vector<float> e1;
    float              total = 0.0f;
};

inline void compute_band_energy_into(
    const std::vector<std::vector<float>>& ch0_bands,
    const std::vector<std::vector<float>>& ch1_bands,
    const std::vector<uint8_t>&            is_band,
    bool stereo, int band_count,
    std::vector<float>& out_e0,
    std::vector<float>& out_e1)
{
    out_e0.resize(band_count);
    out_e1.resize(band_count);

    for (int i = 0; i < band_count; ++i) {
        float e0 = 0.0f, e1 = 0.0f;
        for (float v : ch0_bands[i]) e0 += v * v;
        if (stereo && !is_band[i]) {
            for (float v : ch1_bands[i]) e1 += v * v;
        }
        out_e0[i] = e0;
        out_e1[i] = e1;
    }
}

inline BandEnergy compute_band_energy(
    const std::vector<std::vector<float>>& ch0_bands,
    const std::vector<std::vector<float>>& ch1_bands,
    const std::vector<uint8_t>&            is_band,
    bool stereo, int band_count)
{
    BandEnergy result;
    compute_band_energy_into(ch0_bands, ch1_bands, is_band, stereo, band_count, result.e0, result.e1);
    result.total = 0.0f;
    for (int i = 0; i < band_count; ++i) {
        result.total += result.e0[i];
        if (stereo && !is_band[i]) result.total += result.e1[i];
    }
    return result;
}

inline void apply_base_pow(std::vector<float>& e0, std::vector<float>& e1, int band_count, float target_kbps, float num_channels) {
    for (int i = band_count * 3 / 4; i < band_count; i++) {
        e0[i] *= 0.015625;
        e1[i] *= 0.015625;
    }

    if (target_kbps / num_channels < 64) {
        for (int i = band_count * 3 / 4; i < band_count; i++) {
            e0[i] *= 0.015625;
            e1[i] *= 0.015625;
        }
    }
    for (int i = 0; i < band_count; ++i) {
        const float s0 = sqrtf(e0[i]);
        e0[i] = s0 * sqrtf(s0);
        const float s1 = sqrtf(e1[i]);
        e1[i] = s1 * sqrtf(s1);
    }
}

inline void apply_adaptive_pow(std::vector<float>& e0, std::vector<float>& e1,
                               int band_count, bool stereo,
                               float target_kbps, bool has_transient)
{
    if (has_transient) return;

    float exp;
    if (target_kbps <= 128.0f)
        exp = 0.75f;
    else if (target_kbps >= 192.0f)
        exp = 0.95f;
    else
        exp = 0.75f + (0.95f - 0.75f) * (target_kbps - 128.0f) / (192.0f - 128.0f);
    exp = std::clamp(exp, 0.5f, 1.0f);

    float max_energy = 0.0f;
    for (int i = 0; i < band_count; ++i)
        max_energy = fmaxf(max_energy, fmaxf(e0[i], e1[i]));

    if (max_energy > 1e-12f) {
        const float thresh = max_energy * 1e-5f;
        for (int i = 0; i < band_count; ++i) {
            if (e0[i] > thresh)
                e0[i] = powf(e0[i], exp);
            if (stereo && e1[i] > thresh)
                e1[i] = powf(e1[i], exp);
        }
    }
}

inline void apply_narrowband_correction(std::vector<float>& e0, std::vector<float>& e1,
                                        int band_count, bool stereo)
{
    float total_e = 0.0f, low_freq_e = 0.0f;
    const int half_bands = band_count / 2;
    for (int i = 0; i < band_count; ++i) {
        total_e += e0[i];
        if (i < half_bands)
            low_freq_e += e0[i];
    }
    const bool is_narrowband = (total_e > 1e-6f) && (low_freq_e / total_e > 0.98f);
    if (is_narrowband) {
        for (int i = half_bands; i < band_count; ++i) {
            e0[i] *= 0.5f;
            if (stereo)
                e1[i] *= 0.5f;
        }
    }
}

inline void apply_highfreq_attenuation(std::vector<float>& e0, std::vector<float>& e1,
                                       int band_count, float target_kbps,
                                       int num_channels, bool has_transient)
{
    const float kbps_per_channel = target_kbps / float(num_channels);

    if (kbps_per_channel >= 48.0f)
        return;

    float start_gain = 0.25f;
    float end_gain   = 0.05f;


    size_t start;
    if (kbps_per_channel < 48.0f) {
        start = 3 * e0.size() / 8;
        if (kbps_per_channel < 24.0f) {
            start = 2 * e0.size() / 8;
            start_gain = 0.5;
        }

        if (has_transient) {
            if (!(10 < target_kbps / float(num_channels) && target_kbps / float(num_channels) < 28)) {
                start_gain = 0.5;
                end_gain = 0.25;
            }
        }
    } else {
        if (has_transient)
            return;
        start = e0.size() / 2;
    }

    const size_t end = std::min(e0.size(), e1.size());
    if (start >= end)
        return;

    const float denom      = float(end - start - 1);

    for (size_t i = start; i < end; ++i) {
        const float t = denom > 0.0f ? float(i - start) / denom : 1.0f;
        const float gain = start_gain + (end_gain - start_gain) * t;
        e0[i] *= gain;
        e1[i] *= gain;
    }
}

