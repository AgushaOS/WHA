#pragma once
#include <vector>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <climits>

inline int get_scale_bits(int band_idx) {
    return 8;
}

inline int compute_optimal_rice_k(const std::vector<uint32_t>& vals, int max_k = 7) {
    const size_t n = vals.size();
    if (n == 0) return 0;
    if (max_k == 7) {
        size_t s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
        for (uint32_t v : vals) {
            s0 += v;
            s1 += v >> 1;
            s2 += v >> 2;
            s3 += v >> 3;
            s4 += v >> 4;
            s5 += v >> 5;
            s6 += v >> 6;
            s7 += v >> 7;
        }
        const size_t costs[8] = {
            s0 + n,     s1 + n * 2, s2 + n * 3, s3 + n * 4,
            s4 + n * 5, s5 + n * 6, s6 + n * 7, s7 + n * 8
        };
        int best_k = 0;
        size_t best_bits = costs[0];
        for (int k = 1; k <= 7; ++k) {
            if (costs[k] < best_bits) {
                best_bits = costs[k];
                best_k = k;
            }
        }
        return best_k;
    }
    int    best_k    = 0;
    size_t best_bits = SIZE_MAX;
    for (int k = 0; k <= max_k; ++k) {
        size_t total = 0;
        for (uint32_t v : vals)
            total += (v >> k);
        total += n * static_cast<size_t>(1 + k);
        if (total < best_bits) {
            best_bits = total;
            best_k    = k;
        }
    }
    return best_k;
}

inline size_t estimate_rice_bits(const std::vector<uint32_t>& vals, int k) {
    size_t total = 0;
    for (uint32_t v : vals)
        total += (v >> k) + 1 + k;
    return total;
}

inline std::vector<uint8_t> pack_bits(const std::vector<bool>& bits, int start, int end) {
    int count = end - start;
    int bytes = (count + 7) / 8;
    std::vector<uint8_t> packed(bytes, 0);
    for (int i = start; i < end; ++i) {
        if (bits[i]) {
            int idx = i - start;
            packed[idx / 8] |= (1 << (idx % 8));
        }
    }
    return packed;
}

inline float scale_and_bits_to_step(float scale, int bits) {
    if (bits <= 0) return 0.0f;
    int max_int = (bits > 1) ? ((1 << (bits - 1)) - 1) : 1;
    return scale / max_int;
}

static constexpr float SCALE_LOG_MIN = -6.0f;
static constexpr float SCALE_LOG_MAX =  1.0f;
static constexpr float SBR_RMS_MIN = 1e-6f;
static constexpr int SBR_RMS_BITS = 6;

inline uint32_t sbr_rms_to_index(float step, int sb) {
    if (step <= 0.0f) return 0;
    float log_s   = log10f(std::max(step, 1e-12f));
    int   max_idx = (1 << sb) - 1;
    int   idx     = (int)((log_s - SCALE_LOG_MIN) * max_idx / (SCALE_LOG_MAX - SCALE_LOG_MIN));
    idx = std::clamp(idx, 0, max_idx);
    return (uint32_t)idx;
}

static constexpr uint8_t IS_INV_HUFF_CODE[16] = {
    0x1, 0x0, 0x5, 0x6, 0x4, 0x19, 0x1B, 0x9,
    0x7, 0x1A, 0x18, 0x1F, 0x5, 0x1E, 0x8, 0x0E
};
static constexpr uint8_t IS_INV_HUFF_LEN[16] = {
    1, 3, 4, 5, 4, 6, 6, 6, 4, 6, 6, 7, 5, 7, 6, 6
};

inline uint32_t get_scale_idx(float step, int sb) {
    if (step <= 0.0f) return 0;
    float log_s   = log10f(std::max(step, 1e-12f));
    int   max_idx = (1 << sb) - 1;
    int   idx     = (int)((log_s - SCALE_LOG_MIN) * max_idx / (SCALE_LOG_MAX - SCALE_LOG_MIN));
    idx = std::clamp(idx, 0, max_idx);
    return (uint32_t)idx;
}