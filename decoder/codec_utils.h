#pragma once
#include <vector>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include "precision.h"

static constexpr float SCALE_LOG_MIN = -6.0f;
static constexpr float SCALE_LOG_MAX =  1.0f;
static constexpr float SBR_RMS_MIN = 1e-6f;

struct ScaleExp10Tables {
    float lut[QUANT_BITS_MAX - QUANT_BITS_MIN + 1][256] = {};

    ScaleExp10Tables() {
        for (int bits = QUANT_BITS_MIN; bits <= QUANT_BITS_MAX; ++bits) {
            const int max = (1 << bits) - 1;
            for (int i = 0; i <= max; ++i) {
                float log_step = SCALE_LOG_MIN + i * (SCALE_LOG_MAX - SCALE_LOG_MIN) / (float)max;
#if defined(__GLIBC__)
                lut[bits - QUANT_BITS_MIN][i] = exp10f(log_step);
#else
                lut[bits - QUANT_BITS_MIN][i] = std::pow(10.0f, log_step);
#endif
            }
        }
    }
};

inline const ScaleExp10Tables g_scale_exp10_tables;

inline const ScaleExp10Tables& get_scale_exp10_tables() {
    return g_scale_exp10_tables;
}

inline float idx_to_step(uint32_t idx, int bits) {
    const uint32_t max = (1u << bits) - 1u;
    return g_scale_exp10_tables.lut[bits - QUANT_BITS_MIN][idx > max ? max : idx];
}

inline float sbr_index_to_rms(uint32_t idx, int sb) {
    return idx_to_step(idx, sb);
}


inline std::vector<bool> unpack_bits(const uint8_t* data, int bytes, int total_bits) {
    std::vector<bool> bits(total_bits, false);
    for (int i = 0; i < total_bits; ++i) {
        int byte_idx = i / 8;
        if (byte_idx >= bytes) break;
        bits[i] = (data[byte_idx] >> (i % 8)) & 1;
    }
    return bits;
}

inline std::vector<int> compute_band_shapes(int block_size, int level) {
    std::vector<int> shapes = {block_size};
    for (int l = 0; l < level; ++l) {
        std::vector<int> new_shapes;
        new_shapes.reserve(shapes.size() * 2);
        for (int s : shapes) {
            new_shapes.push_back((s + 1) >> 1);
            new_shapes.push_back(s >> 1);
        }
        shapes = std::move(new_shapes);
    }
    return shapes;
}

struct HuffLutEntry8 {
    int8_t  symbol;
    uint8_t length;
};

