#pragma once
#include <vector>
#include <cstdint>
#include <cmath>
#include <algorithm>

static constexpr float SCALE_LOG_MIN = -6.0f;
static constexpr float SCALE_LOG_MAX =  1.0f;
static constexpr float SBR_RMS_MIN = 1e-6f;
static constexpr int SBR_RMS_BITS = 6;

struct ScaleExp10Tables {
    float lut6[1 << SBR_RMS_BITS];
    float lut8[256];

    ScaleExp10Tables() {
        constexpr int max6 = (1 << SBR_RMS_BITS) - 1;
        for (int i = 0; i <= max6; ++i) {
            float log_step = SCALE_LOG_MIN + i * (SCALE_LOG_MAX - SCALE_LOG_MIN) / (float)max6;
            lut6[i] = exp10f(log_step);
        }
        for (int i = 0; i < 256; ++i) {
            float log_step = SCALE_LOG_MIN + i * (SCALE_LOG_MAX - SCALE_LOG_MIN) / 255.0f;
            lut8[i] = exp10f(log_step);
        }
    }
};

inline const ScaleExp10Tables& get_scale_exp10_tables() {
    static const ScaleExp10Tables tables;
    return tables;
}

inline float sbr_index_to_rms(uint32_t idx, int sb) {
    if (__builtin_expect(sb == SBR_RMS_BITS, 1)) {
        constexpr uint32_t max6 = (1u << SBR_RMS_BITS) - 1u;
        return get_scale_exp10_tables().lut6[idx > max6 ? max6 : idx];
    }
    if (__builtin_expect(sb == 8, 1)) {
        return get_scale_exp10_tables().lut8[idx > 255u ? 255u : idx];
    }
    int max_idx = (1 << sb) - 1;
    if (idx > (uint32_t)max_idx) idx = max_idx;
    float log_step = SCALE_LOG_MIN + idx * (SCALE_LOG_MAX - SCALE_LOG_MIN) / max_idx;
    return exp10f(log_step);
}

inline int get_scale_bits(int band_idx) {
    (void)band_idx;
    return 8;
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

static constexpr uint8_t IS_INV_HUFF_CODE[16] = {
    0x1, 0x0, 0x5, 0x6, 0x4, 0x19, 0x1B, 0x9,
    0x7, 0x1A, 0x18, 0x1F, 0x5, 0x1E, 0x8, 0x0E
};
static constexpr uint8_t IS_INV_HUFF_LEN[16] = {
    1, 3, 4, 5, 4, 6, 6, 6, 4, 6, 6, 7, 5, 7, 6, 6
};

struct HuffLutEntry8 {
    int8_t  symbol;
    uint8_t length;
};

inline const HuffLutEntry8* get_is_inv_huff_lut() {
    static HuffLutEntry8 lut[1 << 7];
    static bool built = false;
    if (!built) {
        built = true;
        for (int i = 0; i < 128; ++i) { lut[i].symbol = 0; lut[i].length = 0; }
        for (int sym = 0; sym < 16; ++sym) {
            const int len = IS_INV_HUFF_LEN[sym];
            const int prefix = static_cast<int>(IS_INV_HUFF_CODE[sym]) << (7 - len);
            const int cnt = 1 << (7 - len);
            for (int s = 0; s < cnt; ++s) {
                lut[prefix + s].symbol = static_cast<int8_t>(sym);
                lut[prefix + s].length = static_cast<uint8_t>(len);
            }
        }
    }
    return lut;
}

inline float idx_to_step(uint32_t idx, int sb) {
    if (__builtin_expect(sb == 8, 1)) {
        return get_scale_exp10_tables().lut8[idx > 255u ? 255u : idx];
    }
    if (sb == SBR_RMS_BITS) {
        constexpr uint32_t max6 = (1u << SBR_RMS_BITS) - 1u;
        return get_scale_exp10_tables().lut6[idx > max6 ? max6 : idx];
    }
    int max_idx = (1 << sb) - 1;
    if (idx > (uint32_t)max_idx) idx = max_idx;
    float log_step = SCALE_LOG_MIN + idx * (SCALE_LOG_MAX - SCALE_LOG_MIN) / max_idx;
    return exp10f(log_step);
}
