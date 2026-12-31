#pragma once
#include <vector>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <climits>
#include <limits>
#include "precision.h"
 
 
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

static inline float fast_log2f_pos(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    const int32_t e = static_cast<int32_t>(bits - 0x3f3504f3u) >> 23;
    bits -= static_cast<uint32_t>(e) << 23;
    float m;
    std::memcpy(&m, &bits, sizeof(m));
    const float u = m - 1.0f;
    return static_cast<float>(e) + u * (1.4426950f + u * (-0.7213475f + u * (0.4808983f - 0.310f * u)));
}

struct QuantConst { float k, b_mid, b_ceil; };
inline constexpr QuantConst quant_const(int bits) {
    const float m = static_cast<float>((1 << bits) - 1);
    return { 0.3010299956639812f * (m / 7.0f), 6.0f * (m / 7.0f) + 0.5f, 6.0f * (m / 7.0f) + 0.999f };
}
inline constexpr QuantConst QUANT_CONST[9] = {
    {}, {}, {}, {}, quant_const(4), quant_const(5), quant_const(6), quant_const(7), quant_const(8) };

struct ScaleStepTable {
    float lut[256];
    float inv_lut[256];
    float mid[256];
    float ceil[256];
};

struct ScaleQuantTables {
    ScaleStepTable t[QUANT_BITS_MAX - QUANT_BITS_MIN + 1];

    ScaleQuantTables() {
        constexpr double log_min = -6.0;
        constexpr double log_span = 7.0;
        for (int bits = QUANT_BITS_MIN; bits <= QUANT_BITS_MAX; ++bits) {
            ScaleStepTable& q = t[bits - QUANT_BITS_MIN];
            const int max = (1 << bits) - 1;
            for (int i = 0; i <= max; ++i) {
                const float v = static_cast<float>(std::pow(10.0, log_min + i * log_span / static_cast<double>(max)));
                q.lut[i] = v;
                q.inv_lut[i] = 1.0f / v;
                q.mid[i] = (i < max)
                    ? static_cast<float>(std::pow(10.0, log_min + (i + 0.5) * log_span / static_cast<double>(max)))
                    : std::numeric_limits<float>::infinity();
                q.ceil[i] = (i < max)
                    ? static_cast<float>(std::pow(10.0, log_min + (i + 1e-3) * log_span / static_cast<double>(max)))
                    : std::numeric_limits<float>::infinity();
            }
        }
    }
    const ScaleStepTable& operator[](int bits) const { return t[bits - QUANT_BITS_MIN]; }
};

inline const ScaleQuantTables g_scale_quant_tables;

inline int get_scale_idx_ceil(float want, int bits) {
    const ScaleStepTable& q = g_scale_quant_tables[bits];
    const int max = (1 << bits) - 1;
    if (__builtin_expect(!(want > q.ceil[0]), 0)) return 0;
    if (__builtin_expect(want > q.ceil[max - 1], 0)) return max;
    int idx = static_cast<int>(fast_log2f_pos(want) * QUANT_CONST[bits].k + QUANT_CONST[bits].b_ceil);
    if (idx < 0) idx = 0;
    else if (idx > max) idx = max;
    if (idx < max && want > q.ceil[idx]) ++idx;
    else if (idx > 0 && want <= q.ceil[idx - 1]) --idx;
    return idx;
}

inline uint32_t get_scale_idx(float step, int bits) {
    const ScaleStepTable& q = g_scale_quant_tables[bits];
    const int max = (1 << bits) - 1;
    if (__builtin_expect(!(step >= q.mid[0]), 0)) return 0u;
    if (__builtin_expect(step >= q.mid[max - 1], 0)) return static_cast<uint32_t>(max);
    int idx = static_cast<int>(fast_log2f_pos(step) * QUANT_CONST[bits].k + QUANT_CONST[bits].b_mid);
    if (idx < 0) idx = 0;
    else if (idx > max) idx = max;
    if (idx < max && step >= q.mid[idx]) ++idx;
    else if (idx > 0 && step < q.mid[idx - 1]) --idx;
    return static_cast<uint32_t>(idx);
}

inline uint32_t sbr_rms_to_index(float rms, int sb) {
    return get_scale_idx(rms, sb);
}
