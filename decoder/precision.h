#pragma once
#include <cstdint>
#include <algorithm>

inline constexpr int QUANT_BITS_MIN = 4;
inline constexpr int QUANT_BITS_MAX = 8;

inline constexpr uint8_t SCALE_BITS_32[32] = {
    8,8,8,8, 8,8,8,8,
    8,8,8,8, 8,8,8,8,
    8,8,8,8, 8,8,8,8,
    8,8,8,8, 8,8,8,8 };
inline constexpr uint8_t SCALE_BITS_16[16] = {
    8,8,8,8, 8,8,8,8,
    8,8,8,8, 8,8,8,8 };

inline constexpr uint8_t SBR_BITS_32[32] = {
    8,8,8,8, 8,8,8,8,
    8,8,8,8, 8,8,8,8,
    6,6,6,6, 6,6,6,6,
    6,6,6,6, 6,6,6,6 };
inline constexpr uint8_t SBR_BITS_16[16] = {
    8,8,8,8, 8,8,8,8,
    6,6,6,6, 6,6,6,6 };

inline constexpr int16_t WPT_GAIN_Q14_16[16] = {
    -1374, -661, -56, -567, -42, 649, 46, -479,
     -125,  745, 1355, 662, 138, 649, 43, -670
};
inline constexpr int16_t WPT_GAIN_Q14_32[32] = {
    -1726, -1013, -408, -919, -394,  297, -306,  -831,
     -477,   393, 1002,  310, -214,  304, -229,  -736,
     -585,   322,  994,  490, 1015, 1707, 1098,   227,
     -126,   399, 1002,  310, -214,  297, -309, -1021
};

inline constexpr int wpt_gain_q14(int band, int band_count) {
    if (band_count > 16)
        return WPT_GAIN_Q14_32[band < 0 ? 0 : (band > 31 ? 31 : band)];
    return WPT_GAIN_Q14_16[band < 0 ? 0 : (band > 15 ? 15 : band)];
}

inline constexpr int wpt_div_mask(int x, int bits) {
    switch (bits) {
        case 8: return x / 255;
        case 6: return x / 63;
        case 7: return x / 127;
        case 5: return x / 31;
        case 4: return x / 15;
        default: return x / ((1 << bits) - 1);
    }
}

inline constexpr int wpt_gain_pred_idx(int prev_val, int prev_bits, int prev_band,
                                       int cur_bits, int cur_band, int band_count) {
    const int from_max = (1 << prev_bits) - 1;
    const int to_max   = (1 << cur_bits) - 1;
    const int gp = wpt_gain_q14(prev_band, band_count);
    const int gc = wpt_gain_q14(cur_band, band_count);
    const int norm_q14 = wpt_div_mask(prev_val * 16384 + (from_max >> 1), prev_bits) - gp;
    const int num = (norm_q14 + gc) * to_max;
    const int res = num >= 0 ? ((num + 8192) >> 14) : -((-num + 8192) >> 14);
    return res < 0 ? 0 : (res > to_max ? to_max : res);
}

inline constexpr int scale_bits(int band, int band_count) {
    return band_count > 16 ? SCALE_BITS_32[band < 31 ? band : 31] : SCALE_BITS_16[band < 15 ? band : 15];
}
inline constexpr int sbr_bits(int band, int band_count) {
    return band_count > 16 ? SBR_BITS_32[band < 31 ? band : 31] : SBR_BITS_16[band < 15 ? band : 15];
}

inline constexpr int rebits(int v, int from_bits, int to_bits) {
    if (from_bits == to_bits) return v;
    const int from = (1 << from_bits) - 1, to = (1 << to_bits) - 1;
    return v < 0 ? -((-v * to + from / 2) / from) : (v * to + from / 2) / from;
}

template <int N>
inline constexpr bool quant_bits_ok(const uint8_t (&t)[N]) {
    for (int i = 0; i < N; ++i)
        if (t[i] < QUANT_BITS_MIN || t[i] > QUANT_BITS_MAX) return false;
    return true;
}
static_assert(quant_bits_ok(SCALE_BITS_32) && quant_bits_ok(SCALE_BITS_16) &&
              quant_bits_ok(SBR_BITS_32) && quant_bits_ok(SBR_BITS_16), "precision must be 4..8 bits");

inline constexpr float PAN_SBR_MAX_KBPS_PER_CHANNEL = 32.0f;
inline int pan_sbr_start(float target_kbps, int num_channels, bool sbr_on, bool is_on, int band_count) {
    const bool on = num_channels == 2 && sbr_on && is_on &&
                    target_kbps / 2.0f < PAN_SBR_MAX_KBPS_PER_CHANNEL;
    return on ? band_count - band_count / 4 : band_count;
}
