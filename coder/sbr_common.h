#pragma once
#include <cstdint>
#include <array>
#include <algorithm>
#include "codec_utils.h"
#include "pred_state.h"

inline constexpr int SBR_MAX_BANDS  = 64;
inline constexpr int SBR_PRED_MODES = 3;   
inline constexpr int SBR_MODE_FREQ  = 1;
inline constexpr int SBR_RMS_ESC    = 24;  
inline constexpr int SBR_RMS_SYMS   = SBR_RMS_ESC + 1;
inline constexpr int SBR_RMS_MAXLEN = 11;
inline constexpr int SBR_SHAPE_MAXLEN = 9;

inline int get_scale_bits_sbr(int idx, int total_bands) {
    return idx < total_bands / 2 ? 8 : SBR_RMS_BITS;
}

inline constexpr uint8_t SBR_RMS_LEN[SBR_PRED_MODES][SBR_RMS_SYMS] = {
    { 1, 2, 3, 5, 5, 6, 7, 7, 8, 8, 8, 8, 9, 9, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 8 },
    { 4, 4, 3, 3, 3, 3, 4, 4, 6, 5, 7, 5, 7, 5, 8, 6, 8, 6, 8, 6, 9, 6, 9, 6, 5 },
    { 2, 2, 3, 4, 4, 5, 5, 5, 5, 6, 6, 6, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 9, 9, 6 }
};
inline constexpr uint8_t SBR_SHAPE_LEN[16][16] = {
    { 1, 6, 8, 5, 8, 8, 7, 3, 6, 7, 9, 4, 5, 4, 3, 9 },
    { 1, 2, 9, 3, 9, 7, 9, 4, 9, 8, 9, 6, 8, 6, 8, 9 },
    { 2, 8, 1, 4, 9, 9, 4, 5, 9, 9, 8, 7, 9, 8, 4, 9 },
    { 1, 3, 5, 3, 9, 8, 7, 3, 8, 7, 9, 5, 9, 6, 6, 9 },
    { 2, 9, 9, 9, 1, 8, 5, 5, 8, 9, 9, 8, 3, 7, 5, 9 },
    { 1, 4, 7, 4, 4, 4, 9, 3, 9, 6, 9, 6, 7, 4, 7, 9 },
    { 2, 8, 3, 7, 6, 9, 2, 4, 9, 9, 8, 8, 6, 8, 2, 9 },
    { 1, 4, 7, 4, 8, 8, 6, 2, 8, 8, 9, 5, 8, 6, 5, 9 },
    { 2, 7, 8, 8, 8, 9, 7, 7, 1, 6, 7, 6, 3, 6, 5, 9 },
    { 1, 4, 9, 5, 9, 6, 8, 5, 3, 4, 8, 5, 5, 4, 5, 8 },
    { 1, 9, 5, 8, 9, 9, 6, 9, 5, 7, 4, 4, 6, 7, 2, 8 },
    { 1, 5, 7, 4, 9, 9, 9, 3, 5, 6, 6, 3, 6, 5, 5, 9 },
    { 2, 7, 8, 8, 5, 9, 6, 7, 3, 7, 8, 7, 2, 5, 2, 9 },
    { 1, 4, 8, 5, 8, 6, 9, 4, 4, 5, 8, 5, 4, 4, 4, 9 },
    { 1, 7, 6, 6, 7, 9, 5, 5, 5, 8, 7, 6, 4, 6, 2, 9 },
    { 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4 }
};

template <int N>
constexpr std::array<uint16_t, N> sbr_canonical_codes(const uint8_t (&len)[N]) {
    std::array<uint16_t, N> code{};
    uint32_t next = 0;
    for (int l = 1; l <= 16; ++l) {
        for (int s = 0; s < N; ++s)
            if (len[s] == l) code[s] = static_cast<uint16_t>(next++);
        next <<= 1;
    }
    return code;
}

inline bool sbr_has_history(const ModeState& st, bool can_pred, int band) {
    return can_pred && band < (int)st.prev_sbr_valid.size() && st.prev_sbr_valid[band];
}

inline int sbr_convert_index(int v, int from_bits, int to_bits) {
    if (from_bits == to_bits) return v;
    if (from_bits == 8 && to_bits == 6) return (v * 63 + 127) / 255;
    if (from_bits == 6 && to_bits == 8) return (v * 255 + 31) / 63;
    const int from = (1 << from_bits) - 1, to = (1 << to_bits) - 1;
    return (v * to + from / 2) / from;
}

inline int sbr_predict_rms(int mode, int band, int prev, int prev_value,
                           int total_bands, const ModeState& st, bool can_pred)
{
    const int bits = get_scale_bits_sbr(band, total_bands);
    const int time = sbr_has_history(st, can_pred, band)
        ? (int)st.prev_sbr_rms[band] : -1;
    if (prev < 0)
        return mode == SBR_MODE_FREQ ? -1 : time;

    const int prev_bits = get_scale_bits_sbr(prev, total_bands);
    const int freq = sbr_convert_index(prev_value, prev_bits, bits);
    if (mode == SBR_MODE_FREQ || time < 0)
        return freq;
    if (mode == 0 || !sbr_has_history(st, can_pred, prev))
        return time;

    const int slope = time - sbr_convert_index((int)st.prev_sbr_rms[prev], prev_bits, bits);
    return std::clamp(freq + slope, 0, (1 << bits) - 1);
}
