#pragma once
#include <cstdint>
#include "codec_utils.h"
#include "precision.h"
#include "pred_state.h"

inline constexpr int SBR_MAX_BANDS = 64;

inline int get_scale_bits_sbr(int idx, int total_bands) {
    return sbr_bits(idx, total_bands);
}
