#pragma once
#include <vector>
#include <cstdint>
#include <array>

static constexpr uint32_t SAME_MODE_PRED_MAX_AGE = 4;

static constexpr uint32_t CELL_PRED_MAX_AGE = 32;

struct ModeState {
    bool     ready  = false;
    uint32_t last_bi = 0;
    bool prev_scale_k_valid = false;
    bool prev_scale_k0_valid = false;
    bool prev_scale_k1_valid = false;
    uint8_t prev_scale_k0 = 0;
    uint8_t prev_scale_k1 = 0;

    std::vector<uint8_t> prev_mode_ms;
    std::vector<uint8_t> prev_active0;
    std::vector<uint8_t> prev_active1;

    std::vector<uint32_t> prev_scale0;
    std::vector<uint32_t> prev_scale1;
    std::vector<uint8_t>  scale_valid0;
    std::vector<uint8_t>  scale_valid1;
    std::vector<uint32_t> scale_bi0;
    std::vector<uint32_t> scale_bi1;

    std::vector<uint8_t>  prev_k_sub0;
    std::vector<uint8_t>  prev_k_sub1;
    std::vector<uint8_t>  k_valid0;
    std::vector<uint8_t>  k_valid1;
    std::vector<uint32_t> k_bi0;
    std::vector<uint32_t> k_bi1;

    std::vector<uint32_t> prev_sbr_rms;
    std::vector<uint8_t>  prev_sbr_noise;
    std::vector<uint8_t>  prev_sbr_shape;
    std::vector<uint8_t>  prev_sbr_valid;
    std::vector<uint32_t> sbr_bi;

    std::vector<std::array<int8_t, 4>>  prev_is_coeff;
    std::vector<std::array<uint8_t, 4>> prev_is_inv;
    std::vector<uint8_t>  prev_is_valid;
    std::vector<uint32_t> is_bi;

    // Causal fixed-point EMA state for lossless CABAC IS prediction
    std::vector<int16_t>  is_ema_r_x16;
    std::vector<uint16_t> is_ema_var_x16;
    std::vector<uint16_t> is_ema_inv_x256;
    std::vector<uint8_t>  is_ema_valid;

    void ensure(int bands) {
        if ((int)prev_scale0.size() != bands) {
            prev_mode_ms.assign(bands, 0);
            prev_active0.assign(bands, 0);
            prev_active1.assign(bands, 0);

            prev_scale0.assign(bands, 0);
            prev_scale1.assign(bands, 0);
            scale_valid0.assign(bands, 0);
            scale_valid1.assign(bands, 0);
            scale_bi0.assign(bands, 0);
            scale_bi1.assign(bands, 0);

            prev_k_sub0.assign(bands, 0);
            prev_k_sub1.assign(bands, 0);
            k_valid0.assign(bands, 0);
            k_valid1.assign(bands, 0);
            k_bi0.assign(bands, 0);
            k_bi1.assign(bands, 0);

            prev_sbr_rms.assign(bands, 0);
            prev_sbr_noise.assign(bands, 0);
            prev_sbr_shape.assign(bands, 0);
            prev_sbr_valid.assign(bands, 0);
            sbr_bi.assign(bands, 0);

            prev_is_coeff.assign(bands, std::array<int8_t, 4>{});
            prev_is_inv.assign(bands, std::array<uint8_t, 4>{});
            prev_is_valid.assign(bands, 0);
            is_bi.assign(bands, 0);

            is_ema_r_x16.assign(bands, 7 * 16);
            is_ema_var_x16.assign(bands, 24);
            is_ema_inv_x256.assign(bands, 51);
            is_ema_valid.assign(bands, 0);

            prev_scale_k_valid = false;
            prev_scale_k0_valid = false;
            prev_scale_k1_valid = false;
            ready = false;
        }
    }

    void begin_block(uint32_t bi) {
        expire(scale_valid0, scale_bi0, bi);
        expire(scale_valid1, scale_bi1, bi);
        expire(k_valid0, k_bi0, bi);
        expire(k_valid1, k_bi1, bi);
        expire(prev_sbr_valid, sbr_bi, bi);
        expire(prev_is_valid, is_bi, bi);
    }

    void set_scale(int ch, int i, uint32_t idx, uint32_t bi) {
        (ch ? prev_scale1 : prev_scale0)[i] = idx;
        (ch ? scale_valid1 : scale_valid0)[i] = 1;
        (ch ? scale_bi1 : scale_bi0)[i] = bi;
    }
    void set_k_sub(int ch, int i, uint8_t mode, uint32_t bi) {
        (ch ? prev_k_sub1 : prev_k_sub0)[i] = mode;
        (ch ? k_valid1 : k_valid0)[i] = 1;
        (ch ? k_bi1 : k_bi0)[i] = bi;
    }
    void set_sbr(int i, uint32_t rms, bool noise, uint8_t shape, uint32_t bi) {
        prev_sbr_rms[i]   = rms;
        prev_sbr_noise[i] = noise ? 1 : 0;
        prev_sbr_shape[i] = shape;
        prev_sbr_valid[i] = 1;
        sbr_bi[i] = bi;
    }
    void set_is(int i, const std::array<int8_t, 4>& coeff,
                const std::array<uint8_t, 4>& inv, uint32_t bi) {
        prev_is_coeff[i] = coeff;
        prev_is_inv[i]   = inv;
        prev_is_valid[i] = 1;
        is_bi[i] = bi;
    }

    bool has_scale(int ch, int i) const {
        const auto& v = ch ? scale_valid1 : scale_valid0;
        return i >= 0 && i < (int)v.size() && v[i];
    }
    bool has_k_sub(int ch, int i) const {
        const auto& v = ch ? k_valid1 : k_valid0;
        return i >= 0 && i < (int)v.size() && v[i];
    }

private:
    static void expire(std::vector<uint8_t>& valid,
                       const std::vector<uint32_t>& stamp, uint32_t bi) {
        for (size_t i = 0; i < valid.size(); ++i)
            if (valid[i] && bi > stamp[i] && bi - stamp[i] > CELL_PRED_MAX_AGE)
                valid[i] = 0;
    }
};

struct PredContext {
    ModeState long_state;
    ModeState short_state;
};
