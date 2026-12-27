#pragma once
#include <cstdint>

struct KidxHuffSym {
    uint16_t code;
    uint8_t  sym;
    uint8_t  len;
};

static constexpr int KIDX_COEFF_HUFF_LO = 0;
static constexpr int KIDX_COEFF_HUFF_HI = 16;
static constexpr int KIDX_COEFF_HUFF_SLOTS = 8;
static constexpr int KIDX_COEFF_HUFF_BASELINE_SLOT = 0;

static constexpr uint8_t KIDX_HUFF_SLOT_OFF[KIDX_COEFF_HUFF_SLOTS + 1] = {
    0, 16, 24, 32, 38, 48, 57, 67, 74
};

static constexpr uint32_t KIDX_HUFF_VALID_MASK[KIDX_COEFF_HUFF_SLOTS] = {
    0x1FDFFu, 0x0258Fu, 0x0348Fu, 0x0006Fu,
    0x01DCFu, 0x0619Fu, 0x03D8Fu, 0x0254Eu,
};

static constexpr KidxHuffSym KIDX_COEFF_HUFF_SYMS[74] = {
    {0x0002, 0, 2}, {0x0001, 1, 3}, {0x0001, 2, 2}, {0x0006, 3, 3},
    {0x0007, 4, 6}, {0x00E9, 5, 8}, {0x0006, 6, 6}, {0x0000, 7, 4},
    {0x003B, 8, 6}, {0x000F, 10, 4}, {0x0005, 11, 6}, {0x0004, 12, 6},
    {0x001C, 13, 5}, {0x0075, 14, 7}, {0x01D1, 15, 9}, {0x01D0, 16, 9},
    {0x0003, 0, 2}, {0x0007, 1, 4}, {0x0002, 2, 2}, {0x0000, 3, 2},
    {0x000D, 7, 5}, {0x0018, 8, 6}, {0x0002, 10, 3}, {0x0019, 13, 6},
    {0x0003, 0, 2}, {0x0002, 1, 3}, {0x0002, 2, 2}, {0x0003, 3, 3},
    {0x0007, 7, 5}, {0x0002, 10, 4}, {0x0006, 12, 5}, {0x0000, 13, 3},
    {0x0000, 0, 1}, {0x000F, 1, 4}, {0x0002, 2, 2}, {0x0006, 3, 3},
    {0x001C, 5, 5}, {0x001D, 6, 5},
    {0x0003, 0, 2}, {0x0001, 1, 3}, {0x0001, 2, 2}, {0x0004, 3, 3},
    {0x000A, 6, 4}, {0x0000, 7, 4}, {0x0002, 8, 5}, {0x000B, 10, 4},
    {0x0006, 11, 6}, {0x0007, 12, 6},
    {0x0001, 0, 2}, {0x000F, 1, 4}, {0x0002, 2, 2}, {0x0006, 3, 3},
    {0x0005, 4, 5}, {0x0003, 7, 4}, {0x0004, 8, 5}, {0x0000, 13, 3},
    {0x000E, 14, 4},
    {0x0003, 0, 2}, {0x0004, 1, 3}, {0x0001, 2, 2}, {0x0005, 3, 3},
    {0x0006, 7, 5}, {0x0005, 8, 5}, {0x0000, 10, 3}, {0x0004, 11, 5},
    {0x000E, 12, 6}, {0x000F, 13, 6},
    {0x0006, 1, 3}, {0x0007, 2, 3}, {0x0000, 3, 2}, {0x0005, 6, 4},
    {0x0003, 8, 3}, {0x0002, 10, 2}, {0x0004, 13, 4},
};

static inline bool kidx_huff_lookup(int slot, uint32_t sym, uint16_t& code_out, uint8_t& len_out) {
    if (sym > 16u || !(KIDX_HUFF_VALID_MASK[slot] & (1u << sym))) return false;
    const int begin = KIDX_HUFF_SLOT_OFF[slot];
    const int end   = KIDX_HUFF_SLOT_OFF[slot + 1];
    for (int i = begin; i < end; ++i) {
        if (KIDX_COEFF_HUFF_SYMS[i].sym == sym) {
            code_out = KIDX_COEFF_HUFF_SYMS[i].code;
            len_out  = KIDX_COEFF_HUFF_SYMS[i].len;
            return true;
        }
    }
    return false;
}
