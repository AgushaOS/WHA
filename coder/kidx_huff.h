#pragma once
#include <cstdint>

struct KidxHuffSym {
    uint16_t code;
    uint8_t  sym;
    uint8_t  len;
};

static constexpr int KIDX_COEFF_HUFF_LO = 0;
static constexpr int KIDX_COEFF_HUFF_HI = 22;
static constexpr int KIDX_HUFF_MAX_LEN = 9;
static constexpr int KIDX_COEFF_HUFF_SLOTS = 8;
static constexpr int KIDX_COEFF_HUFF_BASELINE_SLOT = 0;

static constexpr uint8_t KIDX_HUFF_SLOT_OFF[KIDX_COEFF_HUFF_SLOTS + 1] = {
    0, 23, 44, 56, 73, 86, 106, 126, 146
};

static constexpr uint32_t KIDX_HUFF_VALID_MASK[KIDX_COEFF_HUFF_SLOTS] = {
    0x7FFFFFu, 0x7FFFF5u, 0x100BFFu, 0x507FFFu,
    0x507BE9u, 0x78FFFFu, 0x79FFF7u, 0x7FFFF8u,
};

static constexpr KidxHuffSym KIDX_COEFF_HUFF_SYMS[146] = {
    {0x078, 0, 7}, {0x038, 1, 6}, {0x00C, 2, 4}, {0x079, 3, 7}, {0x000, 4, 2}, {0x07A, 5, 7},
    {0x01A, 6, 5}, {0x004, 7, 3}, {0x039, 8, 6}, {0x03A, 9, 6}, {0x005, 10, 3}, {0x001, 11, 2},
    {0x03B, 12, 6}, {0x07B, 13, 7}, {0x0FA, 14, 8}, {0x0FB, 15, 8}, {0x1FE, 16, 9}, {0x1FF, 17, 9},
    {0x0FC, 18, 8}, {0x01B, 19, 5}, {0x07C, 20, 7}, {0x0FD, 21, 8}, {0x0FE, 22, 8},
    {0x07A, 0, 7}, {0x002, 2, 2}, {0x000, 4, 1}, {0x1FA, 5, 9}, {0x00C, 6, 4}, {0x00D, 7, 4},
    {0x038, 8, 6}, {0x039, 9, 6}, {0x03A, 10, 6}, {0x03B, 11, 6}, {0x03C, 12, 6}, {0x07B, 13, 7},
    {0x0FA, 14, 8}, {0x1FB, 15, 9}, {0x1FC, 16, 9}, {0x1FD, 17, 9}, {0x1FE, 18, 9}, {0x07C, 19, 7},
    {0x0FB, 20, 8}, {0x0FC, 21, 8}, {0x1FF, 22, 9},
    {0x01C, 0, 5}, {0x01D, 1, 5}, {0x01E, 2, 5}, {0x00A, 3, 4}, {0x00B, 4, 4}, {0x00C, 5, 4},
    {0x002, 6, 3}, {0x000, 7, 2}, {0x01F, 8, 5}, {0x003, 9, 3}, {0x004, 11, 3}, {0x00D, 20, 4},
    {0x0FC, 0, 8}, {0x000, 1, 2}, {0x002, 2, 3}, {0x07C, 3, 7}, {0x01C, 4, 5}, {0x01D, 5, 5},
    {0x003, 6, 3}, {0x004, 7, 3}, {0x00A, 8, 4}, {0x00B, 9, 4}, {0x00C, 10, 4}, {0x01E, 11, 5},
    {0x00D, 12, 4}, {0x0FD, 13, 8}, {0x0FE, 14, 8}, {0x07D, 20, 7}, {0x0FF, 22, 8},
    {0x1FA, 0, 9}, {0x1FB, 3, 9}, {0x00E, 5, 4}, {0x002, 6, 2}, {0x006, 7, 3}, {0x000, 8, 1},
    {0x01E, 9, 5}, {0x1FC, 11, 9}, {0x0FC, 12, 8}, {0x1FD, 13, 9}, {0x1FE, 14, 9}, {0x03E, 20, 6},
    {0x1FF, 22, 9},
    {0x000, 0, 3}, {0x001, 1, 3}, {0x002, 2, 3}, {0x0FC, 3, 8}, {0x03C, 4, 6}, {0x01A, 5, 5},
    {0x003, 6, 3}, {0x004, 7, 3}, {0x00A, 8, 4}, {0x01B, 9, 5}, {0x00B, 10, 4}, {0x03D, 11, 6},
    {0x01C, 12, 5}, {0x01D, 13, 5}, {0x1FE, 14, 9}, {0x1FF, 15, 9}, {0x03E, 19, 6}, {0x00C, 20, 4},
    {0x0FD, 21, 8}, {0x0FE, 22, 8},
    {0x1FA, 0, 9}, {0x07C, 1, 7}, {0x1FB, 2, 9}, {0x1FC, 4, 9}, {0x1FD, 5, 9}, {0x000, 6, 2},
    {0x001, 7, 2}, {0x00A, 8, 4}, {0x00B, 9, 4}, {0x00C, 10, 4}, {0x0FC, 11, 8}, {0x004, 12, 3},
    {0x03C, 13, 6}, {0x07D, 14, 7}, {0x1FE, 15, 9}, {0x1FF, 16, 9}, {0x00D, 19, 4}, {0x01C, 20, 5},
    {0x03D, 21, 6}, {0x01D, 22, 5},
    {0x1FA, 3, 9}, {0x1FB, 4, 9}, {0x1FC, 5, 9}, {0x1FD, 6, 9}, {0x07A, 7, 7}, {0x004, 8, 3},
    {0x000, 9, 2}, {0x001, 10, 2}, {0x03C, 11, 6}, {0x005, 12, 3}, {0x00C, 13, 4}, {0x07B, 14, 7},
    {0x0FC, 15, 8}, {0x07C, 16, 7}, {0x1FE, 17, 9}, {0x1FF, 18, 9}, {0x00D, 19, 4}, {0x07D, 20, 7},
    {0x01C, 21, 5}, {0x01D, 22, 5},
};

static inline bool kidx_huff_lookup(int slot, uint32_t sym, uint16_t& code_out, uint8_t& len_out) {
    if (sym > 22u || !(KIDX_HUFF_VALID_MASK[slot] & (1u << sym))) return false;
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
