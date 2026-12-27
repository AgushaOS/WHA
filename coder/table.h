#pragma once
#include <cstdint>

struct WptHuffSlotDesc {
    int8_t  lo;
    int8_t  hi;
    uint8_t offset;
    uint8_t max_len;
};

static constexpr int WPT_COEFF_HUFF_SLOTS = 8;
static constexpr int WPT_COEFF_HUFF_BASELINE_SLOT = 0;

static constexpr WptHuffSlotDesc WPT_COEFF_HUFF_SLOT[WPT_COEFF_HUFF_SLOTS] = {
    {  -2,   2,  0, 4 },
    {  -7,   7,  5, 6 },
    {  -2,   2, 20, 3 },
    {  -2,   2, 25, 4 },
    { -15,  10, 30, 8 },
    {  -2,   2, 56, 3 },
    {  -3,   3, 61, 4 },
    {  -3,   2, 68, 5 },
};

static constexpr uint8_t WPT_COEFF_HUFF_CODE[74] = {
    0x04, 0x00, 0x01, 0x03, 0x05,
    0x28, 0x37, 0x1A, 0x09, 0x0C, 0x02, 0x0F, 0x00, 0x0E, 0x03, 0x0B, 0x08, 0x15, 0x36, 0x29,
    0x01, 0x01, 0x01, 0x00, 0x00,
    0x05, 0x03, 0x01, 0x00, 0x04,
    0xE5, 0x00, 0xEF, 0xE4, 0xFC, 0x73, 0xFE, 0x75, 0xFF, 0xFD, 0x00, 0xEE, 0x76,
    0x7D, 0x00, 0x1E, 0x02, 0x00, 0x06, 0x01, 0x05, 0x04, 0x03, 0x7C, 0x74, 0x38,
    0x00, 0x02, 0x01, 0x03, 0x01,
    0x04, 0x04, 0x00, 0x03, 0x05, 0x03, 0x05,
    0x1A, 0x1B, 0x07, 0x00, 0x02, 0x0C,
};

static constexpr uint8_t WPT_COEFF_HUFF_LEN[74] = {
    4, 2, 1, 3, 4,
    6, 6, 5, 4, 4, 3, 4, 2, 4, 3, 4, 4, 5, 6, 6,
    3, 2, 1, 0, 3,
    4, 3, 1, 2, 4,
    8, 0, 8, 8, 8, 7, 8, 7, 8, 8, 0, 8, 7,
    7, 0, 5, 4, 3, 3, 2, 3, 3, 4, 7, 7, 6,
    3, 3, 1, 3, 3,
    4, 3, 2, 2, 3, 3, 4,
    5, 5, 3, 1, 2, 4,
};

static inline uint8_t wpt_coeff_huff_len(int slot, int sym) {
    const WptHuffSlotDesc& d = WPT_COEFF_HUFF_SLOT[slot];
    if (sym < d.lo || sym > d.hi) return 0;
    return WPT_COEFF_HUFF_LEN[d.offset + (sym - d.lo)];
}
