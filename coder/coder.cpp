#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <chrono>
#include <unordered_map>
#include <cstring>
#include <array>
#include <tuple>
#include <memory>
#include <climits>
#include <sys/resource.h>
#define DR_WAV_IMPLEMENTATION
#include "dr_wav.h"
#include "wavelet.h"
#include "perc_prior.h"
#include "bit_alloc.h"
#include "joint_stereo.h"
#include "quantize.h"
#include "entropy_encoder.h"
#include "settings.h"
#include "pred_state.h"
#include "codec_utils.h"
#include "transient.h"
#include "energy_shape.h"
#include "sbr_encode.h"
#include "pow_filter.h"
#include "table.h"
#include "kidx_huff.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

float SBR_W0 = 1.0f;
float SBR_W1 = 9.0f;

struct IsHuffSym {
    uint16_t code;
    int8_t   sym;
    uint8_t  len;
};

static constexpr int IS_TBL_LO = -7;
static constexpr int IS_TBL_HI =  7;
static constexpr int IS_TBL_N  = 15;
static constexpr int IS_TBL_SLOTS = 8;

static constexpr uint8_t IS_TBL_OFF[IS_TBL_SLOTS + 1] = {
    0, 15, 22, 31, 39, 45, 53, 60, 67
};

static constexpr uint16_t IS_TBL_VALID_MASK[IS_TBL_SLOTS] = {
    0x7FFFu, 0x07F0u, 0x0FF8u, 0x0FF0u, 0x0FC0u, 0x09FCu, 0x03F8u, 0x07F0u
};

static constexpr IsHuffSym IS_TBL_SYMS[67] = {
    {0x681, -7, 11}, {0x683, -6, 11}, {0x0D1, -5,  8}, {0x035, -4,  6}, {0x00C, -3,  4},
    {0x003, -2,  3}, {0x000, -1,  2}, {0x002,  0,  2}, {0x007,  1,  3}, {0x002,  2,  3},
    {0x01B,  3,  5}, {0x069,  4,  7}, {0x1A1,  5,  9}, {0x680,  6, 11}, {0x682,  7, 11},
    {0x034, -3,  6}, {0x01B, -2,  5}, {0x007, -1,  3}, {0x000,  0,  1}, {0x002,  1,  2},
    {0x00C,  2,  4}, {0x035,  3,  6},
    {0x013, -4,  5}, {0x001, -3,  3}, {0x005, -2,  3}, {0x007, -1,  3}, {0x001,  0,  2},
    {0x006,  1,  3}, {0x000,  2,  3}, {0x008,  3,  4}, {0x012,  4,  5},
    {0x004, -3,  5}, {0x003, -2,  4}, {0x006, -1,  3}, {0x002,  0,  2}, {0x001,  1,  2},
    {0x007,  2,  3}, {0x000,  3,  3}, {0x005,  4,  5},
    {0x00D, -1,  4}, {0x000,  0,  2}, {0x001,  1,  2}, {0x002,  2,  2}, {0x007,  3,  3},
    {0x00C,  4,  4},
    {0x009, -5,  5}, {0x003, -4,  3}, {0x002, -3,  2}, {0x000, -2,  2}, {0x006, -1,  3},
    {0x007,  0,  3}, {0x005,  1,  4}, {0x008,  4,  5},
    {0x01C, -4,  5}, {0x006, -3,  3}, {0x000, -2,  2}, {0x001, -1,  2}, {0x002,  0,  2},
    {0x00F,  1,  4}, {0x01D,  2,  5},
    {0x000, -3,  4}, {0x001, -2,  3}, {0x005, -1,  3}, {0x003,  0,  2}, {0x001,  1,  2},
    {0x004,  2,  3}, {0x001,  3,  4},
};

static inline void is_tbl_write(BitWriterMSB& w, int table, int sym) {
    const int begin = IS_TBL_OFF[table];
    const int end   = IS_TBL_OFF[table + 1];
    for (int i = begin; i < end; ++i) {
        if (IS_TBL_SYMS[i].sym == sym) {
            w.write_bits_masked(IS_TBL_SYMS[i].code, IS_TBL_SYMS[i].len);
            return;
        }
    }
    throw std::runtime_error("IS Huffman: symbol not in table");
}

static int select_best_is_table(const std::vector<int>& syms, int& best_cost)
{
    uint16_t hist[IS_TBL_N] = {};
    uint16_t present = 0;
    for (int sym : syms) {
        const int idx = std::clamp(sym, IS_TBL_LO, IS_TBL_HI) - IS_TBL_LO;
        ++hist[idx];
        present |= static_cast<uint16_t>(1u << idx);
    }
    int best_table = 0;
    best_cost = INT_MAX;
    for (int t = 0; t < IS_TBL_SLOTS; ++t) {
        if ((present & ~IS_TBL_VALID_MASK[t]) != 0) continue;
        int cost = 0;
        const int begin = IS_TBL_OFF[t];
        const int end   = IS_TBL_OFF[t + 1];
        for (int i = begin; i < end; ++i) {
            const uint16_t cnt = hist[IS_TBL_SYMS[i].sym - IS_TBL_LO];
            if (cnt) cost += cnt * IS_TBL_SYMS[i].len;
        }
        if (cost < best_cost) { best_cost = cost; best_table = t; }
    }
    return best_table;
}

static constexpr uint8_t ACTIVE_HUFF_CODE[16] =
    { 0x01, 0x05, 0x1A, 0x1B, 0x08, 0x26, 0x27, 0x19, 0x07, 0x12, 0x18, 0x00, 0x05, 0x03, 0x04, 0x01 };

static constexpr uint8_t ACTIVE_HUFF_LEN[16] =
    { 1, 6, 7, 7, 7, 9, 9, 7, 5, 8, 7, 4, 5, 5, 5, 2 };

static constexpr uint8_t MODE_MS_HUFF_CODE[16] =
    { 0x01, 0x05, 0x00, 0x08, 0x01, 0x1D, 0x1C, 0x3E, 0x06, 0x4F, 0x12, 0x26, 0x1E, 0x4E, 0x7E, 0x7F };

static constexpr uint8_t MODE_MS_HUFF_LEN[16] =
    { 1, 4, 3, 5, 3, 6, 6, 7, 4, 8, 6, 7, 6, 8, 8, 8 };

static constexpr uint8_t HUFF_SMALL_LEN_TBL[5]  = { 4, 3, 1, 2, 4 };
static constexpr uint8_t HUFF_SMALL_CODE_TBL[5] = { 0x5u, 0x3u, 0x1u, 0x0u, 0x4u };

static constexpr uint8_t HUFF_LARGE_LEN_TBL[7]  = { 5, 3, 3, 1, 3, 4, 5 };
static constexpr uint8_t HUFF_LARGE_CODE_TBL[7] = {
    0x15u, 0x04u, 0x07u, 0x00u, 0x06u, 0x0Bu, 0x14u
};

static constexpr uint8_t WPT_HUFF_SLOT_MAP[8] = { 0, 1, 2, 4, 5, 6, 7, 8 };

static inline void write_huffman_small(BitWriterMSB& w, int32_t v) {
    int idx = v + 2;
    if ((unsigned)idx > 4u)
        throw std::runtime_error("WPT Huffman-small: value out of range");
    w.write_bits(HUFF_SMALL_CODE_TBL[idx], HUFF_SMALL_LEN_TBL[idx]);
}

static inline void write_huffman_small_batch4(BitWriterMSB& w,
                                              int32_t v0, int32_t v1,
                                              int32_t v2, int32_t v3)
{
    int i0 = v0 + 2, i1 = v1 + 2, i2 = v2 + 2, i3 = v3 + 2;
    if ((unsigned)i0 > 4u || (unsigned)i1 > 4u ||
        (unsigned)i2 > 4u || (unsigned)i3 > 4u)
        throw std::runtime_error("WPT Huffman-small: value out of range");

    int l0 = HUFF_SMALL_LEN_TBL[i0];
    int l1 = HUFF_SMALL_LEN_TBL[i1];
    int l2 = HUFF_SMALL_LEN_TBL[i2];
    int l3 = HUFF_SMALL_LEN_TBL[i3];

    uint32_t code = HUFF_SMALL_CODE_TBL[i0];
    code = (code << l1) | HUFF_SMALL_CODE_TBL[i1];
    code = (code << l2) | HUFF_SMALL_CODE_TBL[i2];
    code = (code << l3) | HUFF_SMALL_CODE_TBL[i3];
    w.write_bits(code, l0 + l1 + l2 + l3);
}

static inline void write_huffman_small_vec(BitWriterMSB& w,
                                           const std::vector<int32_t>& qv)
{
    const size_t n = qv.size();
    const int32_t* p = qv.data();
    auto st = w.begin_fast(n);
    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        const int i0 = p[j] + 2, i1 = p[j + 1] + 2, i2 = p[j + 2] + 2, i3 = p[j + 3] + 2;
        const int l0 = HUFF_SMALL_LEN_TBL[i0];
        const int l1 = HUFF_SMALL_LEN_TBL[i1];
        const int l2 = HUFF_SMALL_LEN_TBL[i2];
        const int l3 = HUFF_SMALL_LEN_TBL[i3];
        uint64_t code = HUFF_SMALL_CODE_TBL[i0];
        code = (code << l1) | HUFF_SMALL_CODE_TBL[i1];
        code = (code << l2) | HUFF_SMALL_CODE_TBL[i2];
        code = (code << l3) | HUFF_SMALL_CODE_TBL[i3];
        BitWriterMSB::fast_put(st, code, l0 + l1 + l2 + l3);
    }
    for (; j < n; ++j) {
        const int idx = p[j] + 2;
        BitWriterMSB::fast_put(st, HUFF_SMALL_CODE_TBL[idx], HUFF_SMALL_LEN_TBL[idx]);
    }
    w.end_fast(st);
}

static inline void write_huffman_large(BitWriterMSB& w, int32_t v) {
    int idx = v + 3;
    if ((unsigned)idx > 6u)
        throw std::runtime_error("WPT Huffman-large: value out of range");
    w.write_bits_masked(HUFF_LARGE_CODE_TBL[idx], HUFF_LARGE_LEN_TBL[idx]);
}

static inline void write_huffman_large_vec(BitWriterMSB& w,
                                           const std::vector<int32_t>& qv)
{
    const size_t n = qv.size();
    const int32_t* p = qv.data();
    auto st = w.begin_fast(n);
    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        const int i0 = p[j] + 3, i1 = p[j + 1] + 3, i2 = p[j + 2] + 3, i3 = p[j + 3] + 3;
        const int l0 = HUFF_LARGE_LEN_TBL[i0];
        const int l1 = HUFF_LARGE_LEN_TBL[i1];
        const int l2 = HUFF_LARGE_LEN_TBL[i2];
        const int l3 = HUFF_LARGE_LEN_TBL[i3];
        uint64_t code = HUFF_LARGE_CODE_TBL[i0];
        code = (code << l1) | HUFF_LARGE_CODE_TBL[i1];
        code = (code << l2) | HUFF_LARGE_CODE_TBL[i2];
        code = (code << l3) | HUFF_LARGE_CODE_TBL[i3];
        BitWriterMSB::fast_put(st, code, l0 + l1 + l2 + l3);
    }
    for (; j < n; ++j) {
        const int idx = p[j] + 3;
        BitWriterMSB::fast_put(st, HUFF_LARGE_CODE_TBL[idx], HUFF_LARGE_LEN_TBL[idx]);
    }
    w.end_fast(st);
}

static inline void write_wpt_huff(BitWriterMSB& w, int32_t sym, int slot) {
    const WptHuffSlotDesc& d = WPT_COEFF_HUFF_SLOT[slot];
    if (sym < d.lo || sym > d.hi)
        throw std::runtime_error("WPT Huffman: symbol out of range");
    const int idx = d.offset + ((int)sym - d.lo);
    const uint8_t len = WPT_COEFF_HUFF_LEN[idx];
    if (len == 0)
        throw std::runtime_error("WPT Huffman: symbol not in table");
    w.write_bits_masked(WPT_COEFF_HUFF_CODE[idx], len);
}

static inline void write_wpt_huff_vec(BitWriterMSB& w,
                                      const std::vector<int32_t>& qv, int slot)
{
    const size_t n = qv.size();
    const int32_t* p = qv.data();
    const WptHuffSlotDesc& d = WPT_COEFF_HUFF_SLOT[slot];
    const int lo = d.lo;
    const uint8_t* codes = WPT_COEFF_HUFF_CODE + d.offset;
    const uint8_t* lens  = WPT_COEFF_HUFF_LEN  + d.offset;
    auto st = w.begin_fast(n * 2);
    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        const int i0 = p[j] - lo;
        const int i1 = p[j + 1] - lo;
        const int i2 = p[j + 2] - lo;
        const int i3 = p[j + 3] - lo;
        const int l0 = lens[i0], l1 = lens[i1], l2 = lens[i2], l3 = lens[i3];
        uint64_t code = codes[i0];
        code = (code << l1) | codes[i1];
        code = (code << l2) | codes[i2];
        code = (code << l3) | codes[i3];
        BitWriterMSB::fast_put(st, code, l0 + l1 + l2 + l3);
    }
    for (; j < n; ++j) {
        const int idx = p[j] - lo;
        BitWriterMSB::fast_put(st, codes[idx], lens[idx]);
    }
    w.end_fast(st);
}

struct BandHuffTableMeta {
    uint32_t valid_mask = 0;
    uint8_t  mode = 0;
    uint8_t  len[26] = {};
};

struct BandHuffTables {
    BandHuffTableMeta tables[9]; 
    int count = 0;

    BandHuffTables() {
        auto add_table = [&](uint8_t mode, auto get_len) {
            BandHuffTableMeta m;
            m.mode = mode;
            for (int sym = -15; sym <= 10; ++sym) {
                uint8_t l = get_len(sym);
                m.len[sym + 15] = l;
                if (l > 0) m.valid_mask |= (1u << (sym + 15));
            }
            if (m.valid_mask != 0)
                tables[count++] = m;
        };
        add_table(0, [](int sym) -> uint8_t {
            return (sym >= -2 && sym <= 2) ? HUFF_SMALL_LEN_TBL[sym + 2] : 0;
        });
        add_table(1, [](int sym) -> uint8_t {
            return (sym >= -3 && sym <= 3) ? HUFF_LARGE_LEN_TBL[sym + 3] : 0;
        });
        for (int s = 0; s < 8; ++s) {
            int slot = WPT_HUFF_SLOT_MAP[s];
            if (slot < 0 || slot >= WPT_COEFF_HUFF_SLOTS) continue;
            add_table(static_cast<uint8_t>(2 + s), [slot](int sym) -> uint8_t {
                return wpt_coeff_huff_len(slot, sym);
            });
        }
    }
};

static const BandHuffTables g_band_huff_tables;

static inline uint8_t decide_band_fast(const std::vector<int32_t>& qvals, int& k_rice_out) {
    const size_t n = qvals.size();
    if (n == 0) {
        k_rice_out = 0;
        return 10;
    }
    const int32_t* p = qvals.data();
    int32_t min_q = p[0], max_q = p[0];
    uint64_t qsum[8] = {};
    size_t j = 0;
#ifdef WHA_AVX2
    if (n >= 8) {
        __m256i vmin = _mm256_set1_epi32(INT32_MAX);
        __m256i vmax = _mm256_set1_epi32(INT32_MIN);
        __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0;
        __m256i s4 = s0, s5 = s0, s6 = s0, s7 = s0;
        for (; j + 8 <= n; j += 8) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + j));
            vmin = _mm256_min_epi32(vmin, v);
            vmax = _mm256_max_epi32(vmax, v);
            const __m256i u = _mm256_xor_si256(_mm256_slli_epi32(v, 1), _mm256_srai_epi32(v, 31));
            s0 = _mm256_add_epi32(s0, u);
            s1 = _mm256_add_epi32(s1, _mm256_srli_epi32(u, 1));
            s2 = _mm256_add_epi32(s2, _mm256_srli_epi32(u, 2));
            s3 = _mm256_add_epi32(s3, _mm256_srli_epi32(u, 3));
            s4 = _mm256_add_epi32(s4, _mm256_srli_epi32(u, 4));
            s5 = _mm256_add_epi32(s5, _mm256_srli_epi32(u, 5));
            s6 = _mm256_add_epi32(s6, _mm256_srli_epi32(u, 6));
            s7 = _mm256_add_epi32(s7, _mm256_srli_epi32(u, 7));
        }
        auto hsum4 = [](__m256i a, __m256i b, __m256i c, __m256i d, uint64_t out[4]) {
            __m256i ab = _mm256_hadd_epi32(a, b);
            __m256i cd = _mm256_hadd_epi32(c, d);
            __m256i abcd = _mm256_hadd_epi32(ab, cd);
            __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(abcd), _mm256_extracti128_si256(abcd, 1));
            alignas(16) uint32_t t[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(t), sum128);
            out[0] = t[0]; out[1] = t[1]; out[2] = t[2]; out[3] = t[3];
        };
        hsum4(s0, s1, s2, s3, qsum);
        hsum4(s4, s5, s6, s7, qsum + 4);

        __m128i mn128 = _mm_min_epi32(_mm256_castsi256_si128(vmin), _mm256_extracti128_si256(vmin, 1));
        mn128 = _mm_min_epi32(mn128, _mm_shuffle_epi32(mn128, _MM_SHUFFLE(1, 0, 3, 2)));
        mn128 = _mm_min_epi32(mn128, _mm_shuffle_epi32(mn128, _MM_SHUFFLE(2, 3, 0, 1)));
        min_q = _mm_cvtsi128_si32(mn128);

        __m128i mx128 = _mm_max_epi32(_mm256_castsi256_si128(vmax), _mm256_extracti128_si256(vmax, 1));
        mx128 = _mm_max_epi32(mx128, _mm_shuffle_epi32(mx128, _MM_SHUFFLE(1, 0, 3, 2)));
        mx128 = _mm_max_epi32(mx128, _mm_shuffle_epi32(mx128, _MM_SHUFFLE(2, 3, 0, 1)));
        max_q = _mm_cvtsi128_si32(mx128);
    }
#endif
    for (; j < n; ++j) {
        const int32_t v = p[j];
        if (v < min_q) min_q = v;
        if (v > max_q) max_q = v;
        const uint32_t u = zigzag_encode(v);
        qsum[0] += u;
        qsum[1] += u >> 1;
        qsum[2] += u >> 2;
        qsum[3] += u >> 3;
        qsum[4] += u >> 4;
        qsum[5] += u >> 5;
        qsum[6] += u >> 6;
        qsum[7] += u >> 7;
    }

    int k_rice = 0;
    uint64_t best_rice = qsum[0] + n;
    for (int k = 1; k <= 7; ++k) {
        const uint64_t c = qsum[k] + n * static_cast<uint64_t>(1 + k);
        if (c < best_rice) {
            best_rice = c;
            k_rice = k;
        }
    }
    if (k_rice > 6) k_rice = 6;
    k_rice_out = k_rice;

    int best_bits = static_cast<int>(qsum[k_rice] + n * static_cast<uint64_t>(1 + k_rice));
    uint8_t best_mode = static_cast<uint8_t>(10 + k_rice);

    if (min_q < -15 || max_q > 10)
        return best_mode;

    if (min_q == 0 && max_q == 0)
        return best_mode;

    uint16_t hist[26] = {};
    for (size_t i = 0; i < n; ++i)
        ++hist[p[i] + 15];

    const int lo = min_q + 15;
    const int hi = max_q + 15;
    uint32_t present_mask = 0;
    for (int i = lo; i <= hi; ++i)
        if (hist[i]) present_mask |= (1u << i);

    for (int t = 0; t < g_band_huff_tables.count; ++t) {
        const auto& tbl = g_band_huff_tables.tables[t];
        if ((present_mask & ~tbl.valid_mask) != 0) continue;
        int bits = 0;
        for (int i = lo; i <= hi; ++i)
            bits += hist[i] * tbl.len[i];
        if (bits < best_bits) {
            best_bits = bits;
            best_mode = tbl.mode;
        }
    }
    return best_mode;
}

static inline void write_kidx_huff(BitWriterMSB& w, uint32_t sym, int slot) {
    uint16_t code = 0;
    uint8_t len = 0;
    if (!kidx_huff_lookup(slot, sym, code, len))
        throw std::runtime_error("kidx Huffman: symbol not in table");
    w.write_bits_masked(code, len);
}

static int select_best_kidx_slot_hist(const uint8_t hist[17], uint32_t present_mask, int& best_bits_out) {
    if (present_mask == 0) { best_bits_out = 0; return 0; }
    int best_slot = 0;
    int best_bits = INT_MAX;
    for (int s = 0; s < KIDX_COEFF_HUFF_SLOTS; ++s) {
        if ((present_mask & ~KIDX_HUFF_VALID_MASK[s]) != 0) continue;
        int bits = 0;
        const int begin = KIDX_HUFF_SLOT_OFF[s];
        const int end   = KIDX_HUFF_SLOT_OFF[s + 1];
        for (int i = begin; i < end; ++i) {
            const uint8_t cnt = hist[KIDX_COEFF_HUFF_SYMS[i].sym];
            if (cnt) bits += cnt * KIDX_COEFF_HUFF_SYMS[i].len;
        }
        if (bits < best_bits) { best_bits = bits; best_slot = s; }
    }
    best_bits_out = best_bits;
    return best_slot;
}

static int select_best_kidx_slot(const std::vector<uint32_t>& vals) {
    if (vals.empty()) return 0;
    uint8_t hist[17] = {};
    uint32_t present = 0;
    for (uint32_t v : vals) {
        if (v > 16u) return 0;
        ++hist[v];
        present |= (1u << v);
    }
    int best_bits = 0;
    return select_best_kidx_slot_hist(hist, present, best_bits);
}

struct CLIOptions {
    std::string input_file;
    std::string output_file;

    float    target_kbps   = SETTINGS.default_target_kbps;
    size_t   read_buffer   = 8192;
    int      is_base       = -1;
    float    sbr_w0        = 1.0f;
    float    sbr_w1        = 9.0f;
    bool     speed_mode    = false;

    int      block_mode    = 0;
    bool     enable_ms     = true;
    bool     enable_is     = true;
    bool     enable_sbr    = true;

    uint32_t max_blocks    = 0;
    bool     verbose       = false;
};

static void print_help_encoder()
{
    std::cout <<
R"(Usage: encoder <input.wav> [options]

Required:
  <input.wav>                  Path to input WAV file

Bitrate:
  --bitrate <kbps>             Target bitrate (default: 64, max: 452)

Block mode:
  --long-only                  Force 2048-sample long blocks (tonal / stable)
  --short-only                 Force 1024-sample short blocks (percussive)
  (default)                    Auto: short on detected transients

Stereo tools:
  --no-ms                      Disable mid/side for regular (low) bands
  --no-is                      Disable intensity stereo for high bands
  --no-sbr                     Disable SBR high-frequency continuation
  --sbr-weights <w0> <w1>      SBR spectral shape weights (default 1 9).
  --is-base <n>                -1 = adaptive (default), 0 = disabled, >0 = fixed

Preprocessing:
  --speed, --no-pow            Disable POW preprocessing (faster encode).

I/O:
  --read-buffer <samples>      I/O chunk size (default 8192)
  --output <path>              Output file (default <input>.wha)
  --max-blocks <n>             Stop after n blocks (debug)

Logging:
  --quiet, -q                  Suppress progress (Default)
  --verbose, -v                Verbose
  --help, -h                   Show this help
)";
}

static bool parse_encoder_args(int argc, char** argv, CLIOptions& o)
{
    if (argc < 2) return false;
    o.input_file = argv[1];
    if (o.input_file == "--help" || o.input_file == "-h") { print_help_encoder(); return false; }
    o.enable_ms = SETTINGS.enable_ms;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* what) -> bool {
            if (i + 1 >= argc) { std::cerr << "Option " << what << " requires a value\n"; return false; }
            return true;
        };
        if      (a == "--help" || a == "-h") { print_help_encoder(); return false; }
        else if (a == "--bitrate")    { if(!need("--bitrate")) return false; o.target_kbps = std::stof(argv[++i]); }
        else if (a == "--read-buffer"){ if(!need("--read-buffer")) return false; o.read_buffer = std::stoul(argv[++i]); if (o.read_buffer < 256) o.read_buffer = 256; }
        else if (a == "--is-base")    { if(!need("--is-base")) return false; o.is_base = std::stoi(argv[++i]); }
        else if (a == "--output")     { if(!need("--output")) return false; o.output_file = argv[++i]; }
        else if (a == "--max-blocks") { if(!need("--max-blocks")) return false; o.max_blocks = (uint32_t)std::stoul(argv[++i]); }
        else if (a == "--sbr-weights") {
            if (i + 2 >= argc) { std::cerr << "--sbr-weights needs 2 values\n"; return false; }
            o.sbr_w0 = std::stof(argv[++i]);
            o.sbr_w1 = std::stof(argv[++i]);
        }
        else if (a == "--speed" || a == "--no-pow") o.speed_mode = true;
        else if (a == "--long-only")   o.block_mode = 1;
        else if (a == "--short-only")  o.block_mode = 2;
        else if (a == "--no-ms")       o.enable_ms  = false;
        else if (a == "--no-is")       o.enable_is  = false;
        else if (a == "--no-sbr")      o.enable_sbr = false;
        else if (a == "--quiet" || a == "-q")   o.verbose = false;
        else if (a == "--verbose" || a == "-v") o.verbose = true;
        else { std::cerr << "Unknown option: " << a << "\n"; return false; }
    }

    if (o.output_file.empty()) {
        o.output_file = o.input_file;
        if (o.output_file.size() > 3) o.output_file.resize(o.output_file.size() - 3);
        o.output_file += "wha";
    }
    return true;
}

static int get_adaptive_is_max_base(float target_kbps, const EncoderSettings& s)
{
    int base_default = get_is_base_original(target_kbps);
    if (s.adaptive_is_base_override > 0)
        return std::clamp(s.adaptive_is_base_override, base_default, 16);
    if (s.adaptive_is_base_override == 0)
        return base_default;
    if (target_kbps < s.adaptive_is_kbps_min || target_kbps > s.adaptive_is_kbps_max)
        return base_default;

    float k0, k1; int b0, b1;
    if (target_kbps <= 64.0f)       { k0 = k1 = target_kbps; b0 = b1 = s.adaptive_is_base_at_64; }
    else if (target_kbps <= 96.0f)  { k0 = 64.0f;  k1 = 96.0f;  b0 = s.adaptive_is_base_at_64;  b1 = s.adaptive_is_base_at_96; }
    else if (target_kbps <= 128.0f) { k0 = 96.0f;  k1 = 128.0f; b0 = s.adaptive_is_base_at_96;  b1 = s.adaptive_is_base_at_128; }
    else if (target_kbps <= 160.0f) { k0 = 128.0f; k1 = 160.0f; b0 = s.adaptive_is_base_at_128; b1 = s.adaptive_is_base_at_160; }
    else                            { k0 = 160.0f; k1 = 660.0f; b0 = s.adaptive_is_base_at_160; b1 = s.adaptive_is_base_at_660; }

    float t = 0.0f;
    if (std::abs(k1 - k0) > 1e-6f) t = (target_kbps - k0) / (k1 - k0);
    t = std::clamp(t, 0.0f, 1.0f);
    int b = (int)std::lround((float)b0 + t * (float)(b1 - b0));
    b = std::max(b, base_default);
    return std::clamp(b, 0, 16);
}

struct EncoderBlockWorkspace {
    std::vector<std::vector<float>> left_coeffs;
    std::vector<std::vector<float>> right_coeffs;
    std::vector<std::vector<float>> ch0_bands;
    std::vector<std::vector<float>> ch1_bands;
    std::vector<int> coeff_counts;
    std::vector<uint8_t> mode_ms;
    std::vector<uint8_t> is_band;
    std::vector<std::array<float, 4>> is_r_vals;
    std::vector<std::array<bool, 4>> is_inv_flags;
    std::vector<uint8_t> is_use_segmented;
    std::vector<float> energy0, energy1;
    std::vector<float> priority0, priority1;
    std::vector<int> min_bits, max_bits;
    std::vector<int> bits0, bits1;
    std::vector<uint8_t> active0, active1;
    SBREncodeResult sbr;
    QuantResult qres0, qres1;
    std::vector<uint32_t> scale_pred0, scale_pred1;
    std::vector<uint32_t> full_scale0, full_scale1;
    std::vector<uint32_t> k_sub_vals0, k_sub_vals1;
    std::vector<int> k_rice0, k_rice1;
    std::vector<uint8_t> mode0, mode1;
    std::vector<int> is_indices;
    std::vector<int> coeff_syms;
    std::vector<int> sbr_indices;
    BitWriterMSB payload_writer;

    EncoderBlockWorkspace() : payload_writer(20480) {
        scale_pred0.reserve(32);
        scale_pred1.reserve(32);
        k_sub_vals0.reserve(32);
        k_sub_vals1.reserve(32);
        is_indices.reserve(32);
        coeff_syms.reserve(128);
        sbr_indices.reserve(32);
    }
};

struct StreamBlockWriter {
    std::ofstream file;
    std::vector<uint8_t> buf;
    static constexpr size_t BUF_LIMIT = 65536;
    uint32_t block_count = 0;
    uint32_t long_blocks = 0;
    uint32_t short_blocks = 0;
    size_t total_payload_bytes = 0;

    explicit StreamBlockWriter(const std::string& path)
        : file(path, std::ios::binary)
    {
        if (!file) throw std::runtime_error("Cannot create output file");
        buf.reserve(BUF_LIMIT + 16384 + 16);
    }

    void write_header(uint8_t coding_flags, float sbr_w0, float sbr_w1,
                      uint32_t sr, int num_channels, uint32_t block_cnt,
                      float target_kbps, uint32_t total_frames)
    {
        file.seekp(0, std::ios::beg);
        file.write("WHA1", 4);
        uint8_t version = 30;
        file.write((char*)&version, 1);
        file.write((char*)&coding_flags, 1);
        file.write((char*)&sbr_w0, 4);
        file.write((char*)&sbr_w1, 4);
        file.write((char*)&sr, 4);
        uint8_t ch = (uint8_t)num_channels;
        file.write((char*)&ch, 1);
        file.write((char*)&block_cnt, 4);
        file.write((char*)&target_kbps, 4);
        uint8_t block_format_version = 42;
        file.write((char*)&block_format_version, 1);
        file.write((char*)&total_frames, 4);
    }

    void write_block(const uint8_t* data, size_t len_bytes, bool is_long, bool is_full) {
        if (len_bytes >= 0x4000)
            throw std::runtime_error("Block exceeds 14-bit length limit");
        uint16_t hdr = (uint16_t)((uint16_t)len_bytes
                                | (is_long ? 0x0000 : 0x8000)
                                | (is_full ? 0x4000 : 0x0000));
        const size_t old_sz = buf.size();
        buf.resize(old_sz + 2 + len_bytes);
        std::memcpy(buf.data() + old_sz, &hdr, 2);
        if (len_bytes > 0)
            std::memcpy(buf.data() + old_sz + 2, data, len_bytes);
        if (buf.size() >= BUF_LIMIT) flush();

        ++block_count;
        if (is_long) ++long_blocks; else ++short_blocks;
        total_payload_bytes += len_bytes;
    }

    void flush() {
        if (!buf.empty()) {
            file.write((char*)buf.data(), buf.size());
            buf.clear();
        }
    }
};

struct StreamEncodeStats {
    uint32_t sr = 0;
    int      num_channels = 0;
    float    target_kbps = 0.0f;
    uint32_t total_frames_out = 0;
    uint32_t block_count = 0;
    uint32_t long_blocks = 0;
    uint32_t short_blocks = 0;
    size_t   total_file_bytes = 0;
    bool     speed_mode = false;
    uint8_t  coding_flags = 0;
};

size_t compress_block_adaptive_joint_into(
    const std::vector<float>& block,
    PWPT& wpt,
    int num_channels,
    int level,
    int target_bits_budget,
    float target_kbps,
    int sr,
    int block_size,
    bool enable_ms,
    bool enable_sbr,
    bool enable_is,
    bool block_is_full,
    uint32_t block_index,
    PredContext& pred_ctx,
    EncoderBlockWorkspace& ws,
    StreamBlockWriter& writer,
    bool is_long,
    bool header_is_full)
{
    const bool stereo = (num_channels == 2);
    auto& left_coeffs  = ws.left_coeffs;
    auto& right_coeffs = ws.right_coeffs;
    auto& coeff_counts = ws.coeff_counts;

    if (stereo) {
        wpt.wpt_stereo_into(block.data(), static_cast<size_t>(block_size), level,
                            left_coeffs, right_coeffs);
    } else {
        wpt.wpt_into(block.data(), static_cast<size_t>(block_size), level, left_coeffs);
    }
    const int band_count = static_cast<int>(left_coeffs.size());
    coeff_counts.resize(band_count);
    for (int i = 0; i < band_count; ++i)
        coeff_counts[i] = static_cast<int>(left_coeffs[i].size());

    int total_bands = 1 << level;
    ModeState& pred_state = (level == 5) ? pred_ctx.long_state : pred_ctx.short_state;
    pred_state.ensure(band_count);
    pred_state.begin_block(block_index);

    bool can_state_pred = false;
    if (pred_state.ready && block_index > pred_state.last_bi) {
        uint32_t age = block_index - pred_state.last_bi;
        if (age <= SAME_MODE_PRED_MAX_AGE) can_state_pred = true;
    }
    const bool can_cell_pred = pred_state.ready && block_index > pred_state.last_bi;

    bool use_is = (stereo && enable_is && target_kbps < 510.0f);
    auto& mode_ms = ws.mode_ms;
    auto& is_band = ws.is_band;
    auto& ch0_bands = ws.ch0_bands;
    auto& ch1_bands = ws.ch1_bands;
    mode_ms.assign(band_count, 0);
    is_band.assign(band_count, 0);
    ch0_bands.resize(band_count);
    ch1_bands.resize(band_count);

    int is_start_default = band_count;
    int is_start_max = band_count;
    auto& is_r_vals = ws.is_r_vals;
    auto& is_inv_flags = ws.is_inv_flags;
    auto& is_use_segmented = ws.is_use_segmented;
    is_r_vals.resize(band_count);
    is_inv_flags.resize(band_count);
    is_use_segmented.assign(band_count, 0);

    if (use_is) {
        is_start_default = get_is_start_band(target_kbps, total_bands);
        if (is_start_default >= band_count) use_is = false;
    }

    bool adaptive_is = false;
    if (use_is) {
        bool in_range = (target_kbps >= SETTINGS.adaptive_is_kbps_min &&
                         target_kbps <= SETTINGS.adaptive_is_kbps_max);
        bool allow_adaptive = SETTINGS.enable_adaptive_is &&
                              (SETTINGS.adaptive_is_base_override != 0) &&
                              (in_range || SETTINGS.adaptive_is_base_override > 0);
        if (allow_adaptive) {
            int base_max = get_adaptive_is_max_base(target_kbps, SETTINGS);
            is_start_max = get_is_start_from_base(base_max, total_bands);
            if (is_start_max < is_start_default) is_start_max = is_start_default;
            if (is_start_max > band_count) is_start_max = band_count;
            adaptive_is = true;
        }
    }

    int is_seg_threshold = get_is_segmented_threshold(target_kbps, total_bands);

    if (stereo) {
        int low_end = use_is ? is_start_default : band_count;
        for (int i = 0; i < low_end; ++i) {
            auto& lb = left_coeffs[i];
            auto& rb = right_coeffs[i];
            int n = (int)lb.size();
            if (n == 0) { ch0_bands[i].clear(); ch1_bands[i].clear(); continue; }
            float El = 0, Er = 0, cross = 0;
            const float* lp = lb.data();
            const float* rp = rb.data();
            for (int j = 0; j < n; ++j) {
                const float l = lp[j], r = rp[j];
                El += l * l; Er += r * r; cross += l * r;
            }
            float Em = (El + Er + 2.0f*cross) * 0.25f;
            float Es = (El + Er - 2.0f*cross) * 0.25f;
            if (use_mid_side(El, Er, Em, Es, enable_ms, target_kbps)) {
                mode_ms[i] = 1;
                ch0_bands[i].resize(n); ch1_bands[i].resize(n);
                float* m = ch0_bands[i].data();
                float* s = ch1_bands[i].data();
                for (int j = 0; j < n; ++j) {
                    m[j] = (lp[j] + rp[j]) * 0.5f;
                    s[j] = (lp[j] - rp[j]) * 0.5f;
                }
            } else {
                mode_ms[i] = 0;
                std::swap(ch0_bands[i], lb);
                std::swap(ch1_bands[i], rb);
            }
        }

        if (use_is) {
            for (int i = is_start_default; i < band_count; ++i) {
                bool force_is = !adaptive_is || (i >= is_start_max);
                bool use_segmented = false;
                const bool choose_is = analyze_is_band(
                    left_coeffs[i], right_coeffs[i], force_is, enable_ms, target_kbps,
                    SETTINGS.is_strong_ratio_threshold,
                    SETTINGS.is_equal_ratio_threshold,
                    SETTINGS.is_equal_ratio_threshold_low_bitrate,
                    i, band_count, total_bands, is_seg_threshold,
                    ch0_bands[i], is_r_vals[i], is_inv_flags[i], use_segmented);
                if (choose_is) {
                    is_band[i] = 1; mode_ms[i] = 0;
                    is_use_segmented[i] = use_segmented ? 1 : 0;
                } else {
                    is_band[i] = 0; mode_ms[i] = 1;
                    int n = (int)left_coeffs[i].size();
                    ch0_bands[i].resize(n); ch1_bands[i].resize(n);
                    const float* lp = left_coeffs[i].data();
                    const float* rp = right_coeffs[i].data();
                    float* m = ch0_bands[i].data();
                    float* s = ch1_bands[i].data();
                    for (int j = 0; j < n; ++j) {
                        m[j] = (lp[j] + rp[j]) * 0.5f;
                        s[j] = (lp[j] - rp[j]) * 0.5f;
                    }
                }
            }
        }
    } else {
        for (int i = 0; i < band_count; ++i) {
            std::swap(ch0_bands[i], left_coeffs[i]);
            ch1_bands[i].clear();
        }
    }

    auto& energy0 = ws.energy0;
    auto& energy1 = ws.energy1;
    compute_band_energy_into(ch0_bands, ch1_bands, is_band, stereo, band_count, energy0, energy1);

    apply_base_pow(energy0, energy1, band_count, target_kbps, num_channels);
    bool has_transient = detect_strong_transient(
        energy0, energy1, band_count, stereo, SETTINGS.transient_ratio_threshold);
    apply_adaptive_pow(energy0, energy1, band_count, stereo, target_kbps, has_transient);
    apply_narrowband_correction(energy0, energy1, band_count, stereo);
    apply_highfreq_attenuation(energy0, energy1, band_count, target_kbps, num_channels, has_transient);

    static std::vector<std::vector<float>> prev_ch0, prev_ch1;
    static thread_local std::vector<const std::vector<float>*> ch0_views, ch1_views;
    ch0_views.resize(band_count); ch1_views.resize(band_count);
    if (stereo) {
        for (int i = 0; i < band_count; ++i) {
            ch0_views[i] = &ch0_bands[i];
            ch1_views[i] = is_band[i] ? &ch0_bands[i] : &ch1_bands[i];
        }
    } else {
        for (int i = 0; i < band_count; ++i) ch0_views[i] = &ch0_bands[i];
    }

    auto& priority0 = ws.priority0;
    auto& priority1 = ws.priority1;
    if (stereo) {
        compute_channel_priority_into(ch0_views, prev_ch0, coeff_counts, target_kbps, sr, level, false, num_channels, priority0);
        compute_channel_priority_into(ch1_views, prev_ch1, coeff_counts, target_kbps, sr, level, true,  num_channels, priority1);
    } else {
        compute_channel_priority_into(ch0_views, prev_ch0, coeff_counts, target_kbps, sr, level, false, num_channels, priority0);
        priority1.assign(band_count, 0.0f);
    }

    auto& min_bits = ws.min_bits;
    auto& max_bits = ws.max_bits;
    min_bits.assign(band_count, 0);
    max_bits.assign(band_count, 10);
    if (use_is) {
        for (int i = 0; i < band_count; ++i) {
            if (is_band[i]) { min_bits[i] = 0; priority1[i] = 0.0f; energy1[i] = 0.0f; }
        }
    }

    int header_bytes_est = 3;
    int payload_budget = target_bits_budget - header_bytes_est * 8;
    if (payload_budget < 0) payload_budget = target_bits_budget / 2;
    int reservoir_max = (int)(payload_budget * SETTINGS.reservoir_max_factor);

    auto& bits0 = ws.bits0;
    auto& bits1 = ws.bits1;
    int alloc_used_bits = 0, alloc_new_res = 0;
    allocate_bits_dual_into(
        priority0, priority1, coeff_counts, payload_budget,
        min_bits, max_bits, energy0, energy1, 0, reservoir_max,
        target_kbps, num_channels == 2,
        bits0, bits1, alloc_used_bits, alloc_new_res);

    float total_energy = 0.0f;
    for (int i = 0; i < band_count; ++i) {
        total_energy += energy0[i];
        if (stereo) total_energy += energy1[i];
    }
    bool is_low_bitrate = (target_kbps <= 80.0f);
    float silence_threshold = is_low_bitrate ? 1e-6f : 1e-7f;
    bool is_silent_block = (total_energy < silence_threshold);

    auto& active0 = ws.active0;
    auto& active1 = ws.active1;
    active0.resize(band_count);
    active1.resize(band_count);
    for (int i = 0; i < band_count; ++i) {
        if (stereo && is_band[i]) bits1[i] = 0;
        if (is_silent_block) { active0[i] = 0; active1[i] = 0; }
        else {
            active0[i] = (bits0[i] > 0) ? 1 : 0;
            if (stereo) active1[i] = (!is_band[i] && bits1[i] > 0) ? 1 : 0;
            else        active1[i] = 0;
        }
        if (!active0[i]) bits0[i] = 0;
        if (!active1[i]) bits1[i] = 0;
    }

    int sbr_end = (enable_sbr && block_is_full) ? (16 * band_count / 16) : 0;

    auto& sbr = ws.sbr;
    sbr_analyze_into(ch0_bands, active0, sbr_end, band_count, SBR_W0, SBR_W1, sbr);

    auto& qres0 = ws.qres0;
    auto& qres1 = ws.qres1;
    quantize_single_channel_into(ch0_bands, bits0, target_kbps, num_channels, qres0);
    if (stereo) {
        quantize_single_channel_into(ch1_bands, bits1, target_kbps, num_channels, qres1);
    }

    auto& full_scale0 = ws.full_scale0;
    auto& full_scale1 = ws.full_scale1;
    full_scale0.assign(band_count, 0);
    full_scale1.assign(band_count, 0);
    int active_count0 = 0, active_count1 = 0;
    for (int i = 0; i < band_count; ++i) {
        if (active0[i]) {
            ++active_count0;
            int sb = get_scale_bits(i);
            float step = scale_and_bits_to_step(qres0.scales[i], bits0[i]);
            full_scale0[i] = get_scale_idx(step, sb);
        }
        if (stereo && active1[i]) {
            ++active_count1;
            int sb = get_scale_bits(i);
            float step = scale_and_bits_to_step(qres1.scales[i], bits1[i]);
            full_scale1[i] = get_scale_idx(step, sb);
        }
    }

    auto& payload_writer = ws.payload_writer;
    payload_writer.reset(20480);

    const auto write_mask = [&](size_t source_count, const auto& is_included,
                                const auto& get_value,
                                const auto& get_previous,
                                const uint8_t* codes,
                                const uint8_t* lengths,
                                bool prediction_available) {
        size_t inc_count = 0;
        bool all_zero = true;
        bool all_same = prediction_available;
        for (size_t idx = 0; idx < source_count; ++idx) {
            if (!is_included(idx)) continue;
            ++inc_count;
            const bool v = get_value(idx);
            if (v) all_zero = false;
            if (prediction_available && v != get_previous(idx)) all_same = false;
        }
        if (inc_count == 0) return;

        const auto visit_nibbles = [&](const auto& get_bit, const auto& visit) {
            int nibble = 0;
            int nibble_bits = 0;
            for (size_t idx = 0; idx < source_count; ++idx) {
                if (!is_included(idx))
                    continue;
                nibble = (nibble << 1) | static_cast<int>(get_bit(idx));
                if (++nibble_bits == 4) {
                    visit(nibble);
                    nibble = 0;
                    nibble_bits = 0;
                }
            }
            if (nibble_bits != 0)
                visit(nibble << (4 - nibble_bits));
        };

        if (prediction_available) {
            if (all_same) {
                payload_writer.write_bits_masked(1u, 1);
                return;
            }
            payload_writer.write_bits_masked(0u, 1);
            size_t raw_cost = 0, predicted_cost = 0;
            visit_nibbles(get_value,
                          [&](int nibble) { raw_cost += lengths[nibble]; });
            visit_nibbles(
                [&](size_t idx) { return get_value(idx) ^ get_previous(idx); },
                [&](int nibble) { predicted_cost += lengths[nibble]; });
            const bool use_xor = (predicted_cost < raw_cost);
            payload_writer.write_bits_masked(use_xor ? 1u : 0u, 1);
            visit_nibbles(
                [&](size_t idx) { return get_value(idx) ^ (use_xor && get_previous(idx)); },
                [&](int nibble) { payload_writer.write_bits_masked(codes[nibble], lengths[nibble]); });
        } else {
            if (all_zero) {
                payload_writer.write_bits_masked(1u, 1);
                return;
            }
            payload_writer.write_bits_masked(0u, 1);
            visit_nibbles(
                get_value,
                [&](int nibble) { payload_writer.write_bits_masked(codes[nibble], lengths[nibble]); });
        }
    };

    const auto include_all_bands = [](size_t) { return true; };
    write_mask(mode_ms.size(), include_all_bands,
               [&](size_t i) { return mode_ms[i] != 0; },
               [&](size_t i) { return pred_state.prev_mode_ms[i] != 0; },
               MODE_MS_HUFF_CODE, MODE_MS_HUFF_LEN, can_state_pred);
    write_mask(active0.size(), include_all_bands,
               [&](size_t i) { return active0[i] != 0; },
               [&](size_t i) { return pred_state.prev_active0[i] != 0; },
               ACTIVE_HUFF_CODE, ACTIVE_HUFF_LEN, can_state_pred);

    if (stereo) {
        int is_start = use_is ? get_is_start_band(target_kbps, total_bands) : band_count;
        const auto is_excluded = [&](int band) {
            return use_is && band >= is_start && !mode_ms[band];
        };
        write_mask(static_cast<size_t>(band_count),
                   [&](size_t band) { return !is_excluded(static_cast<int>(band)); },
                   [&](size_t band) { return active1[band] != 0; },
                   [&](size_t band) {
                       return band < pred_state.prev_active1.size() &&
                              pred_state.prev_active1[band] != 0;
                   },
                   ACTIVE_HUFF_CODE, ACTIVE_HUFF_LEN, can_state_pred);
    }

    int k_scale0 = pred_state.prev_scale_k0;
    int k_scale1 = pred_state.prev_scale_k1;
    bool k_scale0_coded = false, k_scale1_coded = false;

    const auto write_scales_channel = [&](const std::vector<uint8_t>& active,
                                          const std::vector<uint32_t>& full_scale,
                                          int active_count,
                                          int ch,
                                          int& k_out,
                                          bool& k_coded_out) {
        if (active_count == 0) return;

        uint32_t m0[64], m1[64], m2[64];
        std::vector<uint32_t> m0_h, m1_h, m2_h;
        uint32_t* p0 = m0; uint32_t* p1 = m1; uint32_t* p2 = m2;
        if (active_count > 64) {
            m0_h.resize(active_count); m1_h.resize(active_count); m2_h.resize(active_count);
            p0 = m0_h.data(); p1 = m1_h.data(); p2 = m2_h.data();
        }
        const auto& prev_sc = ch ? pred_state.prev_scale1 : pred_state.prev_scale0;
        bool m0_all_zero = true;
        int pos = 0;
        uint32_t prev_f = 0;
        int32_t prev_dt = 0;
        for (int i = 0; i < band_count; ++i) {
            if (!active[i]) continue;
            const uint32_t idx = full_scale[i];
            const bool hp = pred_state.has_scale(ch, i);
            const int32_t dt = hp ? ((int32_t)idx - (int32_t)prev_sc[i])
                                  : (pos == 0 ? (int32_t)idx : ((int32_t)idx - (int32_t)prev_f));
            const uint32_t v0 = (!hp && pos == 0) ? idx : zigzag_encode(dt);
            p0[pos] = v0;
            if (v0 != 0) m0_all_zero = false;

            p1[pos] = (pos == 0)
                ? (hp ? zigzag_encode((int32_t)idx - (int32_t)prev_sc[i]) : idx)
                : zigzag_encode((int32_t)idx - (int32_t)prev_f);

            if (pos == 0) {
                p2[pos] = hp ? zigzag_encode(dt) : idx;
                prev_dt = hp ? dt : 0;
            } else {
                if (hp) {
                    p2[pos] = zigzag_encode(dt - prev_dt);
                    prev_dt = dt;
                } else {
                    p2[pos] = zigzag_encode((int32_t)idx - (int32_t)prev_f);
                }
            }
            prev_f = idx;
            ++pos;
        }

        if (m0_all_zero) {
            payload_writer.write_bits_masked(1u, 1);
            return;
        }
        payload_writer.write_bits_masked(0u, 1);

        const bool has_prev_k = ch ? pred_state.prev_scale_k1_valid : pred_state.prev_scale_k0_valid;
        const int prev_k = ch ? pred_state.prev_scale_k1 : pred_state.prev_scale_k0;

        auto best_k_cost = [&](const uint32_t* arr, int& bk) -> size_t {
            size_t qsum[8] = {};
            for (int i = 0; i < active_count; ++i) {
                const uint32_t v = arr[i];
                qsum[0] += v;      qsum[1] += v >> 1; qsum[2] += v >> 2; qsum[3] += v >> 3;
                qsum[4] += v >> 4; qsum[5] += v >> 5; qsum[6] += v >> 6; qsum[7] += v >> 7;
            }
            bk = 0;
            size_t best_c = SIZE_MAX;
            for (int k = 0; k <= 7; ++k) {
                const size_t kh = has_prev_k ? (k == prev_k ? 1u : 4u) : 3u;
                const size_t c = kh + qsum[k] + static_cast<size_t>(active_count) * static_cast<size_t>(1 + k);
                if (c < best_c) { best_c = c; bk = k; }
            }
            return best_c;
        };

        int k0 = 0, k1 = 0, k2 = 0;
        const size_t c0 = best_k_cost(p0, k0);
        int sc_mode = 0;
        int best_k = k0;
        const uint32_t* chosen = p0;

        if (active_count > 1) {
            const size_t c1 = best_k_cost(p1, k1);
            const size_t c2 = best_k_cost(p2, k2);
            size_t best_c = c0 + 1;
            if (c1 + 2 < best_c) { best_c = c1 + 2; sc_mode = 1; best_k = k1; chosen = p1; }
            if (c2 + 2 < best_c) { best_c = c2 + 2; sc_mode = 2; best_k = k2; chosen = p2; }

            if (sc_mode == 0)
                payload_writer.write_bits_masked(0u, 1);
            else
                payload_writer.write_bits_masked(sc_mode == 1 ? 2u : 3u, 2);
        }

        if (has_prev_k) {
            if (best_k == prev_k) {
                payload_writer.write_bits_masked(1u, 1);
            } else {
                payload_writer.write_bits_masked(static_cast<uint32_t>(best_k), 4);
            }
        } else {
            payload_writer.write_bits_masked(static_cast<uint32_t>(best_k), 3);
        }

        for (int i = 0; i < active_count; ++i)
            payload_writer.write_rice_sym(chosen[i], best_k);

        k_out = best_k;
        k_coded_out = true;
    };

    write_scales_channel(active0, full_scale0, active_count0, 0, k_scale0, k_scale0_coded);
    if (stereo)
        write_scales_channel(active1, full_scale1, active_count1, 1, k_scale1, k_scale1_coded);

    auto& k_sub_vals0 = ws.k_sub_vals0;
    auto& k_sub_vals1 = ws.k_sub_vals1;
    auto& k_rice0 = ws.k_rice0;
    auto& k_rice1 = ws.k_rice1;
    auto& mode0 = ws.mode0;
    auto& mode1 = ws.mode1;
    k_sub_vals0.clear();
    k_sub_vals1.clear();
    k_rice0.assign(band_count, 0);
    k_rice1.assign(band_count, 0);
    mode0.assign(band_count, 0);
    mode1.assign(band_count, 0);

    for (int i = 0; i < band_count; ++i) {
        if (active0[i]) {
            int k_rice = 0;
            uint8_t mode = decide_band_fast(qres0.quantized_per_level[i], k_rice);
            k_rice0[i] = k_rice;
            mode0[i]   = mode;
            k_sub_vals0.push_back((uint32_t)mode);
        }
        if (stereo && active1[i]) {
            int k_rice = 0;
            uint8_t mode = decide_band_fast(qres1.quantized_per_level[i], k_rice);
            k_rice1[i] = k_rice;
            mode1[i]   = mode;
            k_sub_vals1.push_back((uint32_t)mode);
        }
    }

    const auto kidx_list_cost = [&](const uint8_t hist[17], uint32_t present, size_t n,
                                    int& slot_out, bool& packed4_out) -> size_t {
        int huff_bits = 0;
        const int slot = select_best_kidx_slot_hist(hist, present, huff_bits);
        const size_t slot_cost = (slot == 0 ? 4u : 3u) + static_cast<size_t>(huff_bits);
        const bool can_pack4 = (present & (1u << 9)) == 0;
        const size_t pack4_cost = 4u + 4u * n;
        if (can_pack4 && pack4_cost < slot_cost) {
            slot_out = 0;
            packed4_out = true;
            return pack4_cost;
        }
        slot_out = slot;
        packed4_out = false;
        return slot_cost;
    };

    const auto write_kidx_list = [&](const uint32_t* vals, size_t n, int slot, bool packed4) {
        if (slot == 0) {
            payload_writer.write_bits_masked(packed4 ? 1u : 0u, 4);
            if (packed4) {
                for (size_t i = 0; i < n; ++i) {
                    const uint32_t v = vals[i];
                    const uint32_t c = (v > 9u) ? (v - 1u) : v;
                    payload_writer.write_bits_masked(c, 4);
                }
            } else {
                for (size_t i = 0; i < n; ++i)
                    write_kidx_huff(payload_writer, vals[i], 0);
            }
        } else {
            payload_writer.write_bits_masked(static_cast<uint32_t>(slot), 3);
            for (size_t i = 0; i < n; ++i)
                write_kidx_huff(payload_writer, vals[i], slot);
        }
    };

    const auto write_k_sub_modes = [&](const std::vector<uint32_t>& values,
                                       const auto& is_active,
                                       const std::vector<uint8_t>& previous_valid,
                                       const std::vector<uint8_t>& previous_modes) {
        if (values.empty()) return;

        uint8_t raw_hist[17] = {};
        uint32_t raw_present = 0;
        for (uint32_t value : values) {
            if (value <= 16u) {
                ++raw_hist[value];
                raw_present |= (1u << value);
            }
        }
        int raw_slot = 0;
        bool raw_pack4 = false;
        const size_t raw_list_cost = kidx_list_cost(raw_hist, raw_present, values.size(), raw_slot, raw_pack4);

        uint8_t chg_hist[17] = {};
        uint32_t chg_present = 0;
        uint32_t chg_vals_buf[64];
        std::vector<uint32_t> chg_vals_heap;
        uint32_t* chg_vals = chg_vals_buf;
        if (values.size() > 64) {
            chg_vals_heap.resize(values.size());
            chg_vals = chg_vals_heap.data();
        }
        size_t valid_count = 0;
        size_t changed_count = 0;
        size_t value_idx = 0;
        for (int band = 0; band < band_count; ++band) {
            if (!is_active(band))
                continue;
            const uint32_t value = values[value_idx++];
            const bool has_prev = can_cell_pred &&
                band < (int)previous_valid.size() && previous_valid[band] &&
                band < (int)previous_modes.size();
            if (has_prev) {
                ++valid_count;
                if (previous_modes[band] == value)
                    continue;
            }
            chg_vals[changed_count++] = value;
            if (value <= 16u) {
                ++chg_hist[value];
                chg_present |= (1u << value);
            }
        }

        if (!can_cell_pred || valid_count == 0) {
            write_kidx_list(values.data(), values.size(), raw_slot, raw_pack4);
            return;
        }

        int chg_slot = 0;
        bool chg_pack4 = false;
        const size_t chg_list_cost = changed_count > 0
            ? kidx_list_cost(chg_hist, chg_present, changed_count, chg_slot, chg_pack4)
            : 0;

        const size_t predicted_cost = 1 + valid_count + chg_list_cost;
        const size_t unpredicted_cost = 1 + raw_list_cost;
        const bool use_prediction = (predicted_cost < unpredicted_cost);
        payload_writer.write_bits_masked(use_prediction ? 1u : 0u, 1);
        if (!use_prediction) {
            write_kidx_list(values.data(), values.size(), raw_slot, raw_pack4);
            return;
        }

        value_idx = 0;
        for (int band = 0; band < band_count; ++band) {
            if (!is_active(band))
                continue;
            const uint32_t value = values[value_idx++];
            const bool has_prev = band < (int)previous_valid.size() &&
                previous_valid[band] && band < (int)previous_modes.size();
            if (has_prev) {
                const bool same = (previous_modes[band] == value);
                payload_writer.write_bits_masked(same ? 0u : 1u, 1);
            }
        }
        if (changed_count > 0)
            write_kidx_list(chg_vals, changed_count, chg_slot, chg_pack4);
    };

    write_k_sub_modes(k_sub_vals0, [&](int i) { return active0[i]; },
                      pred_state.k_valid0, pred_state.prev_k_sub0);
    if (stereo)
        write_k_sub_modes(k_sub_vals1, [&](int i) { return active1[i]; },
                          pred_state.k_valid1, pred_state.prev_k_sub1);

    for (int i = 0; i < band_count; ++i) {
        if (!active0[i]) continue;
        uint8_t m = mode0[i];
        if (m == 0) {
            write_huffman_small_vec(payload_writer, qres0.quantized_per_level[i]);
        } else if (m == 1) {
            write_huffman_large_vec(payload_writer, qres0.quantized_per_level[i]);
        } else if (m < 10) {
            int slot = WPT_HUFF_SLOT_MAP[m - 2];
            write_wpt_huff_vec(payload_writer, qres0.quantized_per_level[i], slot);
        } else {
            rice_encode_signed(payload_writer,
                               qres0.quantized_per_level[i].data(),
                               qres0.quantized_per_level[i].size(),
                               k_rice0[i]);
        }
    }
    if (stereo) {
        for (int i = 0; i < band_count; ++i) {
            if (!active1[i]) continue;
            uint8_t m = mode1[i];
            if (m == 0) {
                write_huffman_small_vec(payload_writer, qres1.quantized_per_level[i]);
            } else if (m == 1) {
                write_huffman_large_vec(payload_writer, qres1.quantized_per_level[i]);
            } else if (m < 10) {
                int slot = WPT_HUFF_SLOT_MAP[m - 2];
                write_wpt_huff_vec(payload_writer, qres1.quantized_per_level[i], slot);
            } else {
                rice_encode_signed(payload_writer,
                                   qres1.quantized_per_level[i].data(),
                                   qres1.quantized_per_level[i].size(),
                                   k_rice1[i]);
            }
        }
    }

    if (use_is) {
        auto& is_indices = ws.is_indices;
        is_indices.clear();
        for (int i = 0; i < band_count; ++i) if (is_band[i]) is_indices.push_back(i);
        if (!is_indices.empty()) {
            uint8_t raw_inv_buf[128], xor_inv_buf[128], inv_inv_buf[128];
            std::vector<uint8_t> raw_inv_h, xor_inv_h, inv_inv_h;
            size_t total_inv_bits = 0;
            for (int i : is_indices) total_inv_bits += (i < is_seg_threshold) ? 4u : 1u;
            uint8_t* raw_inv = raw_inv_buf;
            uint8_t* xor_inv = xor_inv_buf;
            uint8_t* inv_inv = inv_inv_buf;
            if (total_inv_bits > 128) {
                raw_inv_h.resize(total_inv_bits);
                xor_inv_h.resize(total_inv_bits);
                inv_inv_h.resize(total_inv_bits);
                raw_inv = raw_inv_h.data();
                xor_inv = xor_inv_h.data();
                inv_inv = inv_inv_h.data();
            }
            bool raw_all0 = true, xor_all0 = true;
            size_t pos_inv = 0;
            for (int i : is_indices) {
                const int sc = (i < is_seg_threshold) ? 4 : 1;
                const bool hp = can_cell_pred && i < (int)pred_state.prev_is_valid.size() &&
                                pred_state.prev_is_valid[i];
                for (int s = 0; s < sc; ++s) {
                    const uint8_t b = is_inv_flags[i][s] ? 1 : 0;
                    const uint8_t p = hp ? pred_state.prev_is_inv[i][s] : 0;
                    raw_inv[pos_inv] = b;
                    inv_inv[pos_inv] = b ^ 1;
                    xor_inv[pos_inv] = b ^ p;
                    if (b) raw_all0 = false;
                    if (b ^ p) xor_all0 = false;
                    ++pos_inv;
                }
            }
            const bool default_all0 = can_cell_pred ? xor_all0 : raw_all0;
            if (default_all0) {
                payload_writer.write_bits_masked(1u, 1);
            } else {
                auto cost_nibble_huff = [&](const uint8_t* bits) -> size_t {
                    size_t cost = 0;
                    int nb = 0, nbb = 0;
                    for (size_t k = 0; k < total_inv_bits; ++k) {
                        nb = (nb << 1) | bits[k];
                        if (++nbb == 4) { cost += IS_INV_HUFF_LEN[nb]; nb = 0; nbb = 0; }
                    }
                    if (nbb) cost += IS_INV_HUFF_LEN[nb << (4 - nbb)];
                    return cost;
                };
                auto write_nibble_huff = [&](const uint8_t* bits) {
                    int nb = 0, nbb = 0;
                    for (size_t k = 0; k < total_inv_bits; ++k) {
                        nb = (nb << 1) | bits[k];
                        if (++nbb == 4) {
                            payload_writer.write_bits_masked(IS_INV_HUFF_CODE[nb], IS_INV_HUFF_LEN[nb]);
                            nb = 0; nbb = 0;
                        }
                    }
                    if (nbb) {
                        nb <<= (4 - nbb);
                        payload_writer.write_bits_masked(IS_INV_HUFF_CODE[nb], IS_INV_HUFF_LEN[nb]);
                    }
                };
                const size_t c_xor = can_cell_pred ? cost_nibble_huff(xor_inv) : SIZE_MAX;
                const size_t c_raw = cost_nibble_huff(raw_inv);
                const size_t c_inv = cost_nibble_huff(inv_inv);
                int inv_mode = 3;
                size_t best_ic = total_inv_bits;
                if (c_raw < best_ic) { best_ic = c_raw; inv_mode = 1; }
                if (c_inv < best_ic) { best_ic = c_inv; inv_mode = 2; }
                if (c_xor < best_ic) { best_ic = c_xor; inv_mode = 0; }
                payload_writer.write_bits_masked(static_cast<uint32_t>(inv_mode), 3);
                if (inv_mode == 0) write_nibble_huff(xor_inv);
                else if (inv_mode == 1) write_nibble_huff(raw_inv);
                else if (inv_mode == 2) write_nibble_huff(inv_inv);
                else {
                    for (size_t k = 0; k < total_inv_bits; ++k)
                        payload_writer.write_bits_masked(raw_inv[k], 1);
                }
            }

            auto& coeff_syms = ws.coeff_syms;
            coeff_syms.clear();
            for (int i : is_indices) {
                int bits = get_r_bits(i);
                if (is_use_segmented[i]) {
                    for (int s = 0; s < 4; ++s) {
                        int sym = quantize_r_centered(is_r_vals[i][s], bits);
                        coeff_syms.push_back(std::clamp(sym, IS_TBL_LO, IS_TBL_HI));
                    }
                } else {
                    int sym = quantize_r_centered(is_r_vals[i][0], bits);
                    coeff_syms.push_back(std::clamp(sym, IS_TBL_LO, IS_TBL_HI));
                }
            }
            const size_t n_coeffs = coeff_syms.size();
            int table_cost = 0;
            int best_table = select_best_is_table(coeff_syms, table_cost);

            auto write_isr_k = [&](int k) {
                static constexpr uint8_t kc[5] = { 0x0, 0x2, 0x6, 0xE, 0xF };
                static constexpr uint8_t kl[5] = { 1, 2, 3, 4, 4 };
                payload_writer.write_bits_masked(kc[k], kl[k]);
            };
            auto isr_k_bits = [](int k) -> size_t {
                static constexpr uint8_t kl[5] = { 1, 2, 3, 4, 4 };
                return kl[k];
            };

            uint32_t res_buf[128], nz_buf[128];
            uint8_t zmask_buf[128];
            std::vector<uint32_t> res_h, nz_h;
            std::vector<uint8_t> zmask_h;
            uint32_t* res_arr = res_buf;
            uint32_t* nz_arr = nz_buf;
            uint8_t* zmask = zmask_buf;
            if (n_coeffs > 128) {
                res_h.resize(n_coeffs); nz_h.resize(n_coeffs); zmask_h.resize(n_coeffs);
                res_arr = res_h.data(); nz_arr = nz_h.data(); zmask = zmask_h.data();
            }

            auto build_is_residuals = [&](int mode) -> size_t {
                int previous = 0;
                std::array<int, 4> previous_lane{};
                size_t coeff_idx = 0;
                size_t nz_cnt = 0;
                for (int band : is_indices) {
                    const bool segmented = is_use_segmented[band];
                    const int segment_count = segmented ? 4 : 1;
                    int previous_segment = 0;
                    const bool have_prev =
                        can_cell_pred && band < (int)pred_state.prev_is_valid.size() &&
                        pred_state.prev_is_valid[band];
                    for (int segment = 0; segment < segment_count; ++segment) {
                        const int sym = coeff_syms[coeff_idx];
                        int predictor = 0;
                        if (mode == 1) {
                            predictor = previous;
                        } else if (mode == 2) {
                            predictor = segmented && segment > 0
                                ? previous_segment : previous_lane[segment];
                        } else if (mode == 3) {
                            predictor = have_prev
                                ? pred_state.prev_is_coeff[band][segment]
                                : previous;
                        }
                        const uint32_t u = zigzag_encode(sym - predictor);
                        res_arr[coeff_idx] = u;
                        if (u == 0) {
                            zmask[coeff_idx] = 0;
                        } else {
                            zmask[coeff_idx] = 1;
                            nz_arr[nz_cnt++] = u - 1u;
                        }
                        ++coeff_idx;
                        previous = sym;
                        previous_lane[segment] = sym;
                        previous_segment = sym;
                    }
                }
                return nz_cnt;
            };

            int best_coding = 0;
            int best_pred_mode = 0;
            int best_rice_k = 0;
            size_t best_cost = 1u + 3u + static_cast<size_t>(table_cost);

            for (int mode = 0; mode < 4; ++mode) {
                const size_t nz_cnt = build_is_residuals(mode);
                if (nz_cnt == 0) {
                    const size_t c_zero = 1u + 2u + 2u;
                    if (c_zero < best_cost) {
                        best_cost = c_zero;
                        best_coding = 3;
                        best_pred_mode = mode;
                    }
                    continue;
                }
                size_t ds[5] = {};
                for (size_t i = 0; i < n_coeffs; ++i) {
                    const uint32_t v = res_arr[i];
                    ds[0] += v; ds[1] += v >> 1; ds[2] += v >> 2; ds[3] += v >> 3; ds[4] += v >> 4;
                }
                int dk = 0;
                size_t best_dc = SIZE_MAX;
                for (int k = 0; k <= 4; ++k) {
                    const size_t c = 1u + 2u + 2u + isr_k_bits(k) + ds[k] + n_coeffs * static_cast<size_t>(1 + k);
                    if (c < best_dc) { best_dc = c; dk = k; }
                }
                if (best_dc < best_cost) {
                    best_cost = best_dc;
                    best_coding = 2;
                    best_pred_mode = mode;
                    best_rice_k = dk;
                }
                size_t mh = 0;
                int nb = 0, nbb = 0;
                for (size_t i = 0; i < n_coeffs; ++i) {
                    nb = (nb << 1) | zmask[i];
                    if (++nbb == 4) { mh += IS_INV_HUFF_LEN[nb]; nb = 0; nbb = 0; }
                }
                if (nbb) mh += IS_INV_HUFF_LEN[nb << (4 - nbb)];
                size_t ns[5] = {};
                for (size_t i = 0; i < nz_cnt; ++i) {
                    const uint32_t v = nz_arr[i];
                    ns[0] += v; ns[1] += v >> 1; ns[2] += v >> 2; ns[3] += v >> 3; ns[4] += v >> 4;
                }
                int nk = 0;
                size_t best_sc = SIZE_MAX;
                for (int k = 0; k <= 4; ++k) {
                    const size_t c = 1u + 2u + 1u + mh + isr_k_bits(k) + ns[k] + nz_cnt * static_cast<size_t>(1 + k);
                    if (c < best_sc) { best_sc = c; nk = k; }
                }
                if (best_sc < best_cost) {
                    best_cost = best_sc;
                    best_coding = 1;
                    best_pred_mode = mode;
                    best_rice_k = nk;
                }
            }

            if (best_coding == 0) {
                payload_writer.write_bits_masked(0u, 1);
                payload_writer.write_bits_masked((uint32_t)best_table, 3);
                for (int sym : coeff_syms)
                    is_tbl_write(payload_writer, best_table, sym);
            } else {
                payload_writer.write_bits_masked(4u | static_cast<uint32_t>(best_pred_mode), 3);
                if (best_coding == 3) {
                    payload_writer.write_bits_masked(3u, 2);
                } else {
                    const size_t nz_cnt = build_is_residuals(best_pred_mode);
                    if (best_coding == 1) {
                        payload_writer.write_bits_masked(0u, 1);
                        int nb = 0, nbb = 0;
                        for (size_t i = 0; i < n_coeffs; ++i) {
                            nb = (nb << 1) | zmask[i];
                            if (++nbb == 4) {
                                payload_writer.write_bits_masked(IS_INV_HUFF_CODE[nb], IS_INV_HUFF_LEN[nb]);
                                nb = 0; nbb = 0;
                            }
                        }
                        if (nbb) {
                            nb <<= (4 - nbb);
                            payload_writer.write_bits_masked(IS_INV_HUFF_CODE[nb], IS_INV_HUFF_LEN[nb]);
                        }
                        write_isr_k(best_rice_k);
                        for (size_t i = 0; i < nz_cnt; ++i)
                            payload_writer.write_rice_sym(nz_arr[i], best_rice_k);
                    } else {
                        payload_writer.write_bits_masked(2u, 2);
                        write_isr_k(best_rice_k);
                        for (size_t i = 0; i < n_coeffs; ++i)
                            payload_writer.write_rice_sym(res_arr[i], best_rice_k);
                    }
                }
            }
        }
    }

    if (sbr_end > 0) {
        auto& sbr_indices = ws.sbr_indices;
        sbr_indices.clear();
        for (int i = 0; i < sbr_end; ++i) if (!active0[i]) sbr_indices.push_back(i);
        if (!sbr_indices.empty())
            sbr_write_to_stream(payload_writer, sbr, sbr_indices, can_cell_pred, pred_state);
    }

    payload_writer.flush_no_shrink();
    const size_t payload_bytes = payload_writer.byte_size();

    if (payload_bytes >= 0x4000)
        throw std::runtime_error("Block payload exceeds 16383 bytes");

    writer.write_block(payload_writer.bytes(), payload_bytes, is_long, header_is_full);

    for (int i = 0; i < band_count; ++i) {
        if (active0[i]) {
            pred_state.set_scale(0, i, full_scale0[i], block_index);
            pred_state.set_k_sub(0, i, mode0[i], block_index);
        }
        if (stereo && active1[i]) {
            pred_state.set_scale(1, i, full_scale1[i], block_index);
            pred_state.set_k_sub(1, i, mode1[i], block_index);
        }
    }
    if (k_scale0_coded) {
        pred_state.prev_scale_k0 = static_cast<uint8_t>(k_scale0);
        pred_state.prev_scale_k0_valid = true;
    }
    if (k_scale1_coded) {
        pred_state.prev_scale_k1 = static_cast<uint8_t>(k_scale1);
        pred_state.prev_scale_k1_valid = true;
    }
    pred_state.prev_scale_k_valid = pred_state.prev_scale_k0_valid;
    pred_state.prev_mode_ms.assign(mode_ms.begin(), mode_ms.end());
    pred_state.prev_active0.assign(active0.begin(), active0.end());
    if (stereo)
        pred_state.prev_active1.assign(active1.begin(), active1.end());
    else
        pred_state.prev_active1.assign(band_count, 0);

    for (int i = 0; i < sbr_end && i < band_count; ++i) {
        if (!active0[i]) {
            pred_state.set_sbr(i, sbr.rms_idx[i], sbr.noise_flag[i] != 0,
                               sbr.shape_mask[i], block_index);
        }
    }
    for (int i = 0; i < band_count; ++i) {
        if (!is_band[i])
            continue;
        const int bits = get_r_bits(i);
        std::array<int8_t, 4> coeff{};
        std::array<uint8_t, 4> inv{};
        if (is_use_segmented[i]) {
            for (int segment = 0; segment < 4; ++segment) {
                coeff[segment] = static_cast<int8_t>(
                    quantize_r_centered(is_r_vals[i][segment], bits));
                inv[segment] = is_inv_flags[i][segment] ? 1 : 0;
            }
        } else {
            coeff.fill(static_cast<int8_t>(
                quantize_r_centered(is_r_vals[i][0], bits)));
            inv.fill(is_inv_flags[i][0] ? 1 : 0);
        }
        pred_state.set_is(i, coeff, inv, block_index);
    }
    pred_state.ready = true;
    pred_state.last_bi = block_index;
    return payload_bytes;
}

StreamEncodeStats compress_audio_streaming_to_file(
    const std::string& input_path,
    const CLIOptions& opts)
{
    uint32_t sr, channels;
    drwav wav;
    if (!drwav_init_file(&wav, input_path.c_str(), nullptr))
        throw std::runtime_error("Cannot open WAV file");

    sr = wav.sampleRate;
    channels = wav.channels;
    uint64_t total_frames = wav.totalPCMFrameCount;
    int num_channels = (int)channels;

    float target_kbps = (opts.target_kbps > 0) ? opts.target_kbps : SETTINGS.default_target_kbps;
    float per_channel_kbps = target_kbps / num_channels;
    float overlap_factor = (per_channel_kbps <= 0.0f) ? 2.0f/3.0f : 1.0f;

    uint8_t coding_flags = 0;
    if (opts.speed_mode) coding_flags |= 0x01;
    if (!opts.enable_ms) coding_flags |= 0x02;
    bool is_will_be_used = (num_channels == 2) && opts.enable_is && (opts.target_kbps < 510.0f);
    if (!is_will_be_used) coding_flags |= 0x04;
    if (!opts.enable_sbr) coding_flags |= 0x08;
    coding_flags |= (uint8_t)((opts.block_mode & 0x03) << 4);

    StreamBlockWriter writer(opts.output_file);
    writer.write_header(coding_flags, SBR_W0, SBR_W1, sr, num_channels,
                        0u, target_kbps, (uint32_t)total_frames);

    PWPT wpt;
    PredContext pred_ctx;
    EncoderBlockWorkspace ws;

    std::unique_ptr<PowCodec> pow_enc;
    if (!opts.speed_mode)
        pow_enc = std::make_unique<PowCodec>(num_channels, 0.85f, target_kbps / float(num_channels));

    int current_pos = 0;
    int prev_block_size = 1024;
    float bits_per_sample = target_kbps * 1000.0f / sr;
    int reservoir = 0;
    int max_reservoir = (int)(bits_per_sample * 2048 * 0.3);

    std::vector<float> audio_buffer;
    audio_buffer.reserve((opts.read_buffer + 4096) * num_channels);
    size_t audio_head = 0;
    size_t buffer_start = 0;
    bool eof = false;
    bool pow_flushed = false;

    std::vector<float> analyze_buf, block;
    std::vector<float> read_chunk(opts.read_buffer * num_channels);
    std::vector<float> processed_buf, tail_buf;

    struct WindowCache { std::vector<float> buf; int bs = 0, lo = -1, ro = -1; };
    WindowCache win_long, win_short;

    auto get_window = [&](int bs, int lo, int ro) -> const std::vector<float>& {
        WindowCache& wc = (bs == 2048) ? win_long : win_short;
        if (wc.bs != bs || wc.lo != lo || wc.ro != ro) {
            wc.buf.assign(bs, 1.0f);
            if (lo > 1) for (int i = 0; i < lo; ++i) { float t = (float)i/lo; wc.buf[i] = t*t*(3.0f-2.0f*t); }
            if (ro > 1) for (int i = 0; i < ro; ++i) { float t = (float)i/ro; wc.buf[bs-1-i] = t*t*(3.0f-2.0f*t); }
            wc.bs = bs; wc.lo = lo; wc.ro = ro;
        }
        return wc.buf;
    };

    auto ensure_data_available = [&](int needed_pos) {
        while ((int)(buffer_start + (audio_buffer.size() - audio_head) / num_channels) < needed_pos) {
            if (eof) {
                if (!pow_flushed) {
                    pow_flushed = true;
                    if (!opts.speed_mode && pow_enc) {
                        tail_buf.clear(); pow_enc->flush(tail_buf);
                        audio_buffer.insert(audio_buffer.end(), tail_buf.begin(), tail_buf.end());
                        if (!tail_buf.empty()) continue;
                    }
                }
                break;
            }
            drwav_uint64 frames_read = drwav_read_pcm_frames_f32(
                &wav, opts.read_buffer, read_chunk.data());
            if (frames_read == 0) { eof = true; continue; }
            if (!opts.speed_mode) {
                processed_buf.clear();
                pow_enc->process(read_chunk.data(), (size_t)frames_read, processed_buf);
                audio_buffer.insert(audio_buffer.end(), processed_buf.begin(), processed_buf.end());
            } else {
                audio_buffer.insert(audio_buffer.end(), read_chunk.begin(),
                                    read_chunk.begin() + frames_read * num_channels);
            }
        }
    };

    ensure_data_available(2048);

    while (current_pos < (int)total_frames) {
        if (opts.max_blocks > 0 && writer.block_count >= opts.max_blocks) break;

        int analyze_len = std::min(2048, (int)total_frames - current_pos);
        ensure_data_available(current_pos + analyze_len);
        if ((int)(buffer_start + (audio_buffer.size() - audio_head) / num_channels) <= current_pos) break;

        size_t need_an = (size_t)analyze_len * num_channels;
        if (analyze_buf.size() != need_an) analyze_buf.resize(need_an);
        size_t offset = audio_head + (current_pos - (int)buffer_start) * num_channels;
        if (offset + need_an <= audio_buffer.size()) {
            std::memcpy(analyze_buf.data(), audio_buffer.data() + offset, need_an * sizeof(float));
        } else {
            size_t avail = audio_buffer.size() - offset;
            if (avail > 0) std::memcpy(analyze_buf.data(), audio_buffer.data() + offset, avail * sizeof(float));
            std::memset(analyze_buf.data() + avail, 0, (need_an - avail) * sizeof(float));
        }

        bool is_transient;
        if      (opts.block_mode == 1) is_transient = false;
        else if (opts.block_mode == 2) is_transient = true;
        else                           is_transient = detect_transient_block_stereo(analyze_buf, num_channels);

        int block_size, right_overlap, level;
        if (is_transient) { block_size = 1024; right_overlap = (int)(48 * overlap_factor); level = 4; }
        else              { block_size = 2048; right_overlap = (int)(96 * overlap_factor); level = 5; }

        int left_overlap = (prev_block_size == 2048)
            ? (int)(96 * overlap_factor)
            : (int)(48 * overlap_factor);
        int hop = block_size - right_overlap;

        ensure_data_available(current_pos + block_size);

        size_t need_blk = (size_t)block_size * num_channels;
        if (block.size() != need_blk) block.resize(need_blk);

        size_t offset_block = audio_head + (current_pos - (int)buffer_start) * num_channels;
        size_t avail_block = (offset_block < audio_buffer.size()) ? (audio_buffer.size() - offset_block) : 0;
        size_t copy_samples = std::min(avail_block, need_blk);
        if (copy_samples > 0)
            std::memcpy(block.data(), audio_buffer.data() + offset_block, copy_samples * sizeof(float));
        if (copy_samples < need_blk)
            std::memset(block.data() + copy_samples, 0, (need_blk - copy_samples) * sizeof(float));

        const std::vector<float>& window = get_window(block_size, left_overlap, right_overlap);
        if (num_channels == 2) {
            float* bp = block.data();
            const float* wp = window.data();
            for (int i = 0; i < block_size; ++i) {
                const float w = wp[i];
                bp[i * 2] *= w;
                bp[i * 2 + 1] *= w;
            }
        } else {
            float* bp = block.data();
            const float* wp = window.data();
            for (int i = 0; i < block_size; ++i) bp[i] *= wp[i];
        }

        bool block_is_full = (current_pos + block_size <= (int)total_frames);
        bool header_is_full = (opts.max_blocks == 0) ? block_is_full : false;
        int target_bits = (int)(bits_per_sample * hop);
        if (target_bits < 256) target_bits = 256;
        int effective_budget = target_bits + reservoir;
        if (effective_budget > target_bits + max_reservoir) effective_budget = target_bits + max_reservoir;

        uint32_t block_index = writer.block_count;
        const size_t comp_bytes = compress_block_adaptive_joint_into(
            block, wpt, num_channels, level, effective_budget, target_kbps, sr,
            block_size, opts.enable_ms, opts.enable_sbr, opts.enable_is,
            block_is_full, block_index, pred_ctx, ws, writer, !is_transient, header_is_full);

        int real_bits = (int)comp_bytes * 8;
        reservoir += target_bits - real_bits;
        if (reservoir < 0) reservoir = 0;
        if (reservoir > max_reservoir) reservoir = max_reservoir;

        if (opts.verbose && (writer.block_count % 10 == 0)) {
            std::cout << "[Block " << writer.block_count << "] size=" << block_size
                      << ", mode=" << (is_transient ? "short" : "long")
                      << ", bytes=" << comp_bytes
                      << ", reservoir=" << reservoir << std::endl;
        }

        current_pos += hop;
        prev_block_size = block_size;

        int keep_start = current_pos - left_overlap;
        if (keep_start < 0) keep_start = 0;
        size_t remove_samples = (size_t)(keep_start - (int)buffer_start) * num_channels;
        if (remove_samples > 0 && audio_head + remove_samples <= audio_buffer.size()) {
            audio_head += remove_samples;
            buffer_start = keep_start;
            if (audio_head >= 8192 * (size_t)num_channels) {
                const size_t remaining = audio_buffer.size() - audio_head;
                std::memmove(audio_buffer.data(), audio_buffer.data() + audio_head,
                             remaining * sizeof(float));
                audio_buffer.resize(remaining);
                audio_head = 0;
            }
        }
        ensure_data_available(current_pos + 2048);
    }

    drwav_uninit(&wav);

    uint32_t frames_out = (opts.max_blocks > 0 && writer.block_count >= opts.max_blocks)
                          ? 0u : (uint32_t)total_frames;

    writer.flush();
    writer.write_header(coding_flags, SBR_W0, SBR_W1, sr, num_channels,
                        writer.block_count, target_kbps, frames_out);
    writer.file.close();

    std::cout << "Saved container v30/block v42 to " << opts.output_file << " ("
              << writer.block_count << " blocks, "
              << writer.long_blocks << " long, "
              << writer.short_blocks << " short, speed_mode=" << (opts.speed_mode ? "yes" : "no")
              << ", flags=0x" << std::hex << (int)coding_flags << std::dec << ")" << std::endl;

    StreamEncodeStats stats;
    stats.sr = sr;
    stats.num_channels = num_channels;
    stats.target_kbps = target_kbps;
    stats.total_frames_out = frames_out;
    stats.block_count = writer.block_count;
    stats.long_blocks = writer.long_blocks;
    stats.short_blocks = writer.short_blocks;
    stats.total_file_bytes = 32 + static_cast<size_t>(writer.block_count) * 2 + writer.total_payload_bytes;
    stats.speed_mode = opts.speed_mode;
    stats.coding_flags = coding_flags;
    return stats;
}

int main(int argc, char** argv)
{
    CLIOptions opts;
    if (!parse_encoder_args(argc, argv, opts)) return 1;

    if (opts.target_kbps > 452.0f) {
        std::cerr << "Bitrate isn't supported (max 452 kbps)\n";
        return 1;
    }

    if (opts.is_base == 0) {
        SETTINGS.enable_adaptive_is = false;
        SETTINGS.adaptive_is_base_override = -1;
    } else if (opts.is_base > 0) {
        SETTINGS.enable_adaptive_is = true;
        SETTINGS.adaptive_is_base_override = opts.is_base;
    } else {
        SETTINGS.enable_adaptive_is = true;
        SETTINGS.adaptive_is_base_override = -1;
    }

    SBR_W0 = opts.sbr_w0;
    SBR_W1 = opts.sbr_w1;

    std::cout << "SBR Shape Weights: W0=" << SBR_W0
              << ", W1=" << SBR_W1
              << " (Contrast: " << (20.0f * std::log10(SBR_W1 / SBR_W0)) << " dB)\n";

    if (opts.speed_mode)
        std::cout << ">>> SPEED MODE: POW preprocessing DISABLED (saved to container) <<<\n";

    struct rusage usage_before, usage_after;
    getrusage(RUSAGE_SELF, &usage_before);

    const StreamEncodeStats stats = compress_audio_streaming_to_file(opts.input_file, opts);

    getrusage(RUSAGE_SELF, &usage_after);
    double user_time_sec =
        (usage_after.ru_utime.tv_sec - usage_before.ru_utime.tv_sec) +
        (usage_after.ru_utime.tv_usec - usage_before.ru_utime.tv_usec) / 1000000.0;

    double audio_duration_sec = (stats.total_frames_out > 0)
        ? (double)stats.total_frames_out / (double)stats.sr : 0.0;

    double actual_bitrate_kbps = (audio_duration_sec > 0.0)
        ? (double)stats.total_file_bytes * 8.0 / 1000.0 / audio_duration_sec : 0.0;
    double realtime_speed = (user_time_sec > 0.0) ? (audio_duration_sec / user_time_sec) : 0.0;

    std::cout << "Compressed: " << stats.block_count << " blocks, user time=" << user_time_sec << "s\n";
    std::cout << "Audio duration: " << audio_duration_sec << " s\n";
    std::cout << "File size: " << stats.total_file_bytes << " bytes\n";
    std::cout << "Target bitrate: " << opts.target_kbps << " kbps\n";
    std::cout << "Actual bitrate: " << actual_bitrate_kbps << " kbps\n";
    std::cout << "Encoding speed: " << realtime_speed << "x realtime\n";
    return 0;
}