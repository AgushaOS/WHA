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
#include "entropy_models.h"
#include "wha_tags.h"
#include "stats_dump.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

float SBR_W0 = 1.0f;
float SBR_W1 = 9.0f;

static constexpr int IS_TBL_LO = -7;
static constexpr int IS_TBL_HI =  7;

struct ParamHuffEnc {
    HuffEnc<SCALE_SYMS> scale[SCALE_MODES][HUFF_CTX];
    HuffEnc<16>         mode_ms;
    HuffEnc<16>         active;
    ParamHuffEnc() {
        for (int m = 0; m < SCALE_MODES; ++m)
            for (int c = 0; c < HUFF_CTX; ++c) scale[m][c].build(SCALE_HUFF_LEN[m][c]);
        mode_ms.build(MODE_MS_HUFF_LEN);
        active.build(ACTIVE_HUFF_LEN);
    }
};
static const ParamHuffEnc g_param_huff;

static inline int span_quad_pos_bits(int nq) {
    int b = 0;
    int v = nq - 1;
    while (v > 0) { ++b; v >>= 1; }
    return b;
}

static inline void write_huffman_pair_vec(BitWriterMSB& w,
                                          const std::vector<int32_t>& qv)
{
    const size_t n = qv.size();
    const int32_t* p = qv.data();
    auto st = w.begin_fast(n);
    size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const int i0 = (p[j]     + 1) * 3 + (p[j + 1] + 1);
        const int i1 = (p[j + 2] + 1) * 3 + (p[j + 3] + 1);
        const int i2 = (p[j + 4] + 1) * 3 + (p[j + 5] + 1);
        const int i3 = (p[j + 6] + 1) * 3 + (p[j + 7] + 1);
        const int l0 = PAIR_HUFF_LEN[i0], l1 = PAIR_HUFF_LEN[i1];
        const int l2 = PAIR_HUFF_LEN[i2], l3 = PAIR_HUFF_LEN[i3];
        uint64_t code = PAIR_HUFF_CODE[i0];
        code = (code << l1) | PAIR_HUFF_CODE[i1];
        code = (code << l2) | PAIR_HUFF_CODE[i2];
        code = (code << l3) | PAIR_HUFF_CODE[i3];
        BitWriterMSB::fast_put(st, code, l0 + l1 + l2 + l3);
    }
    for (; j < n; j += 2) {
        const int32_t b = (j + 1 < n) ? p[j + 1] : 0;
        const int idx = (p[j] + 1) * 3 + (b + 1);
        BitWriterMSB::fast_put(st, PAIR_HUFF_CODE[idx], PAIR_HUFF_LEN[idx]);
    }
    w.end_fast(st);
}

static inline void write_huffman_quad_vec(BitWriterMSB& w,
                                          const std::vector<int32_t>& qv,
                                          int tbl_idx)
{
    const size_t n = qv.size();
    const int32_t* p = qv.data();
    const uint16_t* codes = QUAD_HUFF_CODE[tbl_idx];
    const uint8_t*  lens  = QUAD_HUFF_LEN[tbl_idx];
    auto st = w.begin_fast(n);
    size_t j = 0;
    for (; j + 16 <= n; j += 16) {
        const int q0 = ((p[j]      + 1) * 3 + (p[j + 1]  + 1)) * 9 + ((p[j + 2]  + 1) * 3 + (p[j + 3]  + 1));
        const int q1 = ((p[j + 4]  + 1) * 3 + (p[j + 5]  + 1)) * 9 + ((p[j + 6]  + 1) * 3 + (p[j + 7]  + 1));
        const int q2 = ((p[j + 8]  + 1) * 3 + (p[j + 9]  + 1)) * 9 + ((p[j + 10] + 1) * 3 + (p[j + 11] + 1));
        const int q3 = ((p[j + 12] + 1) * 3 + (p[j + 13] + 1)) * 9 + ((p[j + 14] + 1) * 3 + (p[j + 15] + 1));
        const int l0 = lens[q0], l1 = lens[q1], l2 = lens[q2], l3 = lens[q3];
        uint64_t code = codes[q0];
        code = (code << l1) | codes[q1];
        code = (code << l2) | codes[q2];
        code = (code << l3) | codes[q3];
        BitWriterMSB::fast_put(st, code, l0 + l1 + l2 + l3);
    }
    for (; j < n; j += 4) {
        const int32_t v0 = p[j];
        const int32_t v1 = (j + 1 < n) ? p[j + 1] : 0;
        const int32_t v2 = (j + 2 < n) ? p[j + 2] : 0;
        const int32_t v3 = (j + 3 < n) ? p[j + 3] : 0;
        const int q = ((v0 + 1) * 3 + (v1 + 1)) * 9 + ((v2 + 1) * 3 + (v3 + 1));
        BitWriterMSB::fast_put(st, codes[q], lens[q]);
    }
    w.end_fast(st);
}

static inline void write_huffman_span_quad_vec(BitWriterMSB& w,
                                               const std::vector<int32_t>& qv)
{
    const int n = static_cast<int>(qv.size());
    if (n <= 0) return;
    const int32_t* p = qv.data();
    const int nq = (n + 3) >> 2;
    const int pb = span_quad_pos_bits(nq);
    int first = nq, last = -1;
    for (int qi = 0; qi < nq; ++qi) {
        const int idx = qi << 2;
        const int32_t v0 = p[idx];
        const int32_t v1 = (idx + 1 < n) ? p[idx + 1] : 0;
        const int32_t v2 = (idx + 2 < n) ? p[idx + 2] : 0;
        const int32_t v3 = (idx + 3 < n) ? p[idx + 3] : 0;
        if ((v0 | v1 | v2 | v3) != 0) {
            if (first == nq) first = qi;
            last = qi;
        }
    }
    if (last < first) {
        if (pb > 0) {
            w.write_bits_masked(1u, pb);
            w.write_bits_masked(0u, pb);
        } else {
            w.write_bits_masked(QUAD_HUFF_CODE[3][40], QUAD_HUFF_LEN[3][40]);
        }
        return;
    }
    if (pb > 0) {
        w.write_bits_masked(static_cast<uint32_t>(first), pb);
        w.write_bits_masked(static_cast<uint32_t>(last), pb);
    }
    const uint16_t* codes = QUAD_HUFF_CODE[3];
    const uint8_t*  lens  = QUAD_HUFF_LEN[3];
    const int span_q = last - first + 1;
    auto st = w.begin_fast(static_cast<size_t>(span_q) * 2 + 4);
    int qi = first;
    for (; qi + 1 <= last && ((qi + 1) << 2) + 3 < n; qi += 2) {
        const int j = qi << 2;
        const int q0 = ((p[j]     + 1) * 3 + (p[j + 1] + 1)) * 9
                     + ((p[j + 2] + 1) * 3 + (p[j + 3] + 1));
        const int q1 = ((p[j + 4] + 1) * 3 + (p[j + 5] + 1)) * 9
                     + ((p[j + 6] + 1) * 3 + (p[j + 7] + 1));
        const int l0 = lens[q0], l1 = lens[q1];
        const uint64_t code = (static_cast<uint64_t>(codes[q0]) << l1) | codes[q1];
        BitWriterMSB::fast_put(st, code, l0 + l1);
    }
    for (; qi <= last; ++qi) {
        const int j = qi << 2;
        const int32_t v0 = p[j];
        const int32_t v1 = (j + 1 < n) ? p[j + 1] : 0;
        const int32_t v2 = (j + 2 < n) ? p[j + 2] : 0;
        const int32_t v3 = (j + 3 < n) ? p[j + 3] : 0;
        const int q = ((v0 + 1) * 3 + (v1 + 1)) * 9 + ((v2 + 1) * 3 + (v3 + 1));
        BitWriterMSB::fast_put(st, codes[q], lens[q]);
    }
    w.end_fast(st);
}

static inline void write_huffman_pair25_vec(BitWriterMSB& w,
                                            const std::vector<int32_t>& qv,
                                            int tbl_idx)
{
    const size_t n = qv.size();
    const int32_t* p = qv.data();
    const uint8_t* codes = PAIR25_HUFF_CODE[tbl_idx];
    const uint8_t* lens  = PAIR25_HUFF_LEN[tbl_idx];
    auto st = w.begin_fast(n + 8);
    size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const int i0 = (p[j]     + 2) * 5 + (p[j + 1] + 2);
        const int i1 = (p[j + 2] + 2) * 5 + (p[j + 3] + 2);
        const int i2 = (p[j + 4] + 2) * 5 + (p[j + 5] + 2);
        const int i3 = (p[j + 6] + 2) * 5 + (p[j + 7] + 2);
        const int l0 = lens[i0], l1 = lens[i1];
        const int l2 = lens[i2], l3 = lens[i3];
        uint64_t code = codes[i0];
        code = (code << l1) | codes[i1];
        code = (code << l2) | codes[i2];
        code = (code << l3) | codes[i3];
        BitWriterMSB::fast_put(st, code, l0 + l1 + l2 + l3);
    }
    for (; j < n; j += 2) {
        const int32_t b = (j + 1 < n) ? p[j + 1] : 0;
        const int idx = (p[j] + 2) * 5 + (b + 2);
        BitWriterMSB::fast_put(st, codes[idx], lens[idx]);
    }
    w.end_fast(st);
}

static inline void write_huffman_span_pair25_vec(BitWriterMSB& w,
                                                 const std::vector<int32_t>& qv)
{
    const int n = static_cast<int>(qv.size());
    if (n <= 0) return;
    const int32_t* p = qv.data();
    const int np = (n + 1) >> 1;
    const int pb = span_quad_pos_bits(np);
    int first = np, last = -1;
    for (int pi = 0; pi < np; ++pi) {
        const int idx = pi << 1;
        const int32_t v0 = p[idx];
        const int32_t v1 = (idx + 1 < n) ? p[idx + 1] : 0;
        if ((v0 | v1) != 0) {
            if (first == np) first = pi;
            last = pi;
        }
    }
    if (last < first) {
        if (pb > 0) {
            w.write_bits_masked(1u, pb);
            w.write_bits_masked(0u, pb);
        } else {
            w.write_bits_masked(PAIR25_HUFF_CODE[3][12], PAIR25_HUFF_LEN[3][12]);
        }
        return;
    }
    if (pb > 0) {
        w.write_bits_masked(static_cast<uint32_t>(first), pb);
        w.write_bits_masked(static_cast<uint32_t>(last), pb);
    }
    const uint8_t* codes = PAIR25_HUFF_CODE[3];
    const uint8_t* lens  = PAIR25_HUFF_LEN[3];
    const int span_p = last - first + 1;
    auto st = w.begin_fast(static_cast<size_t>(span_p) * 2 + 8);
    int pi = first;
    for (; pi + 3 <= last && ((pi + 3) << 1) + 1 < n; pi += 4) {
        const int j = pi << 1;
        const int i0 = (p[j]     + 2) * 5 + (p[j + 1] + 2);
        const int i1 = (p[j + 2] + 2) * 5 + (p[j + 3] + 2);
        const int i2 = (p[j + 4] + 2) * 5 + (p[j + 5] + 2);
        const int i3 = (p[j + 6] + 2) * 5 + (p[j + 7] + 2);
        const int l0 = lens[i0], l1 = lens[i1], l2 = lens[i2], l3 = lens[i3];
        uint64_t code = codes[i0];
        code = (code << l1) | codes[i1];
        code = (code << l2) | codes[i2];
        code = (code << l3) | codes[i3];
        BitWriterMSB::fast_put(st, code, l0 + l1 + l2 + l3);
    }
    for (; pi <= last; ++pi) {
        const int j = pi << 1;
        const int32_t b = (j + 1 < n) ? p[j + 1] : 0;
        const int idx = (p[j] + 2) * 5 + (b + 2);
        BitWriterMSB::fast_put(st, codes[idx], lens[idx]);
    }
    w.end_fast(st);
}

static inline void write_huffman_pair49_vec(BitWriterMSB& w,
                                            const std::vector<int32_t>& qv,
                                            int tbl_idx)
{
    const size_t n = qv.size();
    const int32_t* p = qv.data();
    const uint16_t* codes = PAIR49_HUFF_CODE[tbl_idx];
    const uint8_t*  lens  = PAIR49_HUFF_LEN[tbl_idx];
    auto st = w.begin_fast(n * 2 + 8);
    size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const int i0 = (p[j]     + 3) * 7 + (p[j + 1] + 3);
        const int i1 = (p[j + 2] + 3) * 7 + (p[j + 3] + 3);
        const int i2 = (p[j + 4] + 3) * 7 + (p[j + 5] + 3);
        const int i3 = (p[j + 6] + 3) * 7 + (p[j + 7] + 3);
        const int l0 = lens[i0], l1 = lens[i1], l2 = lens[i2], l3 = lens[i3];
        uint64_t code = codes[i0];
        code = (code << l1) | codes[i1];
        code = (code << l2) | codes[i2];
        code = (code << l3) | codes[i3];
        BitWriterMSB::fast_put(st, code, l0 + l1 + l2 + l3);
    }
    for (; j < n; j += 2) {
        const int32_t b = (j + 1 < n) ? p[j + 1] : 0;
        const int idx = (p[j] + 3) * 7 + (b + 3);
        BitWriterMSB::fast_put(st, codes[idx], lens[idx]);
    }
    w.end_fast(st);
}

static inline void write_wpt_huff_vec(BitWriterMSB& w,
                                      const std::vector<int32_t>& qv, int slot)
{
    const size_t n = qv.size();
    const int32_t* p = qv.data();
    const WptHuffSlotDesc& d = WPT_COEFF_HUFF_SLOT[slot];
    const int lo = d.lo;
    const uint16_t* codes = WPT_COEFF_HUFF_CODE + d.offset;
    const uint8_t*  lens  = WPT_COEFF_HUFF_LEN  + d.offset;
    auto st = w.begin_fast(n * 2 + 8);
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
    alignas(32) uint16_t len16[32] = {};
};

struct BandHuffTables {
    BandHuffTableMeta tables[WPT_COEFF_HUFF_SLOTS];
    alignas(32) uint16_t rice_len16[5][32] = {};
    uint64_t quad_cost4[81] = {};
    uint64_t pair25_cost3[25] = {};
    uint32_t pair49_cost2[49] = {};
    int count = 0;

    BandHuffTables() {
        static constexpr uint8_t slot_to_mode[WPT_COEFF_HUFF_SLOTS] = { 9, 19, 20, 21, 22 };
        for (int slot = 0; slot < WPT_COEFF_HUFF_SLOTS; ++slot) {
            BandHuffTableMeta m;
            m.mode = slot_to_mode[slot];
            for (int sym = -15; sym <= 15; ++sym) {
                const uint8_t l = wpt_coeff_huff_len(slot, sym);
                m.len16[sym + 15] = l;
                if (l > 0) m.valid_mask |= (1u << (sym + 15));
            }
            if (m.valid_mask != 0)
                tables[count++] = m;
        }
        for (int k = 0; k < 5; ++k) {
            for (int sym = -15; sym <= 15; ++sym) {
                const uint32_t u = zigzag_encode(sym);
                rice_len16[k][sym + 15] = static_cast<uint16_t>((u >> k) + 1u + static_cast<uint32_t>(k));
            }
        }
        for (int q = 0; q < 81; ++q) {
            const uint64_t cp = static_cast<uint64_t>(PAIR_HUFF_LEN[q / 9] + PAIR_HUFF_LEN[q % 9]);
            quad_cost4[q] = cp
                          | (static_cast<uint64_t>(QUAD_HUFF_LEN[0][q]) << 16)
                          | (static_cast<uint64_t>(QUAD_HUFF_LEN[1][q]) << 32)
                          | (static_cast<uint64_t>(QUAD_HUFF_LEN[2][q]) << 48);
        }
        for (int idx = 0; idx < 25; ++idx) {
            pair25_cost3[idx] = static_cast<uint64_t>(PAIR25_HUFF_LEN[0][idx])
                              | (static_cast<uint64_t>(PAIR25_HUFF_LEN[1][idx]) << 16)
                              | (static_cast<uint64_t>(PAIR25_HUFF_LEN[2][idx]) << 32);
        }
        for (int idx = 0; idx < 49; ++idx) {
            pair49_cost2[idx] = static_cast<uint32_t>(PAIR49_HUFF_LEN[0][idx])
                              | (static_cast<uint32_t>(PAIR49_HUFF_LEN[1][idx]) << 16);
        }
    }
};

static const BandHuffTables g_band_huff_tables;

static inline uint8_t decide_band_1bit_cost(const int32_t* __restrict p, size_t n, int& best_bits_out) {
    uint64_t acc = 0;
    const uint64_t* __restrict qc4 = g_band_huff_tables.quad_cost4;
    const uint8_t* __restrict q3l = QUAD_HUFF_LEN[3];
    const int nq = static_cast<int>((n + 3) >> 2);
    const int pb = span_quad_pos_bits(nq);
    int sp_run = 0;
    int sp_cost = 0;
    bool has_nz = false;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const int p0 = (p[i]     + 1) * 3 + (p[i + 1] + 1);
        const int p1 = (p[i + 2] + 1) * 3 + (p[i + 3] + 1);
        const int q  = p0 * 9 + p1;
        acc += qc4[q];
        if (q != 40) {
            if (!has_nz) { has_nz = true; sp_run = q3l[q]; }
            else         { sp_run += q3l[q]; }
            sp_cost = sp_run;
        } else if (has_nz) {
            sp_run += q3l[40];
        }
    }
    int c_pair = static_cast<int>(acc & 0xFFFFu);
    int c_q0   = static_cast<int>((acc >> 16) & 0xFFFFu);
    int c_q1   = static_cast<int>((acc >> 32) & 0xFFFFu);
    int c_q2   = static_cast<int>((acc >> 48) & 0xFFFFu);
    if (i < n) {
        const int32_t v0 = p[i];
        const int32_t v1 = (i + 1 < n) ? p[i + 1] : 0;
        const int32_t v2 = (i + 2 < n) ? p[i + 2] : 0;
        const int p0 = (v0 + 1) * 3 + (v1 + 1);
        const int p1 = (v2 + 1) * 3 + 1;
        const int q  = p0 * 9 + p1;
        c_pair += PAIR_HUFF_LEN[p0] + ((i + 2 < n) ? PAIR_HUFF_LEN[p1] : 0);
        c_q0   += QUAD_HUFF_LEN[0][q];
        c_q1   += QUAD_HUFF_LEN[1][q];
        c_q2   += QUAD_HUFF_LEN[2][q];
        if (q != 40) {
            if (!has_nz) { has_nz = true; sp_run = q3l[q]; }
            else         { sp_run += q3l[q]; }
            sp_cost = sp_run;
        }
    }
    const int c_span = (pb > 0) ? (2 * pb + (has_nz ? sp_cost : 0)) : (has_nz ? sp_cost : static_cast<int>(q3l[40]));
    uint8_t mode = 0;
    int best = c_pair;
    if (c_q0   < best) { best = c_q0;   mode = 1; }
    if (c_q1   < best) { best = c_q1;   mode = 2; }
    if (c_q2   < best) { best = c_q2;   mode = 3; }
    if (c_span < best) { best = c_span; mode = 4; }
    best_bits_out = best;
    return mode;
}

static inline uint8_t decide_band_1bit(const std::vector<int32_t>& qvals) {
    if (qvals.empty()) return 0;
    int bits_unused = 0;
    return decide_band_1bit_cost(qvals.data(), qvals.size(), bits_unused);
}

static inline uint8_t decide_band_pair25_cost(const int32_t* __restrict p, size_t n, int& best_bits_out) {
    uint64_t acc = 0;
    const uint64_t* __restrict pc3 = g_band_huff_tables.pair25_cost3;
    const uint8_t* __restrict l3 = PAIR25_HUFF_LEN[3];
    const int np = static_cast<int>((n + 1) >> 1);
    const int pb = span_quad_pos_bits(np);
    int sp_run = 0, sp_cost = 0;
    bool has_nz = false;
    size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        const int idx = (p[i] + 2) * 5 + (p[i + 1] + 2);
        acc += pc3[idx];
        if (idx != 12) {
            if (!has_nz) { has_nz = true; sp_run = l3[idx]; }
            else         { sp_run += l3[idx]; }
            sp_cost = sp_run;
        } else if (has_nz) {
            sp_run += l3[12];
        }
    }
    if (i < n) {
        const int idx = (p[i] + 2) * 5 + 2;
        acc += pc3[idx];
        if (idx != 12) {
            if (!has_nz) { has_nz = true; sp_run = l3[idx]; }
            else         { sp_run += l3[idx]; }
            sp_cost = sp_run;
        }
    }
    const int c0 = static_cast<int>(acc & 0xFFFFu);
    const int c1 = static_cast<int>((acc >> 16) & 0xFFFFu);
    const int c2 = static_cast<int>((acc >> 32) & 0xFFFFu);
    const int c_span = (pb > 0) ? (2 * pb + (has_nz ? sp_cost : 0)) : (has_nz ? sp_cost : static_cast<int>(l3[12]));
    uint8_t mode = 5;
    int best = c0;
    if (c1     < best) { best = c1;     mode = 6; }
    if (c2     < best) { best = c2;     mode = 7; }
    if (c_span < best) { best = c_span; mode = 11; }
    best_bits_out = best;
    return mode;
}

static inline uint8_t decide_band_pair49_cost(const int32_t* __restrict p, size_t n, int& best_bits_out) {
    uint32_t acc = 0;
    const uint32_t* __restrict pc2 = g_band_huff_tables.pair49_cost2;
    size_t i = 0;
    for (; i + 2 <= n; i += 2)
        acc += pc2[(p[i] + 3) * 7 + (p[i + 1] + 3)];
    if (i < n)
        acc += pc2[(p[i] + 3) * 7 + 3];
    const int c0 = static_cast<int>(acc & 0xFFFFu);
    const int c1 = static_cast<int>(acc >> 16);
    if (c1 < c0) { best_bits_out = c1; return 10; }
    best_bits_out = c0;
    return 8;
}

static inline uint8_t decide_band_fast(const std::vector<int32_t>& qvals, int& k_rice_out) {
    const size_t n = qvals.size();
    if (n == 0) {
        k_rice_out = 0;
        return 12;
    }
    const int32_t* __restrict p = qvals.data();
    int32_t min_q = p[0], max_q = p[0];
    size_t j = 0;
#ifdef WHA_AVX2
    if (n >= 8) {
        __m256i vmin = _mm256_set1_epi32(INT32_MAX);
        __m256i vmax = _mm256_set1_epi32(INT32_MIN);
        for (; j + 8 <= n; j += 8) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + j));
            vmin = _mm256_min_epi32(vmin, v);
            vmax = _mm256_max_epi32(vmax, v);
        }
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
    }

    if (min_q >= -1 && max_q <= 1) {
        k_rice_out = 0;
        int b1 = 0;
        return decide_band_1bit_cost(p, n, b1);
    }

    if (min_q >= -15 && max_q <= 15) {
        alignas(32) uint16_t h0[32] = {};
        alignas(32) uint16_t h1[32] = {};
        size_t i = 0;
        for (; i + 2 <= n; i += 2) {
            ++h0[p[i] + 15];
            ++h1[p[i + 1] + 15];
        }
        if (i < n) ++h0[p[i] + 15];

        alignas(32) uint16_t hist[32];
#ifdef WHA_AVX2
        const __m256i vh0 = _mm256_add_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(h0)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(h1)));
        const __m256i vh1 = _mm256_add_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(h0 + 16)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(h1 + 16)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(hist), vh0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(hist + 16), vh1);
        auto dot32 = [&](const uint16_t* row) -> int {
            const __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(row));
            const __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 16));
            const __m256i sum = _mm256_add_epi32(_mm256_madd_epi16(vh0, r0), _mm256_madd_epi16(vh1, r1));
            __m128i x = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
            x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0x4E));
            x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0xB1));
            return _mm_cvtsi128_si32(x);
        };
#else
        for (int k = 0; k < 32; ++k) hist[k] = static_cast<uint16_t>(h0[k] + h1[k]);
        const int lo_s = min_q + 15, hi_s = max_q + 15;
        auto dot32 = [&](const uint16_t* row) -> int {
            int s = 0;
            for (int ii = lo_s; ii <= hi_s; ++ii) s += hist[ii] * row[ii];
            return s;
        };
#endif
        const int max_abs = (-min_q > max_q) ? -min_q : max_q;
        const int max_k = (max_abs <= 3) ? 2 : (max_abs <= 7 ? 3 : 4);
        int k_rice = 0;
        int best_bits = dot32(g_band_huff_tables.rice_len16[0]);
        for (int k = 1; k <= max_k; ++k) {
            const int c = dot32(g_band_huff_tables.rice_len16[k]);
            if (c < best_bits) { best_bits = c; k_rice = k; }
        }
        k_rice_out = k_rice;
        uint8_t best_mode = static_cast<uint8_t>(12 + k_rice);

        if (max_abs <= 2) {
            int b2 = 0;
            const uint8_t m2 = decide_band_pair25_cost(p, n, b2);
            if (b2 < best_bits) { best_bits = b2; best_mode = m2; }
        }
        if (max_abs <= 3) {
            int b3 = 0;
            const uint8_t m3 = decide_band_pair49_cost(p, n, b3);
            if (b3 < best_bits) { best_bits = b3; best_mode = m3; }
        }
        const int lo = min_q + 15;
        const int hi = max_q + 15;
        uint32_t present_mask = 0;
        for (int ii = lo; ii <= hi; ++ii)
            if (hist[ii]) present_mask |= (1u << ii);
        for (int t = 0; t < g_band_huff_tables.count; ++t) {
            const auto& tbl = g_band_huff_tables.tables[t];
            if ((present_mask & ~tbl.valid_mask) != 0) continue;
            const int bits = dot32(tbl.len16);
            if (bits < best_bits) {
                best_bits = bits;
                best_mode = tbl.mode;
            }
        }
        return best_mode;
    }

    uint64_t qsum[7] = {};
    j = 0;
#ifdef WHA_AVX2
    if (n >= 8) {
        __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0;
        __m256i s4 = s0, s5 = s0, s6 = s0;
        for (; j + 8 <= n; j += 8) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + j));
            const __m256i u = _mm256_xor_si256(_mm256_slli_epi32(v, 1), _mm256_srai_epi32(v, 31));
            s0 = _mm256_add_epi32(s0, u);
            s1 = _mm256_add_epi32(s1, _mm256_srli_epi32(u, 1));
            s2 = _mm256_add_epi32(s2, _mm256_srli_epi32(u, 2));
            s3 = _mm256_add_epi32(s3, _mm256_srli_epi32(u, 3));
            s4 = _mm256_add_epi32(s4, _mm256_srli_epi32(u, 4));
            s5 = _mm256_add_epi32(s5, _mm256_srli_epi32(u, 5));
            s6 = _mm256_add_epi32(s6, _mm256_srli_epi32(u, 6));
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
        uint64_t hi_tmp[4];
        hsum4(s0, s1, s2, s3, qsum);
        hsum4(s4, s5, s6, _mm256_setzero_si256(), hi_tmp);
        qsum[4] = hi_tmp[0]; qsum[5] = hi_tmp[1]; qsum[6] = hi_tmp[2];
    }
#endif
    for (; j < n; ++j) {
        const uint32_t u = zigzag_encode(p[j]);
        qsum[0] += u;
        qsum[1] += u >> 1;
        qsum[2] += u >> 2;
        qsum[3] += u >> 3;
        qsum[4] += u >> 4;
        qsum[5] += u >> 5;
        qsum[6] += u >> 6;
    }
    int k_rice = 0;
    uint64_t best_rice = qsum[0] + n;
    for (int k = 1; k <= 6; ++k) {
        const uint64_t c = qsum[k] + n * static_cast<uint64_t>(1 + k);
        if (c < best_rice) {
            best_rice = c;
            k_rice = k;
        }
    }
    k_rice_out = k_rice;
    return static_cast<uint8_t>(12 + k_rice);
}

struct KidxLenRows {
    alignas(32) uint8_t  len[KIDX_COEFF_HUFF_SLOTS][32] = {};
    uint16_t code[KIDX_COEFF_HUFF_SLOTS][24] = {};
    KidxLenRows() {
        for (int s = 0; s < KIDX_COEFF_HUFF_SLOTS; ++s) {
            for (int i = KIDX_HUFF_SLOT_OFF[s]; i < KIDX_HUFF_SLOT_OFF[s + 1]; ++i) {
                const uint8_t sym = KIDX_COEFF_HUFF_SYMS[i].sym;
                len[s][sym]  = KIDX_COEFF_HUFF_SYMS[i].len;
                code[s][sym] = KIDX_COEFF_HUFF_SYMS[i].code;
            }
        }
    }
};
static const KidxLenRows g_kidx_len_rows;

static inline void write_kidx_huff(BitWriterMSB& w, uint32_t sym, int slot) {
    const uint8_t len = g_kidx_len_rows.len[slot][sym];
    if (__builtin_expect(len == 0, 0))
        throw std::runtime_error("kidx Huffman: symbol not in table");
    w.write_bits_masked(g_kidx_len_rows.code[slot][sym], len);
}

static int select_best_kidx_slot_hist(const uint8_t hist[23], uint32_t present_mask, int& best_bits_out) {
    if (present_mask == 0) { best_bits_out = 0; return 0; }
    int best_slot = 0;
    int best_bits = INT_MAX;
#ifdef WHA_AVX2
    alignas(32) uint8_t h[32] = {};
    std::memcpy(h, hist, 23);
    const __m256i vh = _mm256_load_si256(reinterpret_cast<const __m256i*>(h));
    const __m256i lo = _mm256_unpacklo_epi8(vh, _mm256_setzero_si256());
    const __m256i hi = _mm256_unpackhi_epi8(vh, _mm256_setzero_si256());
#endif
    for (int s = 0; s < KIDX_COEFF_HUFF_SLOTS; ++s) {
        if ((present_mask & ~KIDX_HUFF_VALID_MASK[s]) != 0) continue;
        int bits = 0;
#ifdef WHA_AVX2
        const __m256i l = _mm256_load_si256(reinterpret_cast<const __m256i*>(g_kidx_len_rows.len[s]));
        const __m256i sum = _mm256_add_epi32(
            _mm256_madd_epi16(lo, _mm256_unpacklo_epi8(l, _mm256_setzero_si256())),
            _mm256_madd_epi16(hi, _mm256_unpackhi_epi8(l, _mm256_setzero_si256())));
        __m128i x = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
        x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0x4E));
        x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0xB1));
        bits = _mm_cvtsi128_si32(x);
#else
        for (int i = KIDX_HUFF_SLOT_OFF[s]; i < KIDX_HUFF_SLOT_OFF[s + 1]; ++i)
            bits += hist[KIDX_COEFF_HUFF_SYMS[i].sym] * KIDX_COEFF_HUFF_SYMS[i].len;
#endif
        const int total_bits = bits + (s == 0 ? 4 : 3);
        if (total_bits < best_bits) { best_bits = total_bits; best_slot = s; }
    }
    best_bits_out = best_bits;
    return best_slot;
}

static int select_best_kidx_slot(const std::vector<uint32_t>& vals) {
    if (vals.empty()) return 0;
    uint8_t hist[23] = {};
    uint32_t present = 0;
    for (uint32_t v : vals) {
        if (v > 22u) return 0;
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

    std::vector<std::pair<std::string, std::string>> tags;
    std::vector<std::string> cover_files;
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

Metadata (OpusTags / VorbisComment):
  --tag KEY=VALUE              Add metadata tag (repeatable, e.g. TITLE="Song")
  --cover <image_path>         Embed cover art (JPEG/PNG/WebP/GIF, repeatable)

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
        else if (a == "--tag") {
            if (!need("--tag")) return false;
            std::string kv = argv[++i];
            size_t eq = kv.find('=');
            if (eq == std::string::npos || eq == 0) {
                std::cerr << "--tag expects KEY=VALUE\n";
                return false;
            }
            o.tags.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
        }
        else if (a == "--cover") {
            if (!need("--cover")) return false;
            o.cover_files.push_back(argv[++i]);
        }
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
    std::vector<uint8_t> band_tags;
    PercPriorState prior_long[2];
    PercPriorState prior_short[2];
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
        uint8_t block_format_version = 44;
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
    CabacState& cabac,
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

    const int pan_start = pan_sbr_start(target_kbps, num_channels,
                                        enable_sbr && block_is_full, use_is, band_count);

    if (stereo) {
        int low_end = use_is ? std::min(is_start_default, pan_start) : band_count;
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
            for (int i = is_start_default; i < pan_start; ++i) {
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
        for (int i = pan_start; i < band_count; ++i) {
            const int n = static_cast<int>(left_coeffs[i].size());
            ch0_bands[i].resize(n);
            ch1_bands[i].clear();
            const float* __restrict lp = left_coeffs[i].data();
            const float* __restrict rp = right_coeffs[i].data();
            float* __restrict m = ch0_bands[i].data();
            float el = 0.0f, er = 0.0f;
            for (int j = 0; j < n; ++j) {
                el += lp[j] * lp[j];
                er += rp[j] * rp[j];
                m[j] = (lp[j] + rp[j]) * 0.5f;   
            }
            is_band[i] = 1; mode_ms[i] = 0;
            is_use_segmented[i] = 0;
            is_r_vals[i].fill(el + er > 1e-12f ? er / (el + er) : 0.5f);  
            is_inv_flags[i].fill(false);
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

    static thread_local std::vector<const std::vector<float>*> ch0_views, ch1_views;
    ch0_views.resize(band_count); ch1_views.resize(band_count);
    auto& band_tags = ws.band_tags;
    band_tags.resize(band_count);
    if (stereo) {
        for (int i = 0; i < band_count; ++i) {
            ch0_views[i] = &ch0_bands[i];
            ch1_views[i] = is_band[i] ? &ch0_bands[i] : &ch1_bands[i];
            band_tags[i] = is_band[i] ? 2u : (mode_ms[i] ? 1u : 0u);
        }
    } else {
        for (int i = 0; i < band_count; ++i) {
            ch0_views[i] = &ch0_bands[i];
            band_tags[i] = 0u;
        }
    }

    PercPriorState* prior_st = (level == 5) ? ws.prior_long : ws.prior_short;
    auto& priority0 = ws.priority0;
    auto& priority1 = ws.priority1;
    if (stereo) {
        compute_channel_priority_into(ch0_views, prior_st[0].prev_coeffs, coeff_counts, target_kbps, sr, level, false, num_channels, priority0,
                                      &prior_st[0].prev_priority, &band_tags, &prior_st[0].prev_band_tag);
        compute_channel_priority_into(ch1_views, prior_st[1].prev_coeffs, coeff_counts, target_kbps, sr, level, true,  num_channels, priority1,
                                      &prior_st[1].prev_priority, &band_tags, &prior_st[1].prev_band_tag);
    } else {
        compute_channel_priority_into(ch0_views, prior_st[0].prev_coeffs, coeff_counts, target_kbps, sr, level, false, num_channels, priority0,
                                      &prior_st[0].prev_priority, &band_tags, &prior_st[0].prev_band_tag);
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

    for (int i = pan_start; i < band_count; ++i) {   
        priority0[i] = 0.0f;
        energy0[i] = 0.0f;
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
        if (i >= pan_start) bits0[i] = 0;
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
    sbr_analyze_into(ch0_bands, active0, sbr_end, band_count, SBR_W0, SBR_W1, sbr,
                     pan_start, &left_coeffs, &right_coeffs);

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
            full_scale0[i] = qres0.scale_idx[i];
        }
        if (stereo && active1[i]) {
            ++active_count1;
            full_scale1[i] = qres1.scale_idx[i];
        }
    }

    auto& payload_writer = ws.payload_writer;
    payload_writer.reset(20480);

    const auto write_mask = [&](size_t source_count, const auto& is_included,
                                const auto& get_value,
                                const auto& get_previous,
                                const HuffEnc<16>& htbl,
                                char dump_tag,
                                bool prediction_available) {
        (void)dump_tag;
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
                          [&](int nibble) { raw_cost += htbl.len[nibble]; });
            visit_nibbles(
                [&](size_t idx) { return get_value(idx) ^ get_previous(idx); },
                [&](int nibble) { predicted_cost += htbl.len[nibble]; });
            const bool use_xor = (predicted_cost < raw_cost);
            payload_writer.write_bits_masked(use_xor ? 1u : 0u, 1);
            visit_nibbles(
                [&](size_t idx) { return get_value(idx) ^ (use_xor && get_previous(idx)); },
                [&](int nibble) {
#ifdef WHA_DUMP
                    std::fprintf(stats_file(), "%c %d\n", dump_tag, nibble);
#endif
                    payload_writer.write_bits_masked(htbl.code[nibble], htbl.len[nibble]);
                });
        } else {
            if (all_zero) {
                payload_writer.write_bits_masked(1u, 1);
                return;
            }
            payload_writer.write_bits_masked(0u, 1);
            visit_nibbles(
                get_value,
                [&](int nibble) {
#ifdef WHA_DUMP
                    std::fprintf(stats_file(), "%c %d\n", dump_tag, nibble);
#endif
                    payload_writer.write_bits_masked(htbl.code[nibble], htbl.len[nibble]);
                });
        }
    };

    const auto include_all_bands = [](size_t) { return true; };
    const size_t mask_band_count = (pan_start < band_count)
        ? static_cast<size_t>(pan_start) : mode_ms.size();
    write_mask(mask_band_count, include_all_bands,
               [&](size_t i) { return mode_ms[i] != 0; },
               [&](size_t i) { return pred_state.prev_mode_ms[i] != 0; },
               g_param_huff.mode_ms, 'M', can_state_pred);
    write_mask(mask_band_count, include_all_bands,
               [&](size_t i) { return active0[i] != 0; },
               [&](size_t i) { return pred_state.prev_active0[i] != 0; },
               g_param_huff.active, 'A', can_state_pred);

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
                   g_param_huff.active, 'A', can_state_pred);
    }

    const auto write_scales_channel = [&](const std::vector<uint8_t>& active,
                                          const std::vector<uint32_t>& full_scale,
                                          int active_count,
                                          int ch) {
        if (active_count == 0) return;
        constexpr int STACK = 64;
        uint32_t stack_code[SCALE_MODES][STACK];
        uint8_t  stack_len[SCALE_MODES][STACK];
        std::vector<uint32_t> heap_code;
        std::vector<uint8_t>  heap_len;
        uint32_t* code[SCALE_MODES];
        uint8_t*  len[SCALE_MODES];
        if (active_count > STACK) {
            heap_code.resize(static_cast<size_t>(active_count) * SCALE_MODES);
            heap_len.resize(heap_code.size());
        }
        for (int m = 0; m < SCALE_MODES; ++m) {
            code[m] = active_count > STACK ? heap_code.data() + m * active_count : stack_code[m];
            len[m]  = active_count > STACK ? heap_len.data() + m * active_count : stack_len[m];
        }

        const auto& prev_sc = ch ? pred_state.prev_scale1 : pred_state.prev_scale0;
#ifdef WHA_DUMP
        std::fprintf(stats_file(), "R %d %d", active_count, band_count);
        for (int i = 0; i < band_count; ++i)
            if (active[i]) std::fprintf(stats_file(), " %u %d %d %d", full_scale[i],
                                        pred_state.has_scale(ch, i) ? static_cast<int>(prev_sc[i]) : -1, i,
                                        scale_bits(i, band_count));
        std::fprintf(stats_file(), "\n");
#endif
        AdaptiveState ac[SCALE_MODES];
        ScaleTrend trend;
        int cost[SCALE_MODES] = {};
        int pos = 0;
        int prev_f = 0, prev_f_bits = QUANT_BITS_MAX, prev_f_band = 0;
        for (int i = 0; i < band_count; ++i) {
            if (!active[i]) continue;
            const int bits = scale_bits(i, band_count);
            const int idx = static_cast<int>(full_scale[i]);
            const bool hp = pred_state.has_scale(ch, i);
            const int pt = hp ? static_cast<int>(prev_sc[i]) : 0;
            for (int m = 0; m < SCALE_MODES; ++m) {
                if (!hp && pos == 0) {
                    code[m][pos] = static_cast<uint32_t>(idx);
                    len[m][pos] = static_cast<uint8_t>(bits);
                } else {
                    const int p = hp ? trend.predict(SCALE_WEIGHT[m], pt, bits)
                                     : wpt_gain_pred_idx(prev_f, prev_f_bits, prev_f_band, bits, i, band_count);
                    const uint32_t v = zigzag_encode(idx - p);
                    const int sym = SCALE_BUCKETS.sym[v];
                    const int xb = SCALE_BUCKETS.extra[sym];
                    const auto& h = g_param_huff.scale[m][ac[m].ctx(SCALE_CTX)];
                    code[m][pos] = (static_cast<uint32_t>(h.code[sym]) << xb) | (v - SCALE_BUCKETS.base[sym]);
                    len[m][pos] = static_cast<uint8_t>(h.len[sym] + xb);
                    ac[m].update(v);
                }
                cost[m] += len[m][pos];
            }
            if (hp) trend.update(idx, pt, bits);
            prev_f = idx;
            prev_f_bits = bits;
            prev_f_band = i;
            ++pos;
        }
        for (int i = 0; i < active_count; ++i)
            payload_writer.write_bits_masked(code[best][i], len[best][i]);
    };

        int best = 1;
        if (active_count > 1) {
            const int c1 = 1 + cost[1];
            const int c0 = 2 + cost[0];
            const int c2 = 2 + cost[2];
            int best_tot = c1;
            if (c0 < best_tot) { best_tot = c0; best = 0; }
            if (c2 < best_tot) { best_tot = c2; best = 2; }
            if (best == 1)      payload_writer.write_bits_masked(0u, 1);
            else if (best == 0) payload_writer.write_bits_masked(0b10u, 2);
            else                payload_writer.write_bits_masked(0b11u, 2);
        }
        for (int i = 0; i < active_count; ++i)
            payload_writer.write_bits_masked(code[best][i], len[best][i]);
    };

    write_scales_channel(active0, full_scale0, active_count0, 0);
    if (stereo)
        write_scales_channel(active1, full_scale1, active_count1, 1);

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

    const auto decide_band_dispatch = [&](int bbits, const std::vector<int32_t>& qv, int& k_rice) -> uint8_t {
        if (bbits == 1) return decide_band_1bit(qv);
        if (bbits == 2 && !qv.empty()) {
            const size_t n = qv.size();
            const int32_t* p = qv.data();
            uint32_t oor2 = 0, oor1 = 0;
            for (size_t k = 0; k < n; ++k) {
                const uint32_t u2 = static_cast<uint32_t>(p[k] + 2);
                const uint32_t u1 = static_cast<uint32_t>(p[k] + 1);
                oor2 |= (u2 > 4u);
                oor1 |= (u1 > 2u);
            }
            if (!oor1) return decide_band_1bit(qv);
            if (!oor2) {
                int b2 = 0;
                return decide_band_pair25_cost(p, n, b2);
            }
        }
        return decide_band_fast(qv, k_rice);
    };

    for (int i = 0; i < band_count; ++i) {
        if (active0[i]) {
            int k_rice = 0;
            uint8_t mode = decide_band_dispatch(bits0[i], qres0.quantized_per_level[i], k_rice);
            k_rice0[i] = k_rice;
            mode0[i]   = mode;
            k_sub_vals0.push_back((uint32_t)mode);
        }
        if (stereo && active1[i]) {
            int k_rice = 0;
            uint8_t mode = decide_band_dispatch(bits1[i], qres1.quantized_per_level[i], k_rice);
            k_rice1[i] = k_rice;
            mode1[i]   = mode;
            k_sub_vals1.push_back((uint32_t)mode);
        }
    }

    const auto kidx_list_cost = [&](const uint8_t hist[23], uint32_t present, size_t n,
                                    int& slot_out, bool& packed4_out) -> size_t {
        int huff_total_bits = 0;
        const int slot = select_best_kidx_slot_hist(hist, present, huff_total_bits);
        const size_t slot_cost = static_cast<size_t>(huff_total_bits);
        const bool can_pack4 = (present < (1u << 16));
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
#ifdef WHA_DUMP
        std::fprintf(stats_file(), "K %zu", n);
        for (size_t i = 0; i < n; ++i) std::fprintf(stats_file(), " %u", vals[i]);
        std::fprintf(stats_file(), "\n");
#endif
        if (slot == 0) {
            payload_writer.write_bits_masked(packed4 ? 1u : 0u, 4);
            if (packed4) {
                for (size_t i = 0; i < n; ++i)
                    payload_writer.write_bits_masked(vals[i], 4);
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

        uint8_t raw_hist[23] = {};
        uint32_t raw_present = 0;
        for (uint32_t value : values) {
            if (value <= 22u) {
                ++raw_hist[value];
                raw_present |= (1u << value);
            }
        }
        int raw_slot = 0;
        bool raw_pack4 = false;
        const size_t raw_list_cost = kidx_list_cost(raw_hist, raw_present, values.size(), raw_slot, raw_pack4);

        uint8_t chg_hist[23] = {};
        uint32_t chg_present = 0;
        uint32_t chg_vals_buf[64];
        uint8_t  chg_bits_buf[64];
        std::vector<uint32_t> chg_vals_heap;
        std::vector<uint8_t>  chg_bits_heap;
        uint32_t* chg_vals = chg_vals_buf;
        uint8_t*  chg_bits = chg_bits_buf;
        if (values.size() > 64) {
            chg_vals_heap.resize(values.size());
            chg_bits_heap.resize(values.size());
            chg_vals = chg_vals_heap.data();
            chg_bits = chg_bits_heap.data();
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
                const bool same = (previous_modes[band] == value);
                chg_bits[valid_count++] = same ? 0u : 1u;
                if (same) continue;
            }
            chg_vals[changed_count++] = value;
            if (value <= 22u) {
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

        const bool can_all_same = (valid_count == values.size()) && (valid_count <= 7);
        const bool is_all_same  = can_all_same && (changed_count == 0);
        const size_t mask_cost = is_all_same
            ? 1u
            : ((can_all_same ? 1u : 0u) + valid_count);

        const size_t predicted_cost = 1 + mask_cost + chg_list_cost;
        const size_t unpredicted_cost = 1 + raw_list_cost;
        const bool use_prediction = (predicted_cost < unpredicted_cost);
        payload_writer.write_bits_masked(use_prediction ? 1u : 0u, 1);
        if (!use_prediction) {
            write_kidx_list(values.data(), values.size(), raw_slot, raw_pack4);
            return;
        }
        if (can_all_same) {
            payload_writer.write_bits_masked(is_all_same ? 1u : 0u, 1);
            if (is_all_same) return;
        }
        for (size_t k = 0; k < valid_count; ++k)
            payload_writer.write_bits_masked(chg_bits[k], 1);
        if (changed_count > 0)
            write_kidx_list(chg_vals, changed_count, chg_slot, chg_pack4);
    };

    write_k_sub_modes(k_sub_vals0, [&](int i) { return active0[i]; },
                      pred_state.k_valid0, pred_state.prev_k_sub0);
    if (stereo)
        write_k_sub_modes(k_sub_vals1, [&](int i) { return active1[i]; },
                          pred_state.k_valid1, pred_state.prev_k_sub1);

    auto write_wpt_band = [&](uint8_t m, const std::vector<int32_t>& qv, int k_rice) {
        if (m == 0) {
            write_huffman_pair_vec(payload_writer, qv);
        } else if (m <= 3) {
            write_huffman_quad_vec(payload_writer, qv, m - 1);
        } else if (m == 4) {
            write_huffman_span_quad_vec(payload_writer, qv);
        } else if (m <= 7) {
            write_huffman_pair25_vec(payload_writer, qv, m - 5);
        } else if (m == 8) {
            write_huffman_pair49_vec(payload_writer, qv, 0);
        } else if (m == 9) {
            write_wpt_huff_vec(payload_writer, qv, 0);
        } else if (m == 10) {
            write_huffman_pair49_vec(payload_writer, qv, 1);
        } else if (m == 11) {
            write_huffman_span_pair25_vec(payload_writer, qv);
        } else if (m <= 18) {
            rice_encode_signed(payload_writer, qv.data(), qv.size(), k_rice);
        } else {
            write_wpt_huff_vec(payload_writer, qv, m - 18);
        }
    };

    for (int i = 0; i < band_count; ++i) {
        if (!active0[i]) continue;
        write_wpt_band(mode0[i], qres0.quantized_per_level[i], k_rice0[i]);
    }
    if (stereo) {
        for (int i = 0; i < band_count; ++i) {
            if (!active1[i]) continue;
            write_wpt_band(mode1[i], qres1.quantized_per_level[i], k_rice1[i]);
        }
    }

    auto& is_indices = ws.is_indices;
    is_indices.clear();
    if (use_is) {
        for (int i = 0; i < band_count; ++i) if (is_band[i]) is_indices.push_back(i);
    }
    auto& sbr_indices = ws.sbr_indices;
    sbr_indices.clear();
    if (sbr_end > 0) {
        for (int i = 0; i < sbr_end; ++i) if (!active0[i]) sbr_indices.push_back(i);
    }

    std::array<int8_t, 4> is_coeff_q[64];
    if (!is_indices.empty()) {
        for (int i : is_indices) {
            const int bits = get_r_bits(i);
            if (is_use_segmented[i]) {
                for (int s = 0; s < 4; ++s)
                    is_coeff_q[i][s] = static_cast<int8_t>(std::clamp(quantize_r_centered(is_r_vals[i][s], bits), IS_TBL_LO, IS_TBL_HI));
            } else {
                is_coeff_q[i].fill(static_cast<int8_t>(std::clamp(quantize_r_centered(is_r_vals[i][0], bits), IS_TBL_LO, IS_TBL_HI)));
            }
        }
    }

    if (!is_indices.empty() || !sbr_indices.empty()) {
        BacEnc<BitWriterMSB> bac(payload_writer);
        if (!is_indices.empty()) {
            cabac_encode_is(bac, cabac, is_indices, is_use_segmented,
                            is_coeff_q, is_inv_flags.data(), pan_start,
                            can_cell_pred, pred_state);
        }
        if (!sbr_indices.empty()) {
            sbr_write_cabac(bac, cabac, sbr, sbr_indices, can_cell_pred, pred_state);
        }
        bac.finish();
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
    if (!is_indices.empty()) {
        cabac_update_is_ema(pred_state, is_indices, is_use_segmented,
                            is_coeff_q, is_inv_flags.data(), pan_start, can_cell_pred);
    }
    for (int i = 0; i < band_count; ++i) {
        if (!is_band[i])
            continue;
        std::array<uint8_t, 4> inv{};
        if (is_use_segmented[i]) {
            for (int segment = 0; segment < 4; ++segment)
                inv[segment] = (i < pan_start && is_inv_flags[i][segment]) ? 1 : 0;
        } else {
            inv.fill((i < pan_start && is_inv_flags[i][0]) ? 1 : 0);
        }
        pred_state.set_is(i, is_coeff_q[i], inv, block_index);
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

    std::vector<uint8_t> metadata_chunk;
    if (!opts.tags.empty() || !opts.cover_files.empty()) {
        std::vector<std::pair<std::string, std::string>> all_tags = opts.tags;
        for (const auto& cover_path : opts.cover_files) {
            std::string b64 = wha_tags::encode_picture_file_base64(cover_path, 3, "");
            all_tags.emplace_back("METADATA_BLOCK_PICTURE", std::move(b64));
        }
        metadata_chunk = wha_tags::build_whatags_chunk(all_tags, "WHA 4.0");
        coding_flags |= wha_tags::FLAG_HAS_METADATA;
    }

    StreamBlockWriter writer(opts.output_file);
    writer.write_header(coding_flags, SBR_W0, SBR_W1, sr, num_channels,
                        0u, target_kbps, (uint32_t)total_frames);
    if (!metadata_chunk.empty()) {
        writer.file.write(reinterpret_cast<const char*>(metadata_chunk.data()),
                          static_cast<std::streamsize>(metadata_chunk.size()));
    }

    PWPT wpt;
    PredContext pred_ctx;
    CabacState cabac;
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
                        const size_t before = audio_buffer.size();
                        pow_enc->flush(audio_buffer);
                        if (audio_buffer.size() > before) continue;
                    }
                }
                break;
            }
            drwav_uint64 frames_read = drwav_read_pcm_frames_f32(
                &wav, opts.read_buffer, read_chunk.data());
            if (frames_read == 0) { eof = true; continue; }
            if (!opts.speed_mode) {
                pow_enc->process(read_chunk.data(), (size_t)frames_read, audio_buffer);
            } else {
                const size_t n_fl = (size_t)frames_read * (size_t)num_channels;
                const size_t old_sz = audio_buffer.size();
                audio_buffer.resize(old_sz + n_fl);
                std::memcpy(audio_buffer.data() + old_sz, read_chunk.data(), n_fl * sizeof(float));
            }
        }
    };

    ensure_data_available(2048);

    while (current_pos < (int)total_frames) {
        if (opts.max_blocks > 0 && writer.block_count >= opts.max_blocks) break;

        int analyze_len = std::min(2048, (int)total_frames - current_pos);
        ensure_data_available(current_pos + analyze_len);
        if ((int)(buffer_start + (audio_buffer.size() - audio_head) / num_channels) <= current_pos) break;

        size_t offset = audio_head + (current_pos - (int)buffer_start) * num_channels;

        bool is_transient;
        if      (opts.block_mode == 1) is_transient = false;
        else if (opts.block_mode == 2) is_transient = true;
        else {
            size_t need_an = (size_t)analyze_len * num_channels;
            if (analyze_buf.size() != need_an) analyze_buf.resize(need_an);
            if (offset + need_an <= audio_buffer.size()) {
                std::memcpy(analyze_buf.data(), audio_buffer.data() + offset, need_an * sizeof(float));
            } else {
                size_t avail = audio_buffer.size() - offset;
                if (avail > 0) std::memcpy(analyze_buf.data(), audio_buffer.data() + offset, avail * sizeof(float));
                std::memset(analyze_buf.data() + avail, 0, (need_an - avail) * sizeof(float));
            }
            is_transient = detect_transient_block_stereo(analyze_buf, num_channels);
        }

        int block_size, right_overlap, level;
        if (is_transient) { block_size = 1024; right_overlap = (int)(48 * overlap_factor); level = 4; }
        else              { block_size = 2048; right_overlap = (int)(96 * overlap_factor); level = 5; }

        int left_overlap = (prev_block_size == 2048)
            ? (int)(96 * overlap_factor)
            : (int)(48 * overlap_factor);
        if (writer.block_count == 0) left_overlap = 0;
        int hop = block_size - right_overlap;

        ensure_data_available(current_pos + block_size);

        size_t need_blk = (size_t)block_size * num_channels;
        if (block.size() != need_blk) block.resize(need_blk);

        size_t offset_block = audio_head + (current_pos - (int)buffer_start) * num_channels;
        size_t avail_block = (offset_block < audio_buffer.size()) ? (audio_buffer.size() - offset_block) : 0;
        const std::vector<float>& window = get_window(block_size, left_overlap, right_overlap);
        const float* __restrict wp = window.data();
        float* __restrict bp = block.data();
        const int mid_start = left_overlap;
        const int mid_end   = block_size - right_overlap;
        if (__builtin_expect(avail_block >= need_blk, 1)) {
            const float* __restrict src = audio_buffer.data() + offset_block;
            if (num_channels == 2) {
                for (int i = 0; i < mid_start; ++i) {
                    const float w = wp[i];
                    bp[i * 2] = src[i * 2] * w;
                    bp[i * 2 + 1] = src[i * 2 + 1] * w;
                }
                if (mid_end > mid_start)
                    std::memcpy(bp + (size_t)mid_start * 2, src + (size_t)mid_start * 2,
                                (size_t)(mid_end - mid_start) * 2 * sizeof(float));
                for (int i = mid_end; i < block_size; ++i) {
                    const float w = wp[i];
                    bp[i * 2] = src[i * 2] * w;
                    bp[i * 2 + 1] = src[i * 2 + 1] * w;
                }
            } else {
                for (int i = 0; i < mid_start; ++i) bp[i] = src[i] * wp[i];
                if (mid_end > mid_start)
                    std::memcpy(bp + mid_start, src + mid_start,
                                (size_t)(mid_end - mid_start) * sizeof(float));
                for (int i = mid_end; i < block_size; ++i) bp[i] = src[i] * wp[i];
            }
        } else {
            if (avail_block > 0)
                std::memcpy(bp, audio_buffer.data() + offset_block, avail_block * sizeof(float));
            std::memset(bp + avail_block, 0, (need_blk - avail_block) * sizeof(float));
            if (num_channels == 2) {
                for (int i = 0; i < mid_start; ++i) { bp[i * 2] *= wp[i]; bp[i * 2 + 1] *= wp[i]; }
                for (int i = mid_end; i < block_size; ++i) { bp[i * 2] *= wp[i]; bp[i * 2 + 1] *= wp[i]; }
            } else {
                for (int i = 0; i < mid_start; ++i) bp[i] *= wp[i];
                for (int i = mid_end; i < block_size; ++i) bp[i] *= wp[i];
            }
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
            block_is_full, block_index, pred_ctx, cabac, ws, writer, !is_transient, header_is_full);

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

#ifdef WHA_DUMP
    cabac_dump_obs(stats_file());
#endif

    uint32_t frames_out = (opts.max_blocks > 0 && writer.block_count >= opts.max_blocks)
                          ? 0u : (uint32_t)total_frames;

    writer.flush();
    writer.write_header(coding_flags, SBR_W0, SBR_W1, sr, num_channels,
                        writer.block_count, target_kbps, frames_out);
    writer.file.close();

    std::cout << "Saved container v30/block v44 to " << opts.output_file << " ("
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
    stats.total_file_bytes = 32 + metadata_chunk.size()
                           + static_cast<size_t>(writer.block_count) * 2
                           + writer.total_payload_bytes;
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