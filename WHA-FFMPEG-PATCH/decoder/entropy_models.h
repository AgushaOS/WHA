#pragma once
#include <cstdint>
#include <algorithm>
#include "entropy_tables.h"
#include "precision.h"

inline constexpr int HUFF_CTX      = 9;
inline constexpr int HUFF_FIRST    = 8;
inline constexpr int SCALE_MODES   = 3;
inline constexpr int SCALE_SYMS    = 46;
inline constexpr int HUFF_LONG_LEN = 10;

struct BucketMap {
    uint8_t  sym[512];
    uint16_t base[48];
    uint8_t  extra[48];
    constexpr explicit BucketMap(int direct) : sym{}, base{}, extra{} {
        int s = 0, v = 0;
        for (; s < direct; ++s, ++v) { base[s] = static_cast<uint16_t>(v); extra[s] = 0; sym[v] = static_cast<uint8_t>(s); }
        for (int e = 1; v < 512; ++e)
            for (int r = 0; r < 2 && v < 512; ++r, ++s) {
                base[s] = static_cast<uint16_t>(v);
                extra[s] = static_cast<uint8_t>(e);
                for (int i = 0; i < (1 << e) && v < 512; ++i) sym[v++] = static_cast<uint8_t>(s);
            }
    }
};
inline constexpr BucketMap SCALE_BUCKETS(32);

struct CtxMap {
    uint8_t ctx[97];
    constexpr explicit CtxMap(const int (&edges)[7]) : ctx{} {
        for (int a = 0; a <= 96; ++a) {
            int c = 0;
            for (int e : edges) c += (a >= e);
            ctx[a] = static_cast<uint8_t>(c);
        }
    }
};
inline constexpr int SCALE_EDGES[7] = { 3, 6, 10, 15, 22, 32, 48 };
inline constexpr CtxMap SCALE_CTX(SCALE_EDGES);

struct AdaptiveState {
    int avg = -1;
    inline int ctx(const CtxMap& m) const { return avg < 0 ? HUFF_FIRST : m.ctx[avg]; }
    inline void update(uint32_t v) {
        const int c = v > 96u ? 96 : static_cast<int>(v);
        avg = avg < 0 ? c : (avg * 3 + c) >> 2;
    }
};

struct ScaleTrend {
    int s = 0;
    int bits = QUANT_BITS_MAX;
    bool first = true;
    inline int predict(int weight, int prev_time, int cur_bits) const {
        const int t = first ? 0 : rebits(s, bits, cur_bits);
        return std::clamp(prev_time + ((weight * t + 4) >> 3), 0, (1 << cur_bits) - 1);
    }
    inline void update(int idx, int prev_time, int cur_bits) {
        const int dt = idx - prev_time;
        s = first ? dt : (rebits(s, bits, cur_bits) + dt) >> 1;
        bits = cur_bits;
        first = false;
    }
};
inline constexpr int SCALE_WEIGHT[SCALE_MODES] = { 0, 4, 8 };

template <int N>
struct HuffEnc {
    uint16_t code[N] = {};
    uint8_t  len[N] = {};
    void build(const uint8_t (&l)[N]) {
        uint32_t next = 0;
        for (int b = 1; b <= 16; ++b) {
            for (int s = 0; s < N; ++s)
                if (l[s] == b) code[s] = static_cast<uint16_t>(next++);
            next <<= 1;
        }
        for (int s = 0; s < N; ++s) len[s] = l[s];
    }
};

template <int BITS>
struct HuffDec {
    uint16_t e[1 << BITS] = {};
    template <int N>
    void build(const uint8_t (&l)[N]) {
        HuffEnc<N> enc;
        enc.build(l);
        for (int s = 0; s < N; ++s) {
            if (!l[s]) continue;
            const int first = enc.code[s] << (BITS - l[s]);
            for (int i = 0; i < (1 << (BITS - l[s])); ++i)
                e[first + i] = static_cast<uint16_t>(s | (l[s] << 8));
        }
    }
};
