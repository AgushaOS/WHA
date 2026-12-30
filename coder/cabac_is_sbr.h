#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <array>
#include <vector>
#include <algorithm>
#include <climits>
#include "precision.h"
#include "pred_state.h"

inline constexpr int CABAC_CTX_INV_HDR  = 0;                       
inline constexpr int CABAC_CTX_INV_BIT  = CABAC_CTX_INV_HDR  + 2;  
inline constexpr int CABAC_CTX_ISR_HDR  = CABAC_CTX_INV_BIT  + 72; 
inline constexpr int CABAC_CTX_ISR_NZ   = CABAC_CTX_ISR_HDR  + 12; 
inline constexpr int CABAC_CTX_ISR_SGN  = CABAC_CTX_ISR_NZ   + 192;
inline constexpr int CABAC_CTX_ISR_MAG  = CABAC_CTX_ISR_SGN  + 72; 
inline constexpr int CABAC_CTX_ISR_REM  = CABAC_CTX_ISR_MAG  + 160;
inline constexpr int CABAC_CTX_SN_HDR   = CABAC_CTX_ISR_REM  + 16; 
inline constexpr int CABAC_CTX_SN_BIT   = CABAC_CTX_SN_HDR   + 1;  
inline constexpr int CABAC_CTX_SR_HDR   = CABAC_CTX_SN_BIT   + 8;  
inline constexpr int CABAC_CTX_SR_NZ    = CABAC_CTX_SR_HDR   + 12; 
inline constexpr int CABAC_CTX_SR_SGN   = CABAC_CTX_SR_NZ    + 48; 
inline constexpr int CABAC_CTX_SR_MAG   = CABAC_CTX_SR_SGN   + 16; 
inline constexpr int CABAC_CTX_SR_EG    = CABAC_CTX_SR_MAG   + 240;
inline constexpr int CABAC_CTX_SH_HDR   = CABAC_CTX_SR_EG    + 40; 
inline constexpr int CABAC_CTX_SH_EQF   = CABAC_CTX_SH_HDR   + 2;  
inline constexpr int CABAC_CTX_SH_EQT   = CABAC_CTX_SH_EQF   + 4;  
inline constexpr int CABAC_CTX_SH_EQZ   = CABAC_CTX_SH_EQT   + 4;  
inline constexpr int CABAC_CTX_SH_TREE  = CABAC_CTX_SH_EQZ   + 2;  
inline constexpr int CABAC_NUM_CTX      = CABAC_CTX_SH_TREE  + 60; 

inline constexpr int cabac_idx_inv_bit(int seg, int pi, int pin, int pb, int eib) {
    return CABAC_CTX_INV_BIT + ((((seg * 2 + pi) * 2 + pin) * 3 + pb) * 3 + eib);
}
inline constexpr int cabac_idx_isr_nz(int m, int seg, int prev_nz, int vb, int ob) {
    return CABAC_CTX_ISR_NZ + ((((m * 2 + seg) * 2 + prev_nz) * 4 + vb) * 3 + ob);
}
inline constexpr int cabac_idx_isr_sgn(int m, int seg, int ob, int pv_side) {
    return CABAC_CTX_ISR_SGN + (((m * 2 + seg) * 3 + ob) * 3 + pv_side);
}
inline constexpr int cabac_idx_isr_mag(int m, int seg, int vb, int k) {
    return CABAC_CTX_ISR_MAG + (((m * 2 + seg) * 4 + vb) * 5 + (k < 4 ? k : 4));
}
inline constexpr int cabac_idx_isr_rem(int m, int k) {
    return CABAC_CTX_ISR_REM + m * 4 + (k < 3 ? k : 3);
}
inline constexpr int cabac_idx_sn_bit(int hn, int prev_n, int hi) {
    return CABAC_CTX_SN_BIT + (hn * 2 + prev_n) * 2 + hi;
}
inline constexpr int cabac_idx_sr_nz(int m, int prec, int ab) {
    return CABAC_CTX_SR_NZ + (m * 2 + prec) * 6 + ab;
}
inline constexpr int cabac_idx_sr_sgn(int m, int prec, int pv_side) {
    return CABAC_CTX_SR_SGN + (m * 2 + prec) * 2 + pv_side;
}
inline constexpr int cabac_idx_sr_mag(int m, int prec, int ab, int k) {
    return CABAC_CTX_SR_MAG + (((m * 2 + prec) * 6 + ab) * 5 + (k < 4 ? k : 4));
}
inline constexpr int cabac_idx_sr_eg(int m, int prec, int k) {
    return CABAC_CTX_SR_EG + (m * 2 + prec) * 5 + (k < 4 ? k : 4);
}
inline constexpr int cabac_idx_sh_tree(int node, int fb, int tb) {
    return CABAC_CTX_SH_TREE + ((node - 1) * 2 + fb) * 2 + tb;
}

inline constexpr uint16_t CABAC_INIT_PROB[CABAC_NUM_CTX] = {
     857, 3141,  265,  540, 1279,  276,  807,  527,  131,  566, 1027,  558, 1819, 3520,  428, 1656,
     568,  127,  987, 1766, 2048,  675, 1444, 2048,  669,  302, 2048, 1189, 2640, 2048, 1427, 3976,
    2048, 1851, 1229, 2048, 1944, 3298,  350,  779, 1464,  101,  815, 1112,  256, 1096, 1372,  652,
    1226, 2834,  203, 1092, 1119,  580, 1131, 1200,  634,  915, 2563,  795,  874,  920,  908, 1305,
    1549,  842, 1517, 3747,  823, 1298,  673, 1069, 1215, 2016,  435, 2965, 1669, 2123, 1989, 2803,
    2704, 2333, 1248, 2048, 2048, 2048, 2078, 1830, 2036, 2417, 2231, 2402, 3290, 2501, 1946,  975,
    2048, 2048, 2343, 1959, 2054, 2643, 2270, 2592, 3226, 2812, 3061, 2518, 1940, 2986, 3038, 1674,
    2554, 3095, 2930, 2998, 3210, 3178, 2983, 2607, 2836, 2048, 3878, 2353, 2300, 3178, 3028, 2984,
    3204, 3127, 3165, 3540, 2990, 3093, 2468,  246,  551, 2628, 2170, 1079, 2766, 3311, 1527, 3550,
    3666, 3322, 1476, 1845, 1766, 2796, 2866, 2312, 3216, 3478, 2661, 2919, 3693, 3284, 2465,  307,
     643, 2699, 2024, 1698, 2607, 2422, 2748, 3143, 3911, 2213, 2727, 1726, 2034, 2993, 2633, 2584,
    2965, 2954, 2856, 3415, 2720, 3265, 1035,  387,  938, 1870, 1497, 1564, 2010, 1698, 1517, 2381,
    2048, 2512, 2452, 2206, 2395, 2555, 2276, 2539, 2444, 2486, 2444, 2472, 3997, 2376,  986,  802,
     535, 3101, 2736, 2763, 3042, 2551, 2792, 2690, 2594, 2594, 2484, 1711, 1788, 3103, 2868, 2912,
    3199, 2950, 3070, 3299, 3083, 3250, 2304,  529, 2331, 2928, 2365, 2883, 2786, 2975, 3368, 3482,
    3937, 2048, 2751, 1537, 2631, 2978, 2285, 2872, 3350, 2787, 3270, 3763, 3852, 3750, 1651,  326,
    1378, 3048, 2452, 2892, 3356, 2352, 3414, 3840, 2607, 3823, 2702, 1327, 2183, 3082, 2689, 3013,
    3275, 2865, 3235, 3668, 2324, 3544, 2048, 1585, 2048, 2048, 2207, 2048, 2048, 2845, 2048, 2048,
    1016, 2048, 2048, 1845, 2048, 2048, 2367, 2048, 2026,   53,  342, 1317, 1039,  506, 2814, 1344,
    1494,  220,  554,  696, 1617, 1479, 1184, 3180, 2126, 3179,  765, 1532,  989, 1837, 1688, 1578,
    3060, 2036, 2368,  666,  920,  770, 1625, 1707, 1464, 3158, 2358, 2473,  672, 1134,  738, 2489,
    2346, 1655, 3427, 2875, 2727, 1218, 1464, 1187, 2247, 1921, 1512, 2568, 2312, 2100,  419,  361,
     551, 1496, 1804,  892,  661,  979,  695,  957, 1737, 1332, 1295, 1530, 1047, 1468, 3014,   89,
    2048, 2048,  943,  970,  821, 1112,  689, 1587, 1082,  672,  559,  362, 2075, 1441,  892,  599,
     917, 3142, 2884, 1832,  567,  197,  829, 1214, 1794, 1618, 1286, 1516, 1373, 1392, 1362,  895,
    2451, 2468, 2390, 1815, 1517, 3180, 3660, 3412, 3179, 2067, 1099, 1643, 1658, 1576, 1115, 1897,
    1858, 1725, 1554, 1377, 2157, 2049, 1871, 1875, 1698, 2896, 2981, 2799, 3022, 2513, 1281, 1166,
    1192, 1226,  736, 1411, 1427, 1569, 1308, 1103, 1705, 1881, 2064, 1687, 1637, 2443, 2915, 3741,
    3752, 2031, 1358, 1276, 1496, 1932, 1711, 1926, 1591, 1348, 1396, 1382, 2143, 1882, 1642, 1377,
    1059, 2521, 2870, 2885, 2508, 1117,  553,  709, 1005, 1498, 1539, 1474, 1402, 1566, 1370, 1468,
    2459, 2154, 1999, 1944, 1593, 3388, 3237, 2728, 2730, 2380, 1056, 1189, 1372, 1836, 1714, 1810,
    1376, 1190, 1327, 1391, 2224, 1827, 1654, 1500, 1595, 2918, 2917, 2186, 2129, 1316, 2048, 2048,
    2048, 2048, 2086, 3098, 2551, 2805, 1836, 1832, 3329, 2031, 1795,  867,  798,  862, 2205,  194,
     582, 2783, 3496, 1022, 1082, 3757, 3771,  161, 1476, 2599, 2508, 1150,  587, 4047, 4080, 4056,
     496, 3359, 2048, 3667, 3307, 3466, 3460, 3083, 2780, 3438, 1636, 2098, 1929, 1318, 1069, 3739,
    3460, 3628, 3516, 3230, 3375, 2284, 2177, 2561, 2721, 2672, 2563, 3346, 1137, 3510, 3616, 3529,
    3578, 3734, 2299, 2853, 2747, 2751, 3124, 3097, 3118, 3219, 3254, 3327, 3476,  425, 1647, 2069,
    2697, 2346, 2201,  760, 1378, 1334, 1456,  636, 1374, 1313, 1564,  776, 2088,  955, 1963, 2136,
    2157, 3485, 2049, 2932, 2719, 2819, 3000, 3411, 2410, 2156, 2068, 2481, 2965, 2758, 2490, 2332,
    2240, 2636, 3084, 3020, 2788, 2663, 2803, 2850, 3016, 3048, 3072, 3368, 2407, 2419, 2693, 3185,
    3602,  612, 2159, 3073, 2880, 2769,  276, 1024, 2049, 3044, 3298,  813, 1705, 2246, 3087, 3166,
    1115, 2188, 3030, 3484, 3167, 1600, 2805, 3135, 3322, 3074, 1244, 3027, 3404, 1738, 2867, 3330,
    3291, 3321, 3296, 3369, 2884, 2647, 2701, 2653, 2830, 3079, 2907, 2883, 2939, 2770, 3318, 3190,
    3189, 3194, 3145, 3515, 3426, 3505, 3518, 3571, 3325, 3260, 3483, 3559, 3582, 1072, 1528, 1605,
    2465, 2705,  945, 1462, 2233, 2937, 2982, 1467, 1887, 1713, 2400, 2531, 1598, 1773, 1708, 2437,
    2518, 1490, 1940, 2370, 2855, 3193, 1933, 2996, 3197, 3617, 3349, 3536, 3504, 3495, 3582, 3593,
    2871, 2743, 2855, 3107, 3314, 2998, 2873, 2752, 2756, 2912, 3270, 3192, 3105, 3072, 3163, 3500,
    3405, 3495, 3336, 3343, 3616, 3681, 3641, 3728, 3682, 3529, 3371, 2778, 2930, 2069, 1246, 1499,
    2160, 3088, 3237, 1901, 1943, 2020, 2378, 2580, 2206, 2157, 2210, 2559, 2692, 2519, 2332, 2384,
    3091, 3054, 2689, 2334, 2228, 3054, 2782, 2238, 2245, 2516, 2664, 3103, 2260, 1878, 1771, 1907,
    2711, 2392, 2142, 2048, 2210, 2757, 2798, 2542, 2403, 2901, 3256, 2824, 2749, 2952, 3154, 3430,
    2712, 2884, 2908, 3257, 3508, 1229, 2075, 2555, 2621, 2097,  359, 1887, 3376, 3593, 3501, 1600,
    3285, 3719, 3823, 3860, 2513, 3692, 3813, 3799, 3731, 1764, 3281, 3685, 3566, 3464, 1200, 1993,
    3506, 3046, 3106, 3131, 2643, 1298,   89,  562, 3093, 1133,   40, 1489, 2048, 2380, 1808, 1443,
     917,  520, 2528,  689,  423,  128, 2048, 3082, 2382, 1735, 1080, 1478, 3168, 2545, 2553, 2660,
    1606, 3207, 3009, 2046,  937,  298, 3277,  437,  105,  390, 2048, 1093, 1891, 1724, 2752, 2555,
    3580,  712, 2437,  914, 2048,   67, 2343, 1939, 1139, 2945, 2360, 2273, 1677, 2335, 1605, 2324,
    2270, 2503, 1945, 2207, 2352, 2379, 1770, 3358, 3050, 3156, 3105, 1403, 1375, 1946, 2650, 2026,
    1219, 1554, 1713, 2048, 2048, 2048, 2048, 2474, 2874, 3755, 3811,  414,  381, 2344, 3514, 3366,
    2885, 3584, 3835,  322, 1435, 1527, 3594, 3530, 3515, 3772, 3811, 1391, 1252, 2517, 3651,   16,
      16,   16,   39,
};

struct CabacCostLut {
    uint16_t c[513]; 
    CabacCostLut() {
        c[0] = 2560;
        for (int i = 1; i <= 512; ++i) {
            const double v = -std::log2(static_cast<double>(i) / 512.0) * 256.0;
            c[i] = static_cast<uint16_t>(std::lround(v));
        }
    }
    inline uint32_t cost0(uint16_t prob1) const { return c[(4096u - prob1) >> 3]; }
    inline uint32_t cost1(uint16_t prob1) const { return c[prob1 >> 3]; }
    inline uint32_t bit_cost(uint16_t prob1, int bit) const {
        return c[(bit ? static_cast<uint32_t>(prob1) : static_cast<uint32_t>(4096u - prob1)) >> 3];
    }
};
inline const CabacCostLut g_cabac_cost;

inline void cabac_prob_update(uint16_t& p, int bit, int shift) {
    const int pr = static_cast<int>(p);
    const int delta = bit ? ((4096 - pr) >> shift) : -(pr >> shift);
    p = static_cast<uint16_t>(pr + delta);
}

struct CabacState {
    uint16_t prob[CABAC_NUM_CTX] = {};
    bool initialized = false;

    void ensure_init() {
        if (initialized) return;
        initialized = true;
        if (CABAC_INIT_PROB[1] == 0) {
            for (int i = 0; i < CABAC_NUM_CTX; ++i) prob[i] = 2048u;
        } else {
            std::memcpy(prob, CABAC_INIT_PROB, sizeof(prob));
        }
    }
};

#ifdef WHA_DUMP
inline uint64_t g_cabac_obs0[CABAC_NUM_CTX] = {};
inline uint64_t g_cabac_obs1[CABAC_NUM_CTX] = {};
inline void cabac_dump_obs(FILE* f) {
    if (!f) return;
    std::fprintf(f, "CABAC %d", CABAC_NUM_CTX);
    for (int i = 0; i < CABAC_NUM_CTX; ++i)
        std::fprintf(f, " %llu %llu", (unsigned long long)g_cabac_obs0[i], (unsigned long long)g_cabac_obs1[i]);
    std::fprintf(f, "\n");
}
#endif

template <typename WriterT>
struct BacEnc {
    struct OutState {
        WriterT& w;
        int      cache = -1;
        uint32_t pending = 0;
        uint64_t bbuf = 0;
        int      bcnt = 0;

        explicit OutState(WriterT& writer) : w(writer) {}

        inline void flush_local() {
            if (bcnt > 0) {
                w.write_bits_masked(bbuf, bcnt);
                bbuf = 0;
                bcnt = 0;
            }
        }

        inline void put_bits(uint64_t v, int n) {
            if (__builtin_expect(bcnt + n <= 56, 1)) {
                bbuf = (bbuf << n) | v;
                bcnt += n;
            } else {
                w.write_bits_masked(bbuf, bcnt);
                bbuf = v;
                bcnt = n;
            }
        }

        inline void put_ones(uint32_t cnt) {
            if (__builtin_expect(cnt == 0u, 1)) return;
            if (__builtin_expect(cnt <= 32u, 1)) {
                put_bits((1ULL << cnt) - 1ULL, static_cast<int>(cnt));
                return;
            }
            flush_local();
            w.write_ones(cnt);
        }

        inline void put_zeros(uint32_t cnt) {
            if (__builtin_expect(cnt == 0u, 1)) return;
            if (__builtin_expect(cnt <= 32u, 1)) {
                put_bits(0ULL, static_cast<int>(cnt));
                return;
            }
            flush_local();
            while (cnt >= 56u) { w.write_bits_masked(0ULL, 56); cnt -= 56u; }
            if (cnt > 0u) w.write_bits_masked(0ULL, static_cast<int>(cnt));
        }

        inline void propagate_carry() {
            put_bits(1ULL, 1);
            put_zeros(pending);
            pending = 0;
            cache = -1;
        }

        inline void emit_word(uint32_t w32, int nbits) {
            const uint32_t all1 = (nbits == 32) ? 0xFFFFFFFFu : ((1u << nbits) - 1u);
            if (__builtin_expect(w32 == all1, 0)) {
                if (cache >= 0) pending += static_cast<uint32_t>(nbits);
                else put_bits(all1, nbits);
            } else {
                const int tr1 = __builtin_ctz(~w32);
                const int lead = nbits - 1 - tr1;
                if (cache >= 0) {
                    put_bits(0ULL, 1);
                    put_ones(pending);
                    pending = 0;
                }
                if (lead > 0)
                    put_bits(static_cast<uint64_t>(w32 >> (tr1 + 1)), lead);
                cache = 0;
                pending = static_cast<uint32_t>(tr1);
            }
        }

        __attribute__((noinline)) void flush_top32(uint64_t top) {
            if (__builtin_expect((top >> 32) != 0ULL, 0))
                propagate_carry();
            emit_word(static_cast<uint32_t>(top), 32);
        }
    };

    OutState out;
    uint64_t low = 0;        
    uint32_t range = 0x10000u;
    int      low_bits = 0;

    explicit BacEnc(WriterT& writer) : out(writer) {}

    inline void encode_raw(uint16_t prob1, int bit) {
        const uint32_t split = (range * (4096u - static_cast<uint32_t>(prob1))) >> 12;
        low   += bit ? split : 0u;
        range  = bit ? (range - split) : split;
        const int sh = __builtin_clz(range) - 16;
        range    <<= sh;
        low      <<= sh;
        low_bits  += sh;
        if (__builtin_expect(low_bits >= 32, 0)) {
            const int rem = low_bits - 32;
            const int sh_out = 16 + rem;
            out.flush_top32(low >> sh_out);
            low &= (1ULL << sh_out) - 1ULL;
            low_bits = rem;
        }
    }

    inline void encode_p(uint16_t& p, int bit, int shift) {
        const uint16_t pr = p;
        encode_raw(pr, bit);
        const int delta = bit ? ((4096 - static_cast<int>(pr)) >> shift) : -(static_cast<int>(pr) >> shift);
        p = static_cast<uint16_t>(static_cast<int>(pr) + delta);
    }

    inline void encode(CabacState& st, int ctx, int bit, int shift) {
#ifdef WHA_DUMP
        if (bit) ++g_cabac_obs1[ctx]; else ++g_cabac_obs0[ctx];
#endif
        encode_p(st.prob[ctx], bit, shift);
    }

    inline void encode_bypass(int bit) {
        const uint32_t split = range >> 1;
        low   += bit ? split : 0u;
        range  = bit ? (range - split) : split;
        const int sh = (range < 0x8000u) ? 1 : 0;
        range    <<= sh;
        low      <<= sh;
        low_bits  += sh;
        if (__builtin_expect(low_bits >= 32, 0)) {
            const int rem = low_bits - 32;
            const int sh_out = 16 + rem;
            out.flush_top32(low >> sh_out);
            low &= (1ULL << sh_out) - 1ULL;
            low_bits = rem;
        }
    }

    inline void finish() {
        const uint64_t mid = (low + 0x7FFFULL) & ~0x7FFFULL;
        const int n_emit = low_bits + 1; 
        const uint64_t top = mid >> 15;
        if ((top >> n_emit) != 0ULL)
            out.propagate_carry();
        const uint32_t mask = (n_emit == 32) ? 0xFFFFFFFFu : ((1u << n_emit) - 1u);
        out.emit_word(static_cast<uint32_t>(top) & mask, n_emit);
        if (out.cache >= 0) {
            out.put_bits(0ULL, 1);
            out.put_ones(out.pending);
            out.pending = 0;
            out.cache = -1;
        }
        out.flush_local();
    }
};

template <typename ReaderT>
struct BacDec {
    ReaderT& r;
    uint32_t range = 0x10000u;
    uint64_t code64 = 0;
    int      bleft = 48;

    explicit BacDec(ReaderT& reader) : r(reader) {
        code64 = r.read_bits(64);
    }

    static __attribute__((noinline)) uint32_t read32_cold(ReaderT* rdr) {
        return rdr->read_bits_fast(32);
    }

    inline int decode_raw(uint16_t prob1) {
        const uint32_t split = (range * (4096u - static_cast<uint32_t>(prob1))) >> 12;
        const uint64_t split64 = static_cast<uint64_t>(split) << 48;
        const int bit = (code64 >= split64) ? 1 : 0;
        code64 = bit ? (code64 - split64) : code64;
        range  = bit ? (range - split) : split;
        const int sh = __builtin_clz(range) - 16;
        range  <<= sh;
        code64 <<= sh;
        bleft   -= sh;
        if (__builtin_expect(bleft < 16, 0)) {
            code64 |= static_cast<uint64_t>(read32_cold(&r)) << (16 - bleft);
            bleft += 32;
        }
        return bit;
    }

    inline int decode_p(uint16_t& p, int shift) {
        const uint16_t pr = p;
        const int bit = decode_raw(pr);
        const int delta = bit ? ((4096 - static_cast<int>(pr)) >> shift) : -(static_cast<int>(pr) >> shift);
        p = static_cast<uint16_t>(static_cast<int>(pr) + delta);
        return bit;
    }

    inline int decode(CabacState& st, int ctx, int shift) {
        return decode_p(st.prob[ctx], shift);
    }

    inline int decode_bypass() {
        const uint32_t split = range >> 1;
        const uint64_t split64 = static_cast<uint64_t>(split) << 48;
        const int bit = (code64 >= split64) ? 1 : 0;
        code64 = bit ? (code64 - split64) : code64;
        range  = bit ? (range - split) : split;
        const int sh = (range < 0x8000u) ? 1 : 0;
        range  <<= sh;
        code64 <<= sh;
        bleft   -= sh;
        if (__builtin_expect(bleft < 16, 0)) {
            code64 |= static_cast<uint64_t>(read32_cold(&r)) << (16 - bleft);
            bleft += 32;
        }
        return bit;
    }
};

struct IsCabacItem {
    uint8_t band;
    uint8_t seg;      
    uint8_t s;        
    uint8_t r;        
    uint8_t inv;
    uint8_t adj_pr;   
    uint8_t adj_pi;   
    uint8_t hp;       
    int8_t  em;       
    uint8_t ev_x2;    
    uint8_t eib;      
    uint8_t has_inv;  
};

inline void cabac_build_is_preds(const IsCabacItem* items, int n,
                                 uint8_t preds[4][256]) {
    int left = 7;
    int prev_seg_r[4] = { 7, 7, 7, 7 };
    int cur_seg_r[4]  = { 7, 7, 7, 7 };
    bool has_prev_seg = false;
    for (int c = 0; c < n; ++c) {
        const auto& it = items[c];
        if (it.seg && it.s == 0 && c > 0 && items[c - 1].seg) {
            prev_seg_r[0] = cur_seg_r[0]; prev_seg_r[1] = cur_seg_r[1];
            prev_seg_r[2] = cur_seg_r[2]; prev_seg_r[3] = cur_seg_r[3];
            has_prev_seg = true;
        }
        const int p1 = (it.s == 0) ? (it.hp ? static_cast<int>(it.adj_pr) : left) : left;
        const int p2 = (it.seg && has_prev_seg) ? prev_seg_r[it.s] : left;
        const int p3 = (it.em >= 0) ? ((it.em + p1 + 1) >> 1) : p1;
        preds[0][c] = 7u;
        preds[1][c] = static_cast<uint8_t>(p1);
        preds[2][c] = static_cast<uint8_t>(p2);
        preds[3][c] = static_cast<uint8_t>(p3);
        left = it.r;
        if (it.seg) cur_seg_r[it.s] = it.r;
    }
}

template <typename WriterT>
inline void cabac_encode_is(
    BacEnc<WriterT>& bac,
    CabacState& cabac,
    const std::vector<int>& is_indices,
    const std::vector<uint8_t>& is_use_segmented,
    const std::array<int8_t, 4>* is_coeff_in,
    const std::array<bool, 4>* is_inv_in,
    int pan_start,
    bool can_cell_pred,
    const ModeState& st)
{
    cabac.ensure_init();
    IsCabacItem items[256];
    int n = 0;
    for (int b : is_indices) {
        const int sc = is_use_segmented[b] ? 4 : 1;
        const bool hp = can_cell_pred && b < (int)st.prev_is_valid.size() && st.prev_is_valid[b];
        const bool he = can_cell_pred && b < (int)st.is_ema_valid.size() && st.is_ema_valid[b];
        const int em = he ? std::clamp((static_cast<int>(st.is_ema_r_x16[b]) + 8) >> 4, 0, 14) : -1;
        const int ev_x2 = he ? std::min(32, (static_cast<int>(st.is_ema_var_x16[b]) + 4) >> 3) : 3;
        const int ei = he ? static_cast<int>(st.is_ema_inv_x256[b]) : 51;
        const uint8_t eib = static_cast<uint8_t>(ei < 31 ? 0 : (ei < 90 ? 1 : 2));
        for (int s = 0; s < sc && n < 256; ++s) {
            const int r = std::clamp(static_cast<int>(is_coeff_in[b][s]) + 7, 0, 14);
            const uint8_t iv = (b < pan_start && is_inv_in[b][s]) ? 1u : 0u;
            const int ps_slot = (sc == 4 && s == 0) ? 3 : s;
            const int pr = hp ? std::clamp(static_cast<int>(st.prev_is_coeff[b][ps_slot]) + 7, 0, 14) : 7;
            const uint8_t pi = hp ? (st.prev_is_inv[b][ps_slot] ? 1u : 0u) : 0u;
            items[n++] = {
                static_cast<uint8_t>(b),
                static_cast<uint8_t>(sc == 4 ? 1 : 0),
                static_cast<uint8_t>(s),
                static_cast<uint8_t>(r),
                iv,
                static_cast<uint8_t>(pr),
                pi,
                static_cast<uint8_t>(hp ? 1 : 0),
                static_cast<int8_t>(em),
                static_cast<uint8_t>(ev_x2),
                eib,
                static_cast<uint8_t>(b < pan_start ? 1 : 0)
            };
        }
    }
    if (n == 0) return;

    uint8_t preds[4][256];
    cabac_build_is_preds(items, n, preds);

    bool all_m0 = true, all_m3 = true;
    bool seg_contiguous = true;
    int n_seg = 0, n_unseg = 0;
    int hs[4] = {}, hu[4] = {};
    for (int c = 0; c < n; ++c) {
        const int rv = items[c].r;
        const int is_s = items[c].seg;
        if (is_s) {
            if (n_unseg > 0) seg_contiguous = false;
            ++n_seg;
        } else {
            ++n_unseg;
        }
        if (rv != 7) all_m0 = false;
        if (rv != preds[3][c]) all_m3 = false;
        int* h_arr = is_s ? hs : hu;
        for (int m = 0; m < 4; ++m) {
            const int d = rv - static_cast<int>(preds[m][c]);
            if (d != 0) h_arr[m] += 2 + (d < 0 ? -d : d);
        }
    }

    int seg_idx[256], unseg_idx[256];
    if (!seg_contiguous) {
        int si = 0, ui = 0;
        for (int c = 0; c < n; ++c) {
            if (items[c].seg) seg_idx[si++] = c;
            else              unseg_idx[ui++] = c;
        }
    }

    uint16_t* __restrict prob = cabac.prob;
    const uint16_t* __restrict clut = g_cabac_cost.c;

    auto walk_score_contig = [&](int start, int end, int m) -> uint32_t {
        uint32_t tot = 0;
        int prev_nz = 0, avg_e = 2;
        const uint8_t* __restrict pm = preds[m];
        const uint8_t* __restrict po = preds[m != 3 ? 3 : 2];
        const uint16_t* __restrict p_nz_base  = prob + CABAC_CTX_ISR_NZ  + m * 48;
        const uint16_t* __restrict p_sgn_base = prob + CABAC_CTX_ISR_SGN + m * 18;
        const uint16_t* __restrict p_mag_base = prob + CABAC_CTX_ISR_MAG + m * 40;
        const uint16_t* __restrict p_rem_base = prob + CABAC_CTX_ISR_REM + m * 4;
        for (int c = start; c < end; ++c) {
            const auto& it = items[c];
            const int seg = it.seg;
            const int pv = pm[c];
            const int ov = po[c];
            const int ob = (ov > pv) + (ov >= pv);
            const int sv = avg_e + it.ev_x2;
            const int vb = (sv > 3) + (sv > 7) + (sv > 12);
            const int d = static_cast<int>(it.r) - pv;
            const uint16_t p_nz = p_nz_base[((seg * 2 + prev_nz) * 4 + vb) * 3 + ob];
            if (d == 0) {
                tot += clut[(4096u - p_nz) >> 3];
                prev_nz = 0;
                avg_e = (avg_e * 3) >> 2;
            } else {
                tot += clut[p_nz >> 3];
                prev_nz = 1;
                int sgn;
                if (pv > 0 && pv < 14) {
                    sgn = d > 0 ? 1 : 0;
                    const int pvs = (pv > 7) + (pv >= 7);
                    const uint16_t ps = p_sgn_base[(seg * 3 + ob) * 3 + pvs];
                    tot += clut[(sgn ? ps : (4096u - ps)) >> 3];
                } else {
                    sgn = (pv == 0) ? 1 : 0;
                }
                const int ad = d < 0 ? -d : d;
                const int mag = ad - 1;
                const int max_mag = sgn ? (13 - pv) : (pv - 1);
                const int lim = max_mag < 6 ? max_mag : 6;
                const uint16_t* __restrict pmag = p_mag_base + (seg * 4 + vb) * 5;
                if (mag == 0) {
                    if (lim > 0) tot += clut[(4096u - pmag[0]) >> 3];
                } else {
                    for (int k = 0; k < lim; ++k) {
                        const uint16_t pmk = pmag[k < 4 ? k : 4];
                        if (mag > k) {
                            tot += clut[pmk >> 3];
                        } else {
                            tot += clut[(4096u - pmk) >> 3];
                            goto done_mag_c;
                        }
                    }
                    if (mag >= 6 && max_mag > 6) {
                        const int rem = mag - 6, rmax = max_mag - 6;
                        for (int k = 0; k < rmax; ++k) {
                            const uint16_t prem = p_rem_base[k < 3 ? k : 3];
                            if (rem > k) {
                                tot += clut[prem >> 3];
                            } else {
                                tot += clut[(4096u - prem) >> 3];
                                break;
                            }
                        }
                    }
                }
            done_mag_c:
                avg_e = (avg_e * 3 + ad * 4) >> 2;
            }
        }
        return tot;
    };

    auto walk_score_idx = [&](const int* idxs, int cnt, int m) -> uint32_t {
        uint32_t tot = 0;
        int prev_nz = 0, avg_e = 2;
        const uint8_t* __restrict pm = preds[m];
        const uint8_t* __restrict po = preds[m != 3 ? 3 : 2];
        const uint16_t* __restrict p_nz_base  = prob + CABAC_CTX_ISR_NZ  + m * 48;
        const uint16_t* __restrict p_sgn_base = prob + CABAC_CTX_ISR_SGN + m * 18;
        const uint16_t* __restrict p_mag_base = prob + CABAC_CTX_ISR_MAG + m * 40;
        const uint16_t* __restrict p_rem_base = prob + CABAC_CTX_ISR_REM + m * 4;
        for (int ii = 0; ii < cnt; ++ii) {
            const int c = idxs[ii];
            const auto& it = items[c];
            const int seg = it.seg;
            const int pv = pm[c];
            const int ov = po[c];
            const int ob = (ov > pv) + (ov >= pv);
            const int sv = avg_e + it.ev_x2;
            const int vb = (sv > 3) + (sv > 7) + (sv > 12);
            const int d = static_cast<int>(it.r) - pv;
            const uint16_t p_nz = p_nz_base[((seg * 2 + prev_nz) * 4 + vb) * 3 + ob];
            if (d == 0) {
                tot += clut[(4096u - p_nz) >> 3];
                prev_nz = 0;
                avg_e = (avg_e * 3) >> 2;
            } else {
                tot += clut[p_nz >> 3];
                prev_nz = 1;
                int sgn;
                if (pv > 0 && pv < 14) {
                    sgn = d > 0 ? 1 : 0;
                    const int pvs = (pv > 7) + (pv >= 7);
                    const uint16_t ps = p_sgn_base[(seg * 3 + ob) * 3 + pvs];
                    tot += clut[(sgn ? ps : (4096u - ps)) >> 3];
                } else {
                    sgn = (pv == 0) ? 1 : 0;
                }
                const int ad = d < 0 ? -d : d;
                const int mag = ad - 1;
                const int max_mag = sgn ? (13 - pv) : (pv - 1);
                const int lim = max_mag < 6 ? max_mag : 6;
                const uint16_t* __restrict pmag = p_mag_base + (seg * 4 + vb) * 5;
                for (int k = 0; k < lim; ++k) {
                    const uint16_t pmk = pmag[k < 4 ? k : 4];
                    if (mag > k) tot += clut[pmk >> 3];
                    else { tot += clut[(4096u - pmk) >> 3]; goto done_mag_i; }
                }
                if (mag >= 6 && max_mag > 6) {
                    const int rem = mag - 6, rmax = max_mag - 6;
                    for (int k = 0; k < rmax; ++k) {
                        const uint16_t prem = p_rem_base[k < 3 ? k : 3];
                        if (rem > k) tot += clut[prem >> 3];
                        else { tot += clut[(4096u - prem) >> 3]; break; }
                    }
                }
            done_mag_i:
                avg_e = (avg_e * 3 + ad * 4) >> 2;
            }
        }
        return tot;
    };

    auto encode_range = [&](int start, int end, const int* idxs, int m) {
        int prev_nz = 0, avg_e = 2;
        const uint8_t* __restrict pm = preds[m];
        const uint8_t* __restrict po = preds[m != 3 ? 3 : 2];
        const int base_nz  = CABAC_CTX_ISR_NZ  + m * 48;
        const int base_sgn = CABAC_CTX_ISR_SGN + m * 18;
        const int base_mag = CABAC_CTX_ISR_MAG + m * 40;
        const int base_rem = CABAC_CTX_ISR_REM + m * 4;
        for (int ii = start; ii < end; ++ii) {
            const int c = idxs ? idxs[ii] : ii;
            const auto& it = items[c];
            const int seg = it.seg;
            const int pv = pm[c];
            const int ov = po[c];
            const int ob = (ov > pv) + (ov >= pv);
            const int sv = avg_e + it.ev_x2;
            const int vb = (sv > 3) + (sv > 7) + (sv > 12);
            const int d = static_cast<int>(it.r) - pv;
            const int nz = (d != 0) ? 1 : 0;
            bac.encode(cabac, base_nz + ((seg * 2 + prev_nz) * 4 + vb) * 3 + ob, nz, 5);
            prev_nz = nz;
            if (nz) {
                int sgn;
                if (pv > 0 && pv < 14) {
                    sgn = d > 0 ? 1 : 0;
                    const int pvs = (pv > 7) + (pv >= 7);
                    bac.encode(cabac, base_sgn + (seg * 3 + ob) * 3 + pvs, sgn, 5);
                } else {
                    sgn = (pv == 0) ? 1 : 0;
                }
                const int ad = d < 0 ? -d : d;
                const int mag = ad - 1;
                const int max_mag = sgn ? (13 - pv) : (pv - 1);
                const int lim = max_mag < 6 ? max_mag : 6;
                const int mctx = base_mag + (seg * 4 + vb) * 5;
                for (int k = 0; k < lim; ++k) {
                    const int more = mag > k ? 1 : 0;
                    bac.encode(cabac, mctx + (k < 4 ? k : 4), more, 5);
                    if (!more) break;
                }
                if (mag >= 6 && max_mag > 6) {
                    const int rem = mag - 6, rmax = max_mag - 6;
                    for (int k = 0; k < rmax; ++k) {
                        const int more = rem > k ? 1 : 0;
                        bac.encode(cabac, base_rem + (k < 3 ? k : 3), more, 5);
                        if (!more) break;
                    }
                }
                avg_e = (avg_e * 3 + ad * 4) >> 2;
            } else {
                avg_e = (avg_e * 3) >> 2;
            }
        }
    };

    if (all_m0 || all_m3) {
        bac.encode(cabac, CABAC_CTX_ISR_HDR + 0, 1, 4);
        bac.encode(cabac, CABAC_CTX_ISR_HDR + 1, all_m0 ? 1 : 0, 4);
    } else {
        bac.encode(cabac, CABAC_CTX_ISR_HDR + 0, 0, 4);
        int min_hs = INT_MAX, min_hu = INT_MAX, min_ha = INT_MAX;
        for (int m = 0; m < 4; ++m) {
            if (hs[m] < min_hs) min_hs = hs[m];
            if (hu[m] < min_hu) min_hu = hu[m];
            if (hs[m] + hu[m] < min_ha) min_ha = hs[m] + hu[m];
        }
        int bm_all = 0, bm_s = 0, bm_u = 0;
        uint32_t best_all = UINT32_MAX, best_s = UINT32_MAX, best_u = UINT32_MAX;
        for (int m = 0; m < 4; ++m) {
            const bool cand_a = (hs[m] + hu[m] <= min_ha + 10);
            const bool cand_s = (n_seg > 0) && ((hs[m] <= min_hs + 10) || cand_a);
            const bool cand_u = (n_unseg > 0) && ((hu[m] <= min_hu + 10) || cand_a);
            if (!cand_s && !cand_u) continue;
            const uint32_t csm = cand_s ? (seg_contiguous ? walk_score_contig(0, n_seg, m) : walk_score_idx(seg_idx, n_seg, m)) : (UINT32_MAX / 4u);
            const uint32_t cum = cand_u ? (seg_contiguous ? walk_score_contig(n_seg, n, m) : walk_score_idx(unseg_idx, n_unseg, m)) : (UINT32_MAX / 4u);
            if (n_seg == 0 || cand_s) {
                const uint32_t cs_val = (n_seg > 0) ? csm : 0u;
                if (cs_val < best_s) { best_s = cs_val; bm_s = m; }
            }
            if (n_unseg == 0 || cand_u) {
                const uint32_t cu_val = (n_unseg > 0) ? cum : 0u;
                if (cu_val < best_u) { best_u = cu_val; bm_u = m; }
            }
            if (cand_a) {
                const uint32_t ca = ((n_seg > 0) ? csm : 0u) + ((n_unseg > 0) ? cum : 0u);
                if (ca < best_all) { best_all = ca; bm_all = m; }
            }
        }
        bool use_split = false;
        if (n_seg > 0 && n_unseg > 0) {
            if (bm_s != bm_u && (best_s + best_u + 560u < best_all)) use_split = true;
            bac.encode(cabac, CABAC_CTX_ISR_HDR + 2, use_split ? 1 : 0, 4);
        }
        auto emit_mode = [&](int m, int off) {
            bac.encode(cabac, CABAC_CTX_ISR_HDR + off + 0, m >= 2 ? 1 : 0, 4);
            bac.encode(cabac, CABAC_CTX_ISR_HDR + off + 1 + (m >> 1), m & 1, 4);
        };
        if (use_split) {
            emit_mode(bm_s, 3);
            emit_mode(bm_u, 6);
            if (seg_contiguous) {
                encode_range(0, n_seg, nullptr, bm_s);
                encode_range(n_seg, n, nullptr, bm_u);
            } else {
                encode_range(0, n_seg, seg_idx, bm_s);
                encode_range(0, n_unseg, unseg_idx, bm_u);
            }
        } else {
            emit_mode(bm_all, 3);
            encode_range(0, n, nullptr, bm_all);
        }
    }

    int n_inv = 0;
    bool all_i0 = true, all_im = can_cell_pred;
    for (int c = 0; c < n; ++c) {
        if (!items[c].has_inv) continue;
        ++n_inv;
        if (items[c].inv != 0u) all_i0 = false;
        const uint8_t pred_i = items[c].hp ? items[c].adj_pi : 0u;
        if (items[c].inv != pred_i) all_im = false;
    }
    if (n_inv > 0) {
        if (all_i0 || all_im) {
            bac.encode(cabac, CABAC_CTX_INV_HDR + 0, 1, 4);
            bac.encode(cabac, CABAC_CTX_INV_HDR + 1, all_i0 ? 1 : 0, 4);
        } else {
            bac.encode(cabac, CABAC_CTX_INV_HDR + 0, 0, 4);
            int left_inv = 0, band_inv0 = 0;
            for (int c = 0; c < n; ++c) {
                if (!items[c].has_inv) continue;
                const auto& it = items[c];
                const int pin = it.s > 0 ? band_inv0 : left_inv;
                const int ad = std::abs(static_cast<int>(it.r) - 7);
                const int pb = (ad == 7) ? 2 : (ad >= 4 ? 1 : 0);
                const int pi = it.hp ? static_cast<int>(it.adj_pi) : 0;
                bac.encode(cabac, cabac_idx_inv_bit(it.seg, pi, pin, pb, it.eib), it.inv, 4);
                if (it.s == 0) band_inv0 = it.inv;
                left_inv = it.inv;
            }
        }
    }
}

template <typename ReaderT>
inline void cabac_decode_is(
    BacDec<ReaderT>& bac,
    CabacState& cabac,
    const std::vector<int>& is_indices,
    const std::vector<uint8_t>& is_use_segmented,
    std::array<int8_t, 4>* is_coeff_out,
    std::array<bool, 4>* is_inv_out,
    int pan_start,
    bool can_cell_pred,
    const ModeState& st)
{
    cabac.ensure_init();
    IsCabacItem items[256];
    int n = 0;
    for (int b : is_indices) {
        const int sc = is_use_segmented[b] ? 4 : 1;
        const bool hp = can_cell_pred && b < (int)st.prev_is_valid.size() && st.prev_is_valid[b];
        const bool he = can_cell_pred && b < (int)st.is_ema_valid.size() && st.is_ema_valid[b];
        const int em = he ? std::clamp((static_cast<int>(st.is_ema_r_x16[b]) + 8) >> 4, 0, 14) : -1;
        const int ev_x2 = he ? std::min(32, (static_cast<int>(st.is_ema_var_x16[b]) + 4) >> 3) : 3;
        const int ei = he ? static_cast<int>(st.is_ema_inv_x256[b]) : 51;
        const uint8_t eib = static_cast<uint8_t>(ei < 31 ? 0 : (ei < 90 ? 1 : 2));
        for (int s = 0; s < sc && n < 256; ++s) {
            const int ps_slot = (sc == 4 && s == 0) ? 3 : s;
            const int pr = hp ? std::clamp(static_cast<int>(st.prev_is_coeff[b][ps_slot]) + 7, 0, 14) : 7;
            const uint8_t pi = hp ? (st.prev_is_inv[b][ps_slot] ? 1u : 0u) : 0u;
            items[n++] = {
                static_cast<uint8_t>(b),
                static_cast<uint8_t>(sc == 4 ? 1 : 0),
                static_cast<uint8_t>(s),
                7u, 0u,
                static_cast<uint8_t>(pr),
                pi,
                static_cast<uint8_t>(hp ? 1 : 0),
                static_cast<int8_t>(em),
                static_cast<uint8_t>(ev_x2),
                eib,
                static_cast<uint8_t>(b < pan_start ? 1 : 0)
            };
        }
    }
    if (n == 0) return;

    bool seg_contiguous = true;
    int n_seg = 0, n_unseg = 0;
    for (int c = 0; c < n; ++c) {
        if (items[c].seg) {
            if (n_unseg > 0) seg_contiguous = false;
            ++n_seg;
        } else {
            ++n_unseg;
        }
    }
    int seg_idx[256], unseg_idx[256];
    if (!seg_contiguous) {
        int si = 0, ui = 0;
        for (int c = 0; c < n; ++c) {
            if (items[c].seg) seg_idx[si++] = c;
            else              unseg_idx[ui++] = c;
        }
    }

    uint16_t* __restrict prob = cabac.prob;
    int left = 7;
    int prev_seg_r[4] = { 7, 7, 7, 7 };
    int cur_seg_r[4]  = { 7, 7, 7, 7 };
    bool has_prev_seg = false;

    if (bac.decode_p(prob[CABAC_CTX_ISR_HDR + 0], 4) != 0) {
        const bool is_m0 = bac.decode_p(prob[CABAC_CTX_ISR_HDR + 1], 4) != 0;
        if (is_m0) {
            for (int c = 0; c < n; ++c) items[c].r = 7u;
        } else {
            for (int c = 0; c < n; ++c) {
                const auto& it = items[c];
                const int p1 = (it.s == 0) ? (it.hp ? static_cast<int>(it.adj_pr) : left) : left;
                const int r = (it.em >= 0) ? ((it.em + p1 + 1) >> 1) : p1;
                items[c].r = static_cast<uint8_t>(r);
                left = r;
            }
        }
    } else {
        bool use_split = false;
        if (n_seg > 0 && n_unseg > 0)
            use_split = bac.decode_p(prob[CABAC_CTX_ISR_HDR + 2], 4) != 0;

        auto read_mode = [&](int off) -> int {
            const int hi = bac.decode_p(prob[CABAC_CTX_ISR_HDR + off + 0], 4);
            const int lo = bac.decode_p(prob[CABAC_CTX_ISR_HDR + off + 1 + hi], 4);
            return (hi << 1) | lo;
        };

        int m_seg = 0, m_unseg = 0;
        if (use_split) {
            m_seg = read_mode(3);
            m_unseg = read_mode(6);
        } else {
            m_seg = m_unseg = read_mode(3);
        }

        auto decode_range = [&](int start, int end, const int* idxs, int m) {
            int prev_nz = 0, avg_e = 2;
            uint16_t* __restrict p_nz_base  = prob + CABAC_CTX_ISR_NZ  + m * 48;
            uint16_t* __restrict p_sgn_base = prob + CABAC_CTX_ISR_SGN + m * 18;
            uint16_t* __restrict p_mag_base = prob + CABAC_CTX_ISR_MAG + m * 40;
            uint16_t* __restrict p_rem_base = prob + CABAC_CTX_ISR_REM + m * 4;
            for (int ii = start; ii < end; ++ii) {
                const int c = idxs ? idxs[ii] : ii;
                const auto& it = items[c];
                const int seg = it.seg;
                if (seg && it.s == 0 && c > 0 && items[c - 1].seg) {
                    prev_seg_r[0] = cur_seg_r[0]; prev_seg_r[1] = cur_seg_r[1];
                    prev_seg_r[2] = cur_seg_r[2]; prev_seg_r[3] = cur_seg_r[3];
                    has_prev_seg = true;
                }
                const int p1 = (it.s == 0) ? (it.hp ? static_cast<int>(it.adj_pr) : left) : left;
                const int p3 = (it.em >= 0) ? ((it.em + p1 + 1) >> 1) : p1;
                int pv, ov;
                if (m == 3) {
                    pv = p3;
                    ov = (seg && has_prev_seg) ? prev_seg_r[it.s] : left;
                } else if (m == 1) {
                    pv = p1; ov = p3;
                } else if (m == 2) {
                    pv = (seg && has_prev_seg) ? prev_seg_r[it.s] : left; ov = p3;
                } else {
                    pv = 7; ov = p3;
                }
                const int ob = (ov > pv) + (ov >= pv);
                const int sv = avg_e + it.ev_x2;
                const int vb = (sv > 3) + (sv > 7) + (sv > 12);
                const int nz = bac.decode_p(p_nz_base[((seg * 2 + prev_nz) * 4 + vb) * 3 + ob], 5);
                prev_nz = nz;
                int r = pv;
                if (nz) {
                    int sgn;
                    if (pv > 0 && pv < 14) {
                        const int pvs = (pv > 7) + (pv >= 7);
                        sgn = bac.decode_p(p_sgn_base[(seg * 3 + ob) * 3 + pvs], 5);
                    } else {
                        sgn = (pv == 0) ? 1 : 0;
                    }
                    const int max_mag = sgn ? (13 - pv) : (pv - 1);
                    const int lim = max_mag < 6 ? max_mag : 6;
                    uint16_t* __restrict pmag = p_mag_base + (seg * 4 + vb) * 5;
                    int mag = 0;
                    for (int k = 0; k < lim; ++k) {
                        if (bac.decode_p(pmag[k < 4 ? k : 4], 5) == 0) break;
                        ++mag;
                    }
                    if (mag == 6 && max_mag > 6) {
                        const int rmax = max_mag - 6;
                        for (int k = 0; k < rmax; ++k) {
                            if (bac.decode_p(p_rem_base[k < 3 ? k : 3], 5) == 0) break;
                            ++mag;
                        }
                    }
                    const int d = mag + 1;
                    r = std::clamp(sgn ? (pv + d) : (pv - d), 0, 14);
                    avg_e = (avg_e * 3 + d * 4) >> 2;
                } else {
                    avg_e = (avg_e * 3) >> 2;
                }
                items[c].r = static_cast<uint8_t>(r);
                left = r;
                if (seg) cur_seg_r[it.s] = r;
            }
        };

        if (use_split) {
            if (seg_contiguous) {
                decode_range(0, n_seg, nullptr, m_seg);
                decode_range(n_seg, n, nullptr, m_unseg);
            } else {
                decode_range(0, n_seg, seg_idx, m_seg);
                decode_range(0, n_unseg, unseg_idx, m_unseg);
            }
        } else {
            decode_range(0, n, nullptr, m_seg);
        }
    }

    int n_inv = 0;
    for (int c = 0; c < n; ++c) if (items[c].has_inv) ++n_inv;
    if (n_inv > 0) {
        if (bac.decode(cabac, CABAC_CTX_INV_HDR + 0, 4) != 0) {
            const bool is_all0 = bac.decode(cabac, CABAC_CTX_INV_HDR + 1, 4) != 0;
            for (int c = 0; c < n; ++c) {
                if (!items[c].has_inv) continue;
                items[c].inv = is_all0 ? 0u : (items[c].hp ? items[c].adj_pi : 0u);
            }
        } else {
            int left_inv = 0, band_inv0 = 0;
            for (int c = 0; c < n; ++c) {
                if (!items[c].has_inv) continue;
                const auto& it = items[c];
                const int pin = it.s > 0 ? band_inv0 : left_inv;
                const int ad = std::abs(static_cast<int>(it.r) - 7);
                const int pb = (ad == 7) ? 2 : (ad >= 4 ? 1 : 0);
                const int pi = it.hp ? static_cast<int>(it.adj_pi) : 0;
                const int iv = bac.decode(cabac, cabac_idx_inv_bit(it.seg, pi, pin, pb, it.eib), 4);
                items[c].inv = static_cast<uint8_t>(iv);
                if (it.s == 0) band_inv0 = iv;
                left_inv = iv;
            }
        }
    }

    int pos = 0;
    for (int b : is_indices) {
        if (is_use_segmented[b]) {
            for (int s = 0; s < 4; ++s, ++pos) {
                is_coeff_out[b][s] = static_cast<int8_t>(static_cast<int>(items[pos].r) - 7);
                is_inv_out[b][s] = items[pos].has_inv ? (items[pos].inv != 0u) : false;
            }
        } else {
            const int8_t cv = static_cast<int8_t>(static_cast<int>(items[pos].r) - 7);
            const bool iv = items[pos].has_inv ? (items[pos].inv != 0u) : false;
            is_coeff_out[b].fill(cv);
            is_inv_out[b].fill(iv);
            ++pos;
        }
    }
}

inline void cabac_update_is_ema(
    ModeState& st,
    const std::vector<int>& is_indices,
    const std::vector<uint8_t>& is_use_segmented,
    const std::array<int8_t, 4>* is_coeff,
    const std::array<bool, 4>* is_inv,
    int pan_start,
    bool can_cell_pred)
{
    for (int b : is_indices) {
        if (b >= (int)st.is_ema_valid.size()) continue;
        const int sc = is_use_segmented[b] ? 4 : 1;
        int r_sum = 0, inv_sum = 0;
        for (int s = 0; s < sc; ++s) {
            r_sum += std::clamp(static_cast<int>(is_coeff[b][s]) + 7, 0, 14);
            if (b < pan_start && is_inv[b][s]) ++inv_sum;
        }
        const int bm_x16 = (sc == 4) ? (r_sum * 4) : (r_sum * 16);
        const int inv_x256 = (sc == 4) ? (inv_sum * 64) : (inv_sum * 256);
        if (!can_cell_pred || !st.is_ema_valid[b]) {
            st.is_ema_r_x16[b] = static_cast<int16_t>(bm_x16);
            st.is_ema_var_x16[b] = 24u;
            st.is_ema_inv_x256[b] = (b < pan_start) ? static_cast<uint16_t>(inv_x256) : 51u;
            st.is_ema_valid[b] = 1u;
        } else {
            const int cur_ema = st.is_ema_r_x16[b];
            int v_sum_x16 = 0;
            for (int s = 0; s < sc; ++s) {
                const int r_x16 = std::clamp(static_cast<int>(is_coeff[b][s]) + 7, 0, 14) * 16;
                v_sum_x16 += std::abs(r_x16 - cur_ema);
            }
            const int v_mean_x16 = (sc == 4) ? ((v_sum_x16 + 2) >> 2) : v_sum_x16;
            st.is_ema_r_x16[b] = static_cast<int16_t>((cur_ema * 11 + bm_x16 * 5 + 8) >> 4);
            st.is_ema_var_x16[b] = static_cast<uint16_t>((static_cast<int>(st.is_ema_var_x16[b]) * 3 + v_mean_x16 + 2) >> 2);
            if (b < pan_start)
                st.is_ema_inv_x256[b] = static_cast<uint16_t>((static_cast<int>(st.is_ema_inv_x256[b]) * 3 + inv_x256 + 2) >> 2);
        }
    }
}

inline int cabac_sbr_ab(int avg) {
    if (avg < 0) return 0;
    return 1 + (avg > 2) + (avg > 5) + (avg > 10) + (avg > 18);
}

template <typename WriterT>
inline void cabac_encode_sbr(
    BacEnc<WriterT>& bac,
    CabacState& cabac,
    const std::vector<int>& sbr_indices,
    int bands,
    const uint8_t* noise_flag,
    const uint32_t* rms_idx,
    const uint8_t* shape_mask,
    bool can_state_pred,
    const ModeState& st)
{
    cabac.ensure_init();
    const int count = std::min(static_cast<int>(sbr_indices.size()), 64);
    if (count == 0) return;

    const size_t pvalid_sz = st.prev_sbr_valid.size();
    const uint8_t* pvalid = st.prev_sbr_valid.data();
    const uint8_t* pnoise = st.prev_sbr_noise.data();
    const uint32_t* prms  = st.prev_sbr_rms.data();
    const uint8_t* pshape = st.prev_sbr_shape.data();

    uint8_t sbits[64], cnoise[64], cshape[64], hvalid[64], hnoise[64], hshape[64];
    int16_t crms[64], hrms[64];
    bool any_hist = false, all_n_match = true, all_r_zero = true, all_s_match = true, all_s_zero = true;
    int d8_arr[64];
    int d8_cnt = 0;

    for (int n = 0; n < count; ++n) {
        const int b = sbr_indices[n];
        const bool hp = can_state_pred && static_cast<size_t>(b) < pvalid_sz && pvalid[b];
        sbits[n]  = static_cast<uint8_t>(sbr_bits(b, bands));
        cnoise[n] = noise_flag[b] ? 1u : 0u;
        crms[n]   = static_cast<int16_t>(rms_idx[b]);
        cshape[n] = shape_mask[b] & 0x0Fu;
        hvalid[n] = hp ? 1u : 0u;
        hnoise[n] = hp ? (pnoise[b] ? 1u : 0u) : 1u;
        hrms[n]   = hp ? static_cast<int16_t>(prms[b]) : -1;
        hshape[n] = hp ? (pshape[b] & 0x0Fu) : 0u;
        any_hist |= hp;
        if (cnoise[n] != hnoise[n]) all_n_match = false;
        if (!hp || crms[n] != hrms[n]) all_r_zero = false;
        if (cshape[n] != hshape[n]) all_s_match = false;
        if (cshape[n] != 0u)        all_s_zero = false;
        if (hp) d8_arr[d8_cnt++] = rebits(crms[n] - hrms[n], sbits[n], 8);
    }

    bac.encode(cabac, CABAC_CTX_SN_HDR, all_n_match ? 1 : 0, 4);
    if (!all_n_match) {
        int prev_n = 1;
        for (int n = 0; n < count; ++n) {
            const int hi = (sbr_indices[n] >= bands / 2) ? 1 : 0;
            bac.encode(cabac, cabac_idx_sn_bit(hnoise[n], prev_n, hi), cnoise[n], 4);
            prev_n = cnoise[n];
        }
    }

    int d0_8 = 0;
    if (d8_cnt >= 2) {
        std::sort(d8_arr, d8_arr + d8_cnt);
        d0_8 = (d8_cnt & 1) ? d8_arr[d8_cnt >> 1]
                            : ((d8_arr[(d8_cnt >> 1) - 1] + d8_arr[d8_cnt >> 1] + 1) >> 1);
        d0_8 = std::clamp(d0_8, -48, 48);
    }
    const int d0_6 = rebits(d0_8, 8, 6);

    int16_t pv_tbl[4][64];
    int h_rms[4] = {};
    {
        int prev_r = -1, prev_hr = -1, prev_b = -1, prev_sb = 6;
        for (int n = 0; n < count; ++n) {
            const int b = sbr_indices[n];
            const int sb = sbits[n];
            const int max_v = (1 << sb) - 1;
            const int fg = (prev_r >= 0) ? wpt_gain_pred_idx(prev_r, prev_sb, prev_b, sb, b, bands) : -1;
            const int p0 = hvalid[n] ? hrms[n] : fg;
            const int p1 = fg;
            int p2;
            if (prev_r >= 0 && hvalid[n] && prev_hr >= 0) {
                const int phg = wpt_gain_pred_idx(prev_hr, prev_sb, prev_b, sb, b, bands);
                p2 = std::clamp(fg + (hrms[n] - phg), 0, max_v);
            } else {
                p2 = (fg >= 0) ? fg : (hvalid[n] ? hrms[n] : -1);
            }
            const int sh_d0 = (sb == 8) ? d0_8 : (sb == 6 ? d0_6 : rebits(d0_8, 8, sb));
            const int p3 = hvalid[n] ? std::clamp(hrms[n] + sh_d0, 0, max_v) : fg;
            pv_tbl[0][n] = static_cast<int16_t>(p0);
            pv_tbl[1][n] = static_cast<int16_t>(p1);
            pv_tbl[2][n] = static_cast<int16_t>(p2);
            pv_tbl[3][n] = static_cast<int16_t>(p3);
            const int cr = crms[n];
            const int ps[4] = { p0, p1, p2, p3 };
            for (int m = 0; m < 4; ++m) {
                if (ps[m] < 0) h_rms[m] += sb;
                else {
                    const int e = cr - ps[m];
                    if (e != 0) h_rms[m] += 2 + (e < 0 ? -e : e);
                }
            }
            prev_r = cr; prev_hr = hvalid[n] ? hrms[n] : -1; prev_b = b; prev_sb = sb;
        }
    }

    const uint16_t* __restrict prob = cabac.prob;
    const uint16_t* __restrict clut = g_cabac_cost.c;

    auto score_rms = [&](int m) -> uint32_t {
        uint32_t tot = 0;
        int avg = -1;
        const int16_t* __restrict pva = pv_tbl[m];
        const uint16_t* __restrict p_nz_base  = prob + CABAC_CTX_SR_NZ  + m * 12;
        const uint16_t* __restrict p_sgn_base = prob + CABAC_CTX_SR_SGN + m * 4;
        const uint16_t* __restrict p_mag_base = prob + CABAC_CTX_SR_MAG + m * 60;
        const uint16_t* __restrict p_eg_base  = prob + CABAC_CTX_SR_EG  + m * 10;
        for (int n = 0; n < count; ++n) {
            const int sb = sbits[n];
            const int max_v = (1 << sb) - 1;
            const int pv = pva[n];
            if (pv < 0) {
                tot += static_cast<uint32_t>(sb) * 256u;
                continue;
            }
            const int err = crms[n] - pv;
            const int prec = sb < 8 ? 1 : 0;
            const int ab = cabac_sbr_ab(avg);
            const uint16_t p_nz = p_nz_base[prec * 6 + ab];
            if (err == 0) {
                tot += clut[(4096u - p_nz) >> 3];
                avg = (avg < 0) ? 0 : ((avg * 3) >> 2);
            } else {
                tot += clut[p_nz >> 3];
                if (pv > 0 && pv < max_v) {
                    const int sgn = err > 0 ? 1 : 0;
                    const int pvs = pv < (1 << (sb - 2)) ? 0 : 1;
                    const uint16_t ps = p_sgn_base[prec * 2 + pvs];
                    tot += clut[(sgn ? ps : (4096u - ps)) >> 3];
                }
                const int ad = err < 0 ? -err : err;
                const int mag = ad - 1;
                const int umax = prec ? 5 : 7;
                const uint16_t* __restrict pmag = p_mag_base + (prec * 6 + ab) * 5;
                if (mag == 0) {
                    tot += clut[(4096u - pmag[0]) >> 3];
                } else {
                    for (int k = 0; k < umax; ++k) {
                        const uint16_t pm = pmag[k < 4 ? k : 4];
                        if (mag > k) {
                            tot += clut[pm >> 3];
                        } else {
                            tot += clut[(4096u - pm) >> 3];
                            goto done_sr_mag;
                        }
                    }
                    if (mag >= umax) {
                        const int egk = prec ? 0 : 1;
                        const uint32_t val = static_cast<uint32_t>(mag - umax) + (1u << egk);
                        const int nb = (31 - __builtin_clz(val)) - egk;
                        const uint16_t* __restrict peg = p_eg_base + prec * 5;
                        for (int k = 0; k < nb; ++k)
                            tot += clut[peg[k < 4 ? k : 4] >> 3];
                        tot += clut[(4096u - peg[nb < 4 ? nb : 4]) >> 3];
                        tot += static_cast<uint32_t>(nb + egk) * 256u;
                    }
                }
            done_sr_mag:
                const int u = ad * 2 > 96 ? 96 : ad * 2;
                avg = (avg < 0) ? u : ((avg * 3 + u) >> 2);
            }
        }
        return tot;
    };

    auto encode_rms = [&](int m) {
        int avg = -1;
        const int16_t* __restrict pva = pv_tbl[m];
        const int base_nz  = CABAC_CTX_SR_NZ  + m * 12;
        const int base_sgn = CABAC_CTX_SR_SGN + m * 4;
        const int base_mag = CABAC_CTX_SR_MAG + m * 60;
        const int base_eg  = CABAC_CTX_SR_EG  + m * 10;
        for (int n = 0; n < count; ++n) {
            const int sb = sbits[n];
            const int max_v = (1 << sb) - 1;
            const int pv = pva[n];
            if (pv < 0) {
                for (int bi = sb - 1; bi >= 0; --bi) bac.encode_bypass((crms[n] >> bi) & 1);
                continue;
            }
            const int err = crms[n] - pv;
            const int prec = sb < 8 ? 1 : 0;
            const int ab = cabac_sbr_ab(avg);
            const int nz = err != 0 ? 1 : 0;
            bac.encode(cabac, base_nz + prec * 6 + ab, nz, 5);
            if (nz) {
                if (pv > 0 && pv < max_v) {
                    const int sgn = err > 0 ? 1 : 0;
                    const int pvs = pv < (1 << (sb - 2)) ? 0 : 1;
                    bac.encode(cabac, base_sgn + prec * 2 + pvs, sgn, 5);
                }
                const int ad = err < 0 ? -err : err;
                const int mag = ad - 1;
                const int umax = prec ? 5 : 7;
                const int mctx = base_mag + (prec * 6 + ab) * 5;
                for (int k = 0; k < umax; ++k) {
                    const int more = mag > k ? 1 : 0;
                    bac.encode(cabac, mctx + (k < 4 ? k : 4), more, 5);
                    if (!more) break;
                }
                if (mag >= umax) {
                    const int egk = prec ? 0 : 1;
                    const uint32_t val = static_cast<uint32_t>(mag - umax) + (1u << egk);
                    const int nb = (31 - __builtin_clz(val)) - egk;
                    const int ectx = base_eg + prec * 5;
                    for (int k = 0; k <= nb; ++k)
                        bac.encode(cabac, ectx + (k < 4 ? k : 4), k < nb ? 1 : 0, 5);
                    for (int bi = nb + egk - 1; bi >= 0; --bi)
                        bac.encode_bypass((val >> bi) & 1u);
                }
                const int u = ad * 2 > 96 ? 96 : ad * 2;
                avg = (avg < 0) ? u : ((avg * 3 + u) >> 2);
            } else {
                avg = (avg < 0) ? 0 : ((avg * 3) >> 2);
            }
        }
    };

    if (!any_hist) {
        encode_rms(1);
    } else if (all_r_zero) {
        bac.encode(cabac, CABAC_CTX_SR_HDR + 0, 1, 4);
    } else {
        bac.encode(cabac, CABAC_CTX_SR_HDR + 0, 0, 4);
        int min_h = std::min({h_rms[0], h_rms[1], h_rms[2], h_rms[3]});
        uint32_t cs[4];
        for (int m = 0; m < 4; ++m)
            cs[m] = (h_rms[m] <= min_h + 12) ? score_rms(m) : (UINT32_MAX / 2u);
        if (cs[3] < UINT32_MAX / 2u) {
            uint32_t d0_c = g_cabac_cost.bit_cost(prob[CABAC_CTX_SR_HDR + 4], d0_8 != 0 ? 1 : 0);
            if (d0_8 != 0) {
                d0_c += g_cabac_cost.bit_cost(prob[CABAC_CTX_SR_HDR + 5], d0_8 > 0 ? 1 : 0);
                const int ad = std::abs(d0_8) - 1;
                for (int k = 0; k < 48; ++k) {
                    const int more = k < ad ? 1 : 0;
                    d0_c += g_cabac_cost.bit_cost(prob[CABAC_CTX_SR_HDR + 6 + (k < 4 ? k : 4)], more);
                    if (!more) break;
                }
            }
            cs[3] += d0_c;
        }
        int bm = 0;
        for (int m = 1; m < 4; ++m) if (cs[m] < cs[bm]) bm = m;
        bac.encode(cabac, CABAC_CTX_SR_HDR + 1, bm >= 2 ? 1 : 0, 4);
        bac.encode(cabac, CABAC_CTX_SR_HDR + (bm < 2 ? 2 : 3), bm & 1, 4);
        if (bm == 3) {
            bac.encode(cabac, CABAC_CTX_SR_HDR + 4, d0_8 != 0 ? 1 : 0, 4);
            if (d0_8 != 0) {
                bac.encode(cabac, CABAC_CTX_SR_HDR + 5, d0_8 > 0 ? 1 : 0, 4);
                const int ad = std::abs(d0_8) - 1;
                for (int k = 0; k < 48; ++k) {
                    const int more = k < ad ? 1 : 0;
                    bac.encode(cabac, CABAC_CTX_SR_HDR + 6 + (k < 4 ? k : 4), more, 4);
                    if (!more) break;
                }
            }
        }
        encode_rms(bm);
    }

    if (all_s_match || all_s_zero) {
        bac.encode(cabac, CABAC_CTX_SH_HDR + 0, 1, 5);
        bac.encode(cabac, CABAC_CTX_SH_HDR + 1, all_s_match ? 1 : 0, 5);
    } else {
        bac.encode(cabac, CABAC_CTX_SH_HDR + 0, 0, 5);
        int prev_sh = 0;
        for (int n = 0; n < count; ++n) {
            const int sh = cshape[n];
            const int psh = hshape[n];
            const int eq_ft = (prev_sh == psh) ? 1 : 0;
            const int is_z  = (prev_sh == 0) ? 1 : 0;
            if (sh == prev_sh) {
                bac.encode(cabac, CABAC_CTX_SH_EQF + eq_ft * 2 + is_z, 1, 5);
            } else {
                bac.encode(cabac, CABAC_CTX_SH_EQF + eq_ft * 2 + is_z, 0, 5);
                bool done = false;
                if (!eq_ft) {
                    const int ctx_t = CABAC_CTX_SH_EQT + is_z * 2 + (psh == 0 ? 1 : 0);
                    if (sh == psh) {
                        bac.encode(cabac, ctx_t, 1, 5);
                        done = true;
                    } else {
                        bac.encode(cabac, ctx_t, 0, 5);
                    }
                }
                if (!done && prev_sh != 0 && (eq_ft || psh != 0)) {
                    if (sh == 0) {
                        bac.encode(cabac, CABAC_CTX_SH_EQZ + cnoise[n], 1, 5);
                        done = true;
                    } else {
                        bac.encode(cabac, CABAC_CTX_SH_EQZ + cnoise[n], 0, 5);
                    }
                }
                if (!done) {
                    int node = 1;
                    for (int q = 3; q >= 0; --q) {
                        const int bit = (sh >> q) & 1;
                        if (q == 0) {
                            const int c0 = (node << 1) - 16;
                            const int c1 = c0 | 1;
                            const bool bad0 = (c0 == prev_sh) || (!eq_ft && c0 == psh) || (c0 == 0);
                            const bool bad1 = (c1 == prev_sh) || (!eq_ft && c1 == psh);
                            if (bad0 != bad1) break;
                        }
                        const int fb = (prev_sh >> q) & 1;
                        const int tb = (psh >> q) & 1;
                        bac.encode(cabac, cabac_idx_sh_tree(node, fb, tb), bit, 5);
                        node = (node << 1) | bit;
                    }
                }
            }
            prev_sh = sh;
        }
    }
}

template <typename ReaderT>
inline void cabac_decode_sbr(
    BacDec<ReaderT>& bac,
    CabacState& cabac,
    const std::vector<int>& sbr_indices,
    int bands,
    uint8_t* noise_flag_out,
    uint32_t* rms_idx_out,
    uint8_t* shape_mask_out,
    bool can_state_pred,
    const ModeState& st)
{
    cabac.ensure_init();
    const int count = std::min(static_cast<int>(sbr_indices.size()), 64);
    if (count == 0) return;

    const size_t pvalid_sz = st.prev_sbr_valid.size();
    const uint8_t* pvalid = st.prev_sbr_valid.data();
    const uint8_t* pnoise = st.prev_sbr_noise.data();
    const uint32_t* prms  = st.prev_sbr_rms.data();
    const uint8_t* pshape = st.prev_sbr_shape.data();

    uint8_t sbits[64], cnoise[64], hvalid[64], hnoise[64], hshape[64];
    int16_t hrms[64];
    bool any_hist = false;
    for (int n = 0; n < count; ++n) {
        const int b = sbr_indices[n];
        const bool hp = can_state_pred && static_cast<size_t>(b) < pvalid_sz && pvalid[b];
        sbits[n]  = static_cast<uint8_t>(sbr_bits(b, bands));
        hvalid[n] = hp ? 1u : 0u;
        hnoise[n] = hp ? (pnoise[b] ? 1u : 0u) : 1u;
        hrms[n]   = hp ? static_cast<int16_t>(prms[b]) : -1;
        hshape[n] = hp ? (pshape[b] & 0x0Fu) : 0u;
        any_hist |= hp;
    }

    if (bac.decode(cabac, CABAC_CTX_SN_HDR, 4) != 0) {
        for (int n = 0; n < count; ++n) {
            cnoise[n] = hnoise[n];
            noise_flag_out[sbr_indices[n]] = hnoise[n];
        }
    } else {
        int prev_n = 1;
        for (int n = 0; n < count; ++n) {
            const int hi = (sbr_indices[n] >= bands / 2) ? 1 : 0;
            const int nf = bac.decode(cabac, cabac_idx_sn_bit(hnoise[n], prev_n, hi), 4);
            cnoise[n] = static_cast<uint8_t>(nf);
            noise_flag_out[sbr_indices[n]] = static_cast<uint8_t>(nf);
            prev_n = nf;
        }
    }

    int rms_mode = 1;
    int d0_8 = 0;
    bool all_r_zero = false;
    if (any_hist) {
        if (bac.decode(cabac, CABAC_CTX_SR_HDR + 0, 4) != 0) {
            all_r_zero = true;
        } else {
            const int hi_m = bac.decode(cabac, CABAC_CTX_SR_HDR + 1, 4);
            const int lo_m = bac.decode(cabac, CABAC_CTX_SR_HDR + (hi_m ? 3 : 2), 4);
            rms_mode = (hi_m << 1) | lo_m;
            if (rms_mode == 3) {
                if (bac.decode(cabac, CABAC_CTX_SR_HDR + 4, 4) != 0) {
                    const int sgn = bac.decode(cabac, CABAC_CTX_SR_HDR + 5, 4);
                    int ad = 0;
                    for (int k = 0; k < 48; ++k) {
                        if (bac.decode(cabac, CABAC_CTX_SR_HDR + 6 + (k < 4 ? k : 4), 4) == 0) break;
                        ++ad;
                    }
                    d0_8 = sgn ? (ad + 1) : -(ad + 1);
                }
            }
        }
    }

    if (all_r_zero) {
        for (int n = 0; n < count; ++n)
            rms_idx_out[sbr_indices[n]] = static_cast<uint32_t>(hrms[n]);
    } else {
        uint16_t* __restrict prob = cabac.prob;
        uint16_t* __restrict p_nz_base  = prob + CABAC_CTX_SR_NZ  + rms_mode * 12;
        uint16_t* __restrict p_sgn_base = prob + CABAC_CTX_SR_SGN + rms_mode * 4;
        uint16_t* __restrict p_mag_base = prob + CABAC_CTX_SR_MAG + rms_mode * 60;
        uint16_t* __restrict p_eg_base  = prob + CABAC_CTX_SR_EG  + rms_mode * 10;
        const int d0_6 = rebits(d0_8, 8, 6);
        int prev_r = -1, prev_hr = -1, prev_b = -1, prev_sb = 6, avg = -1;
        for (int n = 0; n < count; ++n) {
            const int b = sbr_indices[n];
            const int sb = sbits[n];
            const int max_v = (1 << sb) - 1;
            int pv;
            if (rms_mode == 0) {
                pv = hvalid[n] ? hrms[n]
                               : ((prev_r >= 0) ? wpt_gain_pred_idx(prev_r, prev_sb, prev_b, sb, b, bands) : -1);
            } else if (rms_mode == 3) {
                if (hvalid[n]) {
                    const int sh_d0 = (sb == 8) ? d0_8 : (sb == 6 ? d0_6 : rebits(d0_8, 8, sb));
                    pv = std::clamp(hrms[n] + sh_d0, 0, max_v);
                } else {
                    pv = (prev_r >= 0) ? wpt_gain_pred_idx(prev_r, prev_sb, prev_b, sb, b, bands) : -1;
                }
            } else if (rms_mode == 1) {
                pv = (prev_r >= 0) ? wpt_gain_pred_idx(prev_r, prev_sb, prev_b, sb, b, bands) : -1;
            } else {
                const int fg = (prev_r >= 0) ? wpt_gain_pred_idx(prev_r, prev_sb, prev_b, sb, b, bands) : -1;
                if (prev_r >= 0 && hvalid[n] && prev_hr >= 0) {
                    const int phg = wpt_gain_pred_idx(prev_hr, prev_sb, prev_b, sb, b, bands);
                    pv = std::clamp(fg + (hrms[n] - phg), 0, max_v);
                } else {
                    pv = (fg >= 0) ? fg : (hvalid[n] ? hrms[n] : -1);
                }
            }
            int cur;
            if (pv < 0) {
                cur = 0;
                for (int bi = 0; bi < sb; ++bi) cur = (cur << 1) | bac.decode_bypass();
            } else {
                const int prec = sb < 8 ? 1 : 0;
                const int ab = cabac_sbr_ab(avg);
                int err = 0;
                if (bac.decode_p(p_nz_base[prec * 6 + ab], 5) != 0) {
                    int sgn;
                    if (pv > 0 && pv < max_v) {
                        const int pvs = pv < (1 << (sb - 2)) ? 0 : 1;
                        sgn = bac.decode_p(p_sgn_base[prec * 2 + pvs], 5);
                    } else {
                        sgn = (pv == 0) ? 1 : 0;
                    }
                    const int umax = prec ? 5 : 7;
                    uint16_t* __restrict pmag = p_mag_base + (prec * 6 + ab) * 5;
                    int mag = 0;
                    for (int k = 0; k < umax; ++k) {
                        if (bac.decode_p(pmag[k < 4 ? k : 4], 5) == 0) break;
                        ++mag;
                    }
                    if (mag == umax) {
                        const int egk = prec ? 0 : 1;
                        uint16_t* __restrict peg = p_eg_base + prec * 5;
                        int nb = 0;
                        while (bac.decode_p(peg[nb < 4 ? nb : 4], 5) != 0 && nb < 15) ++nb;
                        uint32_t val = 1u;
                        for (int bi = 0; bi < nb + egk; ++bi)
                            val = (val << 1) | static_cast<uint32_t>(bac.decode_bypass());
                        mag = umax + static_cast<int>(val - (1u << egk));
                    }
                    err = sgn ? (mag + 1) : -(mag + 1);
                }
                cur = std::clamp(pv + err, 0, max_v);
                const int u = std::min((err < 0 ? -err : err) * 2, 96);
                avg = (avg < 0) ? u : ((avg * 3 + u) >> 2);
            }
            rms_idx_out[b] = static_cast<uint32_t>(cur);
            prev_r = cur; prev_hr = hvalid[n] ? hrms[n] : -1; prev_b = b; prev_sb = sb;
        }
    }

    if (bac.decode(cabac, CABAC_CTX_SH_HDR + 0, 5) != 0) {
        const bool is_match = bac.decode(cabac, CABAC_CTX_SH_HDR + 1, 5) != 0;
        for (int n = 0; n < count; ++n)
            shape_mask_out[sbr_indices[n]] = is_match ? hshape[n] : 0u;
    } else {
        int prev_sh = 0;
        for (int n = 0; n < count; ++n) {
            const int psh = hshape[n];
            const int eq_ft = (prev_sh == psh) ? 1 : 0;
            const int is_z  = (prev_sh == 0) ? 1 : 0;
            int sh;
            if (bac.decode(cabac, CABAC_CTX_SH_EQF + eq_ft * 2 + is_z, 5) != 0) {
                sh = prev_sh;
            } else {
                bool done = false;
                sh = 0;
                if (!eq_ft) {
                    const int ctx_t = CABAC_CTX_SH_EQT + is_z * 2 + (psh == 0 ? 1 : 0);
                    if (bac.decode(cabac, ctx_t, 5) != 0) { sh = psh; done = true; }
                }
                if (!done && prev_sh != 0 && (eq_ft || psh != 0)) {
                    if (bac.decode(cabac, CABAC_CTX_SH_EQZ + cnoise[n], 5) != 0) { sh = 0; done = true; }
                }
                if (!done) {
                    int node = 1;
                    for (int q = 3; q >= 0; --q) {
                        int bit;
                        if (q == 0) {
                            const int c0 = (node << 1) - 16;
                            const int c1 = c0 | 1;
                            const bool bad0 = (c0 == prev_sh) || (!eq_ft && c0 == psh) || (c0 == 0);
                            const bool bad1 = (c1 == prev_sh) || (!eq_ft && c1 == psh);
                            if (bad0 && !bad1) { node = (node << 1) | 1; break; }
                            if (bad1 && !bad0) { node = (node << 1) | 0; break; }
                        }
                        const int fb = (prev_sh >> q) & 1;
                        const int tb = (psh >> q) & 1;
                        bit = bac.decode(cabac, cabac_idx_sh_tree(node, fb, tb), 5);
                        node = (node << 1) | bit;
                    }
                    sh = node - 16;
                }
            }
            shape_mask_out[sbr_indices[n]] = static_cast<uint8_t>(sh);
            prev_sh = sh;
        }
    }
}
