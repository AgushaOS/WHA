#pragma once
/*
 * High-speed header-only 2048-point Real FFT (R2C / C2R) for WHA PowCodec.
 * Uses 1024-point SoA Stockham Radix-4 complex FFT (4^5 = 1024) with native
 * AVX-512F (16-wide) on Zen 5 / AVX-512 CPUs and AVX2+FMA (8-wide) fallback.
 *
 * Output convention matches FFTW3F fftwf_plan_dft_r2c_1d / c2r_1d(2048):
 *   - r2c produces NBINS = 1025 complex bins in SoA arrays (re[1025], im[1025])
 *   - c2r produces 2048 unnormalized real samples: c2r(r2c(x)) == 2048 * x
 */

#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace wha_fft {

struct Tables2048 {
    /* Stockham radix-4 twiddles: W_{4m}^j = cos(2*pi*j/(4m)) - i*sin(2*pi*j/(4m))
       Stage 0 (m=1) has all twiddles == 1. */
    alignas(64) float s1_c1[16], s1_s1[16], s1_c2[16], s1_s2[16], s1_c3[16], s1_s3[16];
    alignas(64) float s2_c1[16], s2_s1[16], s2_c2[16], s2_s2[16], s2_c3[16], s2_s3[16];
    alignas(64) float s3_c1[64], s3_s1[64], s3_c2[64], s3_s2[64], s3_c3[64], s3_s3[64];
    alignas(64) float s4_c1[256], s4_s1[256], s4_c2[256], s4_s2[256], s4_c3[256], s4_s3[256];

    /* Real-FFT unpack/pack twiddles for k = 0..511: cos/sin(2*pi*k/2048) */
    alignas(64) float rc[512], rs[512];

    Tables2048() {
        auto fill_stage = [](int m, float* c1, float* s1, float* c2, float* s2,
                             float* c3, float* s3, int repeat) {
            const double base = 2.0 * M_PI / static_cast<double>(4 * m);
            for (int r = 0; r < repeat; ++r) {
                for (int j = 0; j < m; ++j) {
                    const int idx = r * m + j;
                    const double a1 = base * j;
                    const double a2 = a1 * 2.0;
                    const double a3 = a1 * 3.0;
                    c1[idx] = static_cast<float>(std::cos(a1));
                    s1[idx] = static_cast<float>(std::sin(a1));
                    c2[idx] = static_cast<float>(std::cos(a2));
                    s2[idx] = static_cast<float>(std::sin(a2));
                    c3[idx] = static_cast<float>(std::cos(a3));
                    s3[idx] = static_cast<float>(std::sin(a3));
                }
            }
        };
        fill_stage(4,   s1_c1, s1_s1, s1_c2, s1_s2, s1_c3, s1_s3, 4);
        fill_stage(16,  s2_c1, s2_s1, s2_c2, s2_s2, s2_c3, s2_s3, 1);
        fill_stage(64,  s3_c1, s3_s1, s3_c2, s3_s2, s3_c3, s3_s3, 1);
        fill_stage(256, s4_c1, s4_s1, s4_c2, s4_s2, s4_c3, s4_s3, 1);

        const double rbase = 2.0 * M_PI / 2048.0;
        for (int k = 0; k < 512; ++k) {
            rc[k] = static_cast<float>(std::cos(rbase * k));
            rs[k] = static_cast<float>(std::sin(rbase * k));
        }
    }
};

inline const Tables2048& tables2048() {
    static const Tables2048 tbl;
    return tbl;
}

#if defined(__AVX512F__)

static inline void store4_interleaved_16(float* __restrict dst,
                                         __m512 y0, __m512 y1,
                                         __m512 y2, __m512 y3) {
    /* Input: 16 groups of (y0[i], y1[i], y2[i], y3[i])
       Output: 64 contiguous floats dst[4*i + r] */
    const __m512 t0 = _mm512_unpacklo_ps(y0, y1);
    const __m512 t1 = _mm512_unpackhi_ps(y0, y1);
    const __m512 t2 = _mm512_unpacklo_ps(y2, y3);
    const __m512 t3 = _mm512_unpackhi_ps(y2, y3);

    const __m512 q0 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(t0), _mm512_castps_pd(t2)));
    const __m512 q1 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(t0), _mm512_castps_pd(t2)));
    const __m512 q2 = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(t1), _mm512_castps_pd(t3)));
    const __m512 q3 = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(t1), _mm512_castps_pd(t3)));

    /* Now q0 has groups {0, 4, 8, 12}, q1 has {1, 5, 9, 13},
           q2 has {2, 6, 10, 14}, q3 has {3, 7, 11, 15} (each group = 128-bit = 4 floats).
       Transpose 4x4 of 128-bit lanes! */
    const __m512 u0 = _mm512_shuffle_f32x4(q0, q1, 0x88); /* {0, 8, 1, 9}   */
    const __m512 u1 = _mm512_shuffle_f32x4(q0, q1, 0xDD); /* {4, 12, 5, 13} */
    const __m512 u2 = _mm512_shuffle_f32x4(q2, q3, 0x88); /* {2, 10, 3, 11} */
    const __m512 u3 = _mm512_shuffle_f32x4(q2, q3, 0xDD); /* {6, 14, 7, 15} */

    _mm512_store_ps(dst + 0,  _mm512_shuffle_f32x4(u0, u2, 0x88)); /* {0, 1, 2, 3}     */
    _mm512_store_ps(dst + 16, _mm512_shuffle_f32x4(u1, u3, 0x88)); /* {4, 5, 6, 7}     */
    _mm512_store_ps(dst + 32, _mm512_shuffle_f32x4(u0, u2, 0xDD)); /* {8, 9, 10, 11}   */
    _mm512_store_ps(dst + 48, _mm512_shuffle_f32x4(u1, u3, 0xDD)); /* {12, 13, 14, 15} */
}

static inline void store4_blocks4_16(float* __restrict dst,
                                     __m512 y0, __m512 y1,
                                     __m512 y2, __m512 y3) {
    /* Each y_r holds 4 groups of 4 floats (128-bit lanes g=0,1,2,3).
       We want dst[16*g + 4*r + 0..3] = lane g of y_r!
       Exact 4x4 transpose of 128-bit lanes! */
    const __m512 u0 = _mm512_shuffle_f32x4(y0, y1, 0x88); /* {y0[0], y0[2], y1[0], y1[2]} */
    const __m512 u1 = _mm512_shuffle_f32x4(y0, y1, 0xDD); /* {y0[1], y0[3], y1[1], y1[3]} */
    const __m512 u2 = _mm512_shuffle_f32x4(y2, y3, 0x88); /* {y2[0], y2[2], y3[0], y3[2]} */
    const __m512 u3 = _mm512_shuffle_f32x4(y2, y3, 0xDD); /* {y2[1], y2[3], y3[1], y3[3]} */

    _mm512_store_ps(dst + 0,  _mm512_shuffle_f32x4(u0, u2, 0x88)); /* g=0: y0[0],y1[0],y2[0],y3[0] */
    _mm512_store_ps(dst + 16, _mm512_shuffle_f32x4(u1, u3, 0x88)); /* g=1: y0[1],y1[1],y2[1],y3[1] */
    _mm512_store_ps(dst + 32, _mm512_shuffle_f32x4(u0, u2, 0xDD)); /* g=2: y0[2],y1[2],y2[2],y3[2] */
    _mm512_store_ps(dst + 48, _mm512_shuffle_f32x4(u1, u3, 0xDD)); /* g=3: y0[3],y1[3],y2[3],y3[3] */
}

template <bool INV>
static inline void cmul_512(__m512 xr, __m512 xi, __m512 c, __m512 s,
                            __m512& yr, __m512& yi) {
    if constexpr (!INV) {
        /* (xr + i*xi) * (c - i*s) = (xr*c + xi*s) + i*(xi*c - xr*s) */
        yr = _mm512_fmadd_ps(xr, c, _mm512_mul_ps(xi, s));
        yi = _mm512_fnmadd_ps(xr, s, _mm512_mul_ps(xi, c));
    } else {
        /* (xr + i*xi) * (c + i*s) = (xr*c - xi*s) + i*(xi*c + xr*s) */
        yr = _mm512_fnmadd_ps(xi, s, _mm512_mul_ps(xr, c));
        yi = _mm512_fmadd_ps(xr, s, _mm512_mul_ps(xi, c));
    }
}

template <bool INV>
static inline void radix4_512(__m512 a0r, __m512 a0i,
                              __m512 a1r, __m512 a1i,
                              __m512 a2r, __m512 a2i,
                              __m512 a3r, __m512 a3i,
                              __m512& y0r, __m512& y0i,
                              __m512& y1r, __m512& y1i,
                              __m512& y2r, __m512& y2i,
                              __m512& y3r, __m512& y3i) {
    const __m512 t0r = _mm512_add_ps(a0r, a2r);
    const __m512 t0i = _mm512_add_ps(a0i, a2i);
    const __m512 t1r = _mm512_sub_ps(a0r, a2r);
    const __m512 t1i = _mm512_sub_ps(a0i, a2i);
    const __m512 t2r = _mm512_add_ps(a1r, a3r);
    const __m512 t2i = _mm512_add_ps(a1i, a3i);
    const __m512 t3r = _mm512_sub_ps(a1r, a3r);
    const __m512 t3i = _mm512_sub_ps(a1i, a3i);

    y0r = _mm512_add_ps(t0r, t2r);
    y0i = _mm512_add_ps(t0i, t2i);
    y2r = _mm512_sub_ps(t0r, t2r);
    y2i = _mm512_sub_ps(t0i, t2i);
    if constexpr (!INV) {
        y1r = _mm512_add_ps(t1r, t3i);
        y1i = _mm512_sub_ps(t1i, t3r);
        y3r = _mm512_sub_ps(t1r, t3i);
        y3i = _mm512_add_ps(t1i, t3r);
    } else {
        y1r = _mm512_sub_ps(t1r, t3i);
        y1i = _mm512_add_ps(t1i, t3r);
        y3r = _mm512_add_ps(t1r, t3i);
        y3i = _mm512_sub_ps(t1i, t3r);
    }
}

/* 1024-point SoA complex FFT (in a_re/a_im, result written to b_re/b_im after 5 stages). */
template <bool INV>
static inline void fft1024_soa(float* __restrict a_re, float* __restrict a_im,
                               float* __restrict b_re, float* __restrict b_im) {
    const Tables2048& tbl = tables2048();

    /* Stage 0: m=1, q=256 (a -> b), no twiddles */
    for (int k = 0; k < 256; k += 16) {
        __m512 y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
        radix4_512<INV>(
            _mm512_load_ps(a_re + k),       _mm512_load_ps(a_im + k),
            _mm512_load_ps(a_re + k + 256), _mm512_load_ps(a_im + k + 256),
            _mm512_load_ps(a_re + k + 512), _mm512_load_ps(a_im + k + 512),
            _mm512_load_ps(a_re + k + 768), _mm512_load_ps(a_im + k + 768),
            y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i);
        store4_interleaved_16(b_re + 4 * k, y0r, y1r, y2r, y3r);
        store4_interleaved_16(b_im + 4 * k, y0i, y1i, y2i, y3i);
    }

    /* Stage 1: m=4, q=64 (b -> a), 4 groups of 4 per __m512 */
    {
        const __m512 c1 = _mm512_load_ps(tbl.s1_c1), s1 = _mm512_load_ps(tbl.s1_s1);
        const __m512 c2 = _mm512_load_ps(tbl.s1_c2), s2 = _mm512_load_ps(tbl.s1_s2);
        const __m512 c3 = _mm512_load_ps(tbl.s1_c3), s3 = _mm512_load_ps(tbl.s1_s3);
        for (int k = 0; k < 64; k += 4) {
            const int off = k * 4;
            __m512 a1r, a1i, a2r, a2i, a3r, a3i;
            cmul_512<INV>(_mm512_load_ps(b_re + off + 256), _mm512_load_ps(b_im + off + 256), c1, s1, a1r, a1i);
            cmul_512<INV>(_mm512_load_ps(b_re + off + 512), _mm512_load_ps(b_im + off + 512), c2, s2, a2r, a2i);
            cmul_512<INV>(_mm512_load_ps(b_re + off + 768), _mm512_load_ps(b_im + off + 768), c3, s3, a3r, a3i);
            __m512 y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
            radix4_512<INV>(
                _mm512_load_ps(b_re + off), _mm512_load_ps(b_im + off),
                a1r, a1i, a2r, a2i, a3r, a3i,
                y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i);
            store4_blocks4_16(a_re + 16 * k, y0r, y1r, y2r, y3r);
            store4_blocks4_16(a_im + 16 * k, y0i, y1i, y2i, y3i);
        }
    }

    /* Stage 2: m=16, q=16 (a -> b), exact 1x __m512 per sub-DFT, zero shuffles! */
    {
        const __m512 c1 = _mm512_load_ps(tbl.s2_c1), s1 = _mm512_load_ps(tbl.s2_s1);
        const __m512 c2 = _mm512_load_ps(tbl.s2_c2), s2 = _mm512_load_ps(tbl.s2_s2);
        const __m512 c3 = _mm512_load_ps(tbl.s2_c3), s3 = _mm512_load_ps(tbl.s2_s3);
        for (int k = 0; k < 16; ++k) {
            const int in_off  = k * 16;
            const int out_off = k * 64;
            __m512 a1r, a1i, a2r, a2i, a3r, a3i;
            cmul_512<INV>(_mm512_load_ps(a_re + in_off + 256), _mm512_load_ps(a_im + in_off + 256), c1, s1, a1r, a1i);
            cmul_512<INV>(_mm512_load_ps(a_re + in_off + 512), _mm512_load_ps(a_im + in_off + 512), c2, s2, a2r, a2i);
            cmul_512<INV>(_mm512_load_ps(a_re + in_off + 768), _mm512_load_ps(a_im + in_off + 768), c3, s3, a3r, a3i);
            __m512 y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
            radix4_512<INV>(
                _mm512_load_ps(a_re + in_off), _mm512_load_ps(a_im + in_off),
                a1r, a1i, a2r, a2i, a3r, a3i,
                y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i);
            _mm512_store_ps(b_re + out_off,      y0r); _mm512_store_ps(b_im + out_off,      y0i);
            _mm512_store_ps(b_re + out_off + 16, y1r); _mm512_store_ps(b_im + out_off + 16, y1i);
            _mm512_store_ps(b_re + out_off + 32, y2r); _mm512_store_ps(b_im + out_off + 32, y2i);
            _mm512_store_ps(b_re + out_off + 48, y3r); _mm512_store_ps(b_im + out_off + 48, y3i);
        }
    }

    /* Stage 3: m=64, q=4 (b -> a), 4x __m512 per sub-DFT, zero shuffles! */
    for (int k = 0; k < 4; ++k) {
        const int in_base  = k * 64;
        const int out_base = k * 256;
        for (int j = 0; j < 64; j += 16) {
            const int io = in_base + j;
            const int oo = out_base + j;
            __m512 a1r, a1i, a2r, a2i, a3r, a3i;
            cmul_512<INV>(_mm512_load_ps(b_re + io + 256), _mm512_load_ps(b_im + io + 256),
                          _mm512_load_ps(tbl.s3_c1 + j),   _mm512_load_ps(tbl.s3_s1 + j), a1r, a1i);
            cmul_512<INV>(_mm512_load_ps(b_re + io + 512), _mm512_load_ps(b_im + io + 512),
                          _mm512_load_ps(tbl.s3_c2 + j),   _mm512_load_ps(tbl.s3_s2 + j), a2r, a2i);
            cmul_512<INV>(_mm512_load_ps(b_re + io + 768), _mm512_load_ps(b_im + io + 768),
                          _mm512_load_ps(tbl.s3_c3 + j),   _mm512_load_ps(tbl.s3_s3 + j), a3r, a3i);
            __m512 y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
            radix4_512<INV>(
                _mm512_load_ps(b_re + io), _mm512_load_ps(b_im + io),
                a1r, a1i, a2r, a2i, a3r, a3i,
                y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i);
            _mm512_store_ps(a_re + oo,       y0r); _mm512_store_ps(a_im + oo,       y0i);
            _mm512_store_ps(a_re + oo + 64,  y1r); _mm512_store_ps(a_im + oo + 64,  y1i);
            _mm512_store_ps(a_re + oo + 128, y2r); _mm512_store_ps(a_im + oo + 128, y2i);
            _mm512_store_ps(a_re + oo + 192, y3r); _mm512_store_ps(a_im + oo + 192, y3i);
        }
    }

    /* Stage 4: m=256, q=1 (a -> b), 16x __m512, zero shuffles! */
    for (int j = 0; j < 256; j += 16) {
        __m512 a1r, a1i, a2r, a2i, a3r, a3i;
        cmul_512<INV>(_mm512_load_ps(a_re + j + 256), _mm512_load_ps(a_im + j + 256),
                      _mm512_load_ps(tbl.s4_c1 + j),  _mm512_load_ps(tbl.s4_s1 + j), a1r, a1i);
        cmul_512<INV>(_mm512_load_ps(a_re + j + 512), _mm512_load_ps(a_im + j + 512),
                      _mm512_load_ps(tbl.s4_c2 + j),  _mm512_load_ps(tbl.s4_s2 + j), a2r, a2i);
        cmul_512<INV>(_mm512_load_ps(a_re + j + 768), _mm512_load_ps(a_im + j + 768),
                      _mm512_load_ps(tbl.s4_c3 + j),  _mm512_load_ps(tbl.s4_s3 + j), a3r, a3i);
        __m512 y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
        radix4_512<INV>(
            _mm512_load_ps(a_re + j), _mm512_load_ps(a_im + j),
            a1r, a1i, a2r, a2i, a3r, a3i,
            y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i);
        _mm512_store_ps(b_re + j,       y0r); _mm512_store_ps(b_im + j,       y0i);
        _mm512_store_ps(b_re + j + 256, y1r); _mm512_store_ps(b_im + j + 256, y1i);
        _mm512_store_ps(b_re + j + 512, y2r); _mm512_store_ps(b_im + j + 512, y2i);
        _mm512_store_ps(b_re + j + 768, y3r); _mm512_store_ps(b_im + j + 768, y3i);
    }
}

/* Fused windowed R2C(2048): reads real[0..2047] * win[0..2047], writes spec_re/im[0..1024]. */
static inline void r2c_2048_windowed(const float* __restrict x,
                                     const float* __restrict win,
                                     float* __restrict spec_re,
                                     float* __restrict spec_im,
                                     float* __restrict tmp_re,
                                     float* __restrict tmp_im) {
    /* Load 2048 real samples * win, split even -> tmp_re[0..1023], odd -> tmp_im[0..1023] */
    const __m512i idx_even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i idx_odd  = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    for (int k = 0; k < 1024; k += 16) {
        const __m512 v0 = _mm512_mul_ps(_mm512_loadu_ps(x + 2 * k),      _mm512_loadu_ps(win + 2 * k));
        const __m512 v1 = _mm512_mul_ps(_mm512_loadu_ps(x + 2 * k + 16), _mm512_loadu_ps(win + 2 * k + 16));
        _mm512_store_ps(tmp_re + k, _mm512_permutex2var_ps(v0, idx_even, v1));
        _mm512_store_ps(tmp_im + k, _mm512_permutex2var_ps(v0, idx_odd,  v1));
    }

    /* 1024-pt complex FFT: tmp -> spec (first 1024 floats hold Z[0..1023]) */
    fft1024_soa<false>(tmp_re, tmp_im, spec_re, spec_im);

    /* Unpack real spectrum in-place on spec_re/spec_im [0..1024] */
    const Tables2048& tbl = tables2048();
    const float z0r = spec_re[0], z0i = spec_im[0];
    const float z512r = spec_re[512], z512i = spec_im[512];

    const __m512 half = _mm512_set1_ps(0.5f);
    const __m512i rev16 = _mm512_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);

    /* k = 1..511 in 16-wide chunks starting at k = 1 (31 full vectors: 1..496, then tail 497..511) */
    int k = 1;
    for (; k + 16 <= 512; k += 16) {
        const int m_lo = 1024 - (k + 15); /* spec[m_lo .. m_lo+15] reversed == spec[1024-k .. 1024-(k+15)] */
        const __m512 zkr = _mm512_loadu_ps(spec_re + k);
        const __m512 zki = _mm512_loadu_ps(spec_im + k);
        const __m512 zmr = _mm512_permutexvar_ps(rev16, _mm512_loadu_ps(spec_re + m_lo));
        const __m512 zmi = _mm512_permutexvar_ps(rev16, _mm512_loadu_ps(spec_im + m_lo));

        const __m512 er = _mm512_mul_ps(half, _mm512_add_ps(zkr, zmr));
        const __m512 ei = _mm512_mul_ps(half, _mm512_sub_ps(zki, zmi));
        const __m512 or_ = _mm512_mul_ps(half, _mm512_add_ps(zki, zmi));
        const __m512 oi  = _mm512_mul_ps(half, _mm512_sub_ps(zmr, zkr));

        const __m512 ck = _mm512_loadu_ps(tbl.rc + k);
        const __m512 sk = _mm512_loadu_ps(tbl.rs + k);
        const __m512 tr = _mm512_fmadd_ps(ck, or_, _mm512_mul_ps(sk, oi));
        const __m512 ti = _mm512_fnmadd_ps(sk, or_, _mm512_mul_ps(ck, oi));

        _mm512_storeu_ps(spec_re + k, _mm512_add_ps(er, tr));
        _mm512_storeu_ps(spec_im + k, _mm512_add_ps(ei, ti));
        _mm512_storeu_ps(spec_re + m_lo, _mm512_permutexvar_ps(rev16, _mm512_sub_ps(er, tr)));
        _mm512_storeu_ps(spec_im + m_lo, _mm512_permutexvar_ps(rev16, _mm512_sub_ps(ti, ei)));
    }
    for (; k < 512; ++k) {
        const int m = 1024 - k;
        const float zkr = spec_re[k], zki = spec_im[k];
        const float zmr = spec_re[m], zmi = spec_im[m];
        const float er  = 0.5f * (zkr + zmr);
        const float ei  = 0.5f * (zki - zmi);
        const float or_ = 0.5f * (zki + zmi);
        const float oi  = 0.5f * (zmr - zkr);
        const float ck = tbl.rc[k], sk = tbl.rs[k];
        const float tr = ck * or_ + sk * oi;
        const float ti = ck * oi - sk * or_;
        spec_re[k] = er + tr;
        spec_im[k] = ei + ti;
        spec_re[m] = er - tr;
        spec_im[m] = ti - ei;
    }

    spec_re[0]    = z0r + z0i;
    spec_im[0]    = 0.0f;
    spec_re[512]  = z512r;
    spec_im[512]  = -z512i;
    spec_re[1024] = z0r - z0i;
    spec_im[1024] = 0.0f;
}

/* C2R(2048): reads spec_re/im[0..1024], produces 2048 real samples interleaved
   into tmp_re[0..1023] (even) and tmp_im[0..1023] (odd), then writes windowed
   OLA directly:
     out_hop[0..1023] = prev_ola[0..1023] + time[0..1023]*win_scaled[0..1023] (all * inv_win_norm)
     prev_ola[0..1023] = time[1024..2047]*win_scaled[1024..2047]
*/
static inline void c2r_2048_raw(const float* __restrict spec_re,
                                const float* __restrict spec_im,
                                float* __restrict a_re,
                                float* __restrict a_im,
                                float* __restrict b_re,
                                float* __restrict b_im,
                                float* __restrict out_real) {
    const Tables2048& tbl = tables2048();
    const __m512i rev16 = _mm512_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);

    a_re[0]   = spec_re[0] + spec_re[1024];
    a_im[0]   = spec_re[0] - spec_re[1024];
    a_re[512] = 2.0f * spec_re[512];
    a_im[512] = -2.0f * spec_im[512];

    int k = 1;
    for (; k + 16 <= 512; k += 16) {
        const int m_lo = 1024 - (k + 15);
        const __m512 xkr = _mm512_loadu_ps(spec_re + k);
        const __m512 xki = _mm512_loadu_ps(spec_im + k);
        const __m512 xmr = _mm512_permutexvar_ps(rev16, _mm512_loadu_ps(spec_re + m_lo));
        const __m512 xmi = _mm512_permutexvar_ps(rev16, _mm512_loadu_ps(spec_im + m_lo));

        const __m512 er = _mm512_add_ps(xkr, xmr);
        const __m512 ei = _mm512_sub_ps(xki, xmi);
        const __m512 dr = _mm512_sub_ps(xkr, xmr);
        const __m512 di = _mm512_add_ps(xki, xmi);

        const __m512 ck = _mm512_loadu_ps(tbl.rc + k);
        const __m512 sk = _mm512_loadu_ps(tbl.rs + k);
        const __m512 or_ = _mm512_fnmadd_ps(sk, di, _mm512_mul_ps(ck, dr));
        const __m512 oi  = _mm512_fmadd_ps(sk, dr, _mm512_mul_ps(ck, di));

        _mm512_storeu_ps(a_re + k, _mm512_sub_ps(er, oi));
        _mm512_storeu_ps(a_im + k, _mm512_add_ps(ei, or_));
        _mm512_storeu_ps(a_re + m_lo, _mm512_permutexvar_ps(rev16, _mm512_add_ps(er, oi)));
        _mm512_storeu_ps(a_im + m_lo, _mm512_permutexvar_ps(rev16, _mm512_sub_ps(or_, ei)));
    }
    for (; k < 512; ++k) {
        const int m = 1024 - k;
        const float xkr = spec_re[k], xki = spec_im[k];
        const float xmr = spec_re[m], xmi = spec_im[m];
        const float er = xkr + xmr;
        const float ei = xki - xmi;
        const float dr = xkr - xmr;
        const float di = xki + xmi;
        const float ck = tbl.rc[k], sk = tbl.rs[k];
        const float or_ = ck * dr - sk * di;
        const float oi  = sk * dr + ck * di;
        a_re[k] = er - oi;
        a_im[k] = ei + or_;
        a_re[m] = er + oi;
        a_im[m] = or_ - ei;
    }

    /* 1024-pt inverse complex FFT: a -> b */
    fft1024_soa<true>(a_re, a_im, b_re, b_im);

    /* Interleave b_re[k] (even) and b_im[k] (odd) -> out_real[2k, 2k+1] */
    const __m512i idx_lo = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    const __m512i idx_hi = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
    for (int i = 0; i < 1024; i += 16) {
        const __m512 vr = _mm512_load_ps(b_re + i);
        const __m512 vi = _mm512_load_ps(b_im + i);
        _mm512_store_ps(out_real + 2 * i,      _mm512_permutex2var_ps(vr, idx_lo, vi));
        _mm512_store_ps(out_real + 2 * i + 16, _mm512_permutex2var_ps(vr, idx_hi, vi));
    }
}

/* Fused C2R(2048) + Synthesis Window + 50% OLA:
   Reads spec_re/im[0..1024], writes finalized hop out_hop[0..1023] (when emit_hop)
   and updates prev_ola[0..1023] directly with zero intermediate 2048-float buffer!
   win_first_norm[i]  = win[i]        / (2048 * (win[i]^2 + win[i+1024]^2))
   win_second_norm[i] = win[i + 1024] / (2048 * (win[i]^2 + win[i+1024]^2)) */
static inline void c2r_2048_ola(const float* __restrict spec_re,
                                const float* __restrict spec_im,
                                float* __restrict a_re,
                                float* __restrict a_im,
                                float* __restrict b_re,
                                float* __restrict b_im,
                                const float* __restrict win_first_norm,
                                const float* __restrict win_second_norm,
                                float* __restrict prev_ola,
                                float* __restrict out_hop,
                                bool emit_hop) {
    const Tables2048& tbl = tables2048();
    const __m512i rev16 = _mm512_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);

    a_re[0]   = spec_re[0] + spec_re[1024];
    a_im[0]   = spec_re[0] - spec_re[1024];
    a_re[512] = 2.0f * spec_re[512];
    a_im[512] = -2.0f * spec_im[512];

    int k = 1;
    for (; k + 16 <= 512; k += 16) {
        const int m_lo = 1024 - (k + 15);
        const __m512 xkr = _mm512_loadu_ps(spec_re + k);
        const __m512 xki = _mm512_loadu_ps(spec_im + k);
        const __m512 xmr = _mm512_permutexvar_ps(rev16, _mm512_loadu_ps(spec_re + m_lo));
        const __m512 xmi = _mm512_permutexvar_ps(rev16, _mm512_loadu_ps(spec_im + m_lo));

        const __m512 er = _mm512_add_ps(xkr, xmr);
        const __m512 ei = _mm512_sub_ps(xki, xmi);
        const __m512 dr = _mm512_sub_ps(xkr, xmr);
        const __m512 di = _mm512_add_ps(xki, xmi);

        const __m512 ck = _mm512_loadu_ps(tbl.rc + k);
        const __m512 sk = _mm512_loadu_ps(tbl.rs + k);
        const __m512 or_ = _mm512_fnmadd_ps(sk, di, _mm512_mul_ps(ck, dr));
        const __m512 oi  = _mm512_fmadd_ps(sk, dr, _mm512_mul_ps(ck, di));

        _mm512_storeu_ps(a_re + k, _mm512_sub_ps(er, oi));
        _mm512_storeu_ps(a_im + k, _mm512_add_ps(ei, or_));
        _mm512_storeu_ps(a_re + m_lo, _mm512_permutexvar_ps(rev16, _mm512_add_ps(er, oi)));
        _mm512_storeu_ps(a_im + m_lo, _mm512_permutexvar_ps(rev16, _mm512_sub_ps(or_, ei)));
    }
    for (; k < 512; ++k) {
        const int m = 1024 - k;
        const float xkr = spec_re[k], xki = spec_im[k];
        const float xmr = spec_re[m], xmi = spec_im[m];
        const float er = xkr + xmr;
        const float ei = xki - xmi;
        const float dr = xkr - xmr;
        const float di = xki + xmi;
        const float ck = tbl.rc[k], sk = tbl.rs[k];
        const float or_ = ck * dr - sk * di;
        const float oi  = sk * dr + ck * di;
        a_re[k] = er - oi;
        a_im[k] = ei + or_;
        a_re[m] = er + oi;
        a_im[m] = or_ - ei;
    }

    fft1024_soa<true>(a_re, a_im, b_re, b_im);

    const __m512i idx_lo = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    const __m512i idx_hi = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
    if (emit_hop) {
        for (int i = 0; i < 512; i += 16) {
            const __m512 vr = _mm512_load_ps(b_re + i);
            const __m512 vi = _mm512_load_ps(b_im + i);
            const __m512 t0 = _mm512_permutex2var_ps(vr, idx_lo, vi);
            const __m512 t1 = _mm512_permutex2var_ps(vr, idx_hi, vi);
            const int o = 2 * i;
            _mm512_store_ps(out_hop + o,
                _mm512_fmadd_ps(t0, _mm512_load_ps(win_first_norm + o), _mm512_load_ps(prev_ola + o)));
            _mm512_store_ps(out_hop + o + 16,
                _mm512_fmadd_ps(t1, _mm512_load_ps(win_first_norm + o + 16), _mm512_load_ps(prev_ola + o + 16)));
        }
    }
    for (int i = 0; i < 512; i += 16) {
        const __m512 vr = _mm512_load_ps(b_re + 512 + i);
        const __m512 vi = _mm512_load_ps(b_im + 512 + i);
        const __m512 t0 = _mm512_permutex2var_ps(vr, idx_lo, vi);
        const __m512 t1 = _mm512_permutex2var_ps(vr, idx_hi, vi);
        const int o = 2 * i;
        _mm512_store_ps(prev_ola + o,      _mm512_mul_ps(t0, _mm512_load_ps(win_second_norm + o)));
        _mm512_store_ps(prev_ola + o + 16, _mm512_mul_ps(t1, _mm512_load_ps(win_second_norm + o + 16)));
    }
}

#elif defined(__AVX2__) && defined(__FMA__)

static inline void store4_interleaved_8(float* __restrict dst,
                                        __m256 y0, __m256 y1,
                                        __m256 y2, __m256 y3) {
    const __m256 t0 = _mm256_unpacklo_ps(y0, y1);
    const __m256 t1 = _mm256_unpackhi_ps(y0, y1);
    const __m256 t2 = _mm256_unpacklo_ps(y2, y3);
    const __m256 t3 = _mm256_unpackhi_ps(y2, y3);

    const __m256 q0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0)); /* g0, g4 */
    const __m256 q1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2)); /* g1, g5 */
    const __m256 q2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0)); /* g2, g6 */
    const __m256 q3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2)); /* g3, g7 */

    _mm256_store_ps(dst + 0,  _mm256_permute2f128_ps(q0, q1, 0x20)); /* g0, g1 */
    _mm256_store_ps(dst + 8,  _mm256_permute2f128_ps(q2, q3, 0x20)); /* g2, g3 */
    _mm256_store_ps(dst + 16, _mm256_permute2f128_ps(q0, q1, 0x31)); /* g4, g5 */
    _mm256_store_ps(dst + 24, _mm256_permute2f128_ps(q2, q3, 0x31)); /* g6, g7 */
}

static inline void store4_blocks4_8(float* __restrict dst,
                                    __m256 y0, __m256 y1,
                                    __m256 y2, __m256 y3) {
    _mm256_store_ps(dst + 0,  _mm256_permute2f128_ps(y0, y1, 0x20));
    _mm256_store_ps(dst + 8,  _mm256_permute2f128_ps(y2, y3, 0x20));
    _mm256_store_ps(dst + 16, _mm256_permute2f128_ps(y0, y1, 0x31));
    _mm256_store_ps(dst + 24, _mm256_permute2f128_ps(y2, y3, 0x31));
}

template <bool INV>
static inline void cmul_256(__m256 xr, __m256 xi, __m256 c, __m256 s,
                            __m256& yr, __m256& yi) {
    if constexpr (!INV) {
        yr = _mm256_fmadd_ps(xr, c, _mm256_mul_ps(xi, s));
        yi = _mm256_fnmadd_ps(xr, s, _mm256_mul_ps(xi, c));
    } else {
        yr = _mm256_fnmadd_ps(xi, s, _mm256_mul_ps(xr, c));
        yi = _mm256_fmadd_ps(xr, s, _mm256_mul_ps(xi, c));
    }
}

template <bool INV>
static inline void radix4_256(__m256 a0r, __m256 a0i,
                              __m256 a1r, __m256 a1i,
                              __m256 a2r, __m256 a2i,
                              __m256 a3r, __m256 a3i,
                              __m256& y0r, __m256& y0i,
                              __m256& y1r, __m256& y1i,
                              __m256& y2r, __m256& y2i,
                              __m256& y3r, __m256& y3i) {
    const __m256 t0r = _mm256_add_ps(a0r, a2r);
    const __m256 t0i = _mm256_add_ps(a0i, a2i);
    const __m256 t1r = _mm256_sub_ps(a0r, a2r);
    const __m256 t1i = _mm256_sub_ps(a0i, a2i);
    const __m256 t2r = _mm256_add_ps(a1r, a3r);
    const __m256 t2i = _mm256_add_ps(a1i, a3i);
    const __m256 t3r = _mm256_sub_ps(a1r, a3r);
    const __m256 t3i = _mm256_sub_ps(a1i, a3i);

    y0r = _mm256_add_ps(t0r, t2r);
    y0i = _mm256_add_ps(t0i, t2i);
    y2r = _mm256_sub_ps(t0r, t2r);
    y2i = _mm256_sub_ps(t0i, t2i);
    if constexpr (!INV) {
        y1r = _mm256_add_ps(t1r, t3i);
        y1i = _mm256_sub_ps(t1i, t3r);
        y3r = _mm256_sub_ps(t1r, t3i);
        y3i = _mm256_add_ps(t1i, t3r);
    } else {
        y1r = _mm256_sub_ps(t1r, t3i);
        y1i = _mm256_add_ps(t1i, t3r);
        y3r = _mm256_add_ps(t1r, t3i);
        y3i = _mm256_sub_ps(t1i, t3r);
    }
}

template <bool INV>
static inline void fft1024_soa(float* __restrict a_re, float* __restrict a_im,
                               float* __restrict b_re, float* __restrict b_im) {
    const Tables2048& tbl = tables2048();

    for (int k = 0; k < 256; k += 8) {
        __m256 y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
        radix4_256<INV>(
            _mm256_load_ps(a_re + k),       _mm256_load_ps(a_im + k),
            _mm256_load_ps(a_re + k + 256), _mm256_load_ps(a_im + k + 256),
            _mm256_load_ps(a_re + k + 512), _mm256_load_ps(a_im + k + 512),
            _mm256_load_ps(a_re + k + 768), _mm256_load_ps(a_im + k + 768),
            y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i);
        store4_interleaved_8(b_re + 4 * k, y0r, y1r, y2r, y3r);
        store4_interleaved_8(b_im + 4 * k, y0i, y1i, y2i, y3i);
    }

    {
        const __m256 c1 = _mm256_load_ps(tbl.s1_c1), s1 = _mm256_load_ps(tbl.s1_s1);
        const __m256 c2 = _mm256_load_ps(tbl.s1_c2), s2 = _mm256_load_ps(tbl.s1_s2);
        const __m256 c3 = _mm256_load_ps(tbl.s1_c3), s3 = _mm256_load_ps(tbl.s1_s3);
        for (int k = 0; k < 64; k += 2) {
            const int off = k * 4;
            __m256 a1r, a1i, a2r, a2i, a3r, a3i;
            cmul_256<INV>(_mm256_load_ps(b_re + off + 256), _mm256_load_ps(b_im + off + 256), c1, s1, a1r, a1i);
            cmul_256<INV>(_mm256_load_ps(b_re + off + 512), _mm256_load_ps(b_im + off + 512), c2, s2, a2r, a2i);
            cmul_256<INV>(_mm256_load_ps(b_re + off + 768), _mm256_load_ps(b_im + off + 768), c3, s3, a3r, a3i);
            __m256 y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
            radix4_256<INV>(
                _mm256_load_ps(b_re + off), _mm256_load_ps(b_im + off),
                a1r, a1i, a2r, a2i, a3r, a3i,
                y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i);
            store4_blocks4_8(a_re + 16 * k, y0r, y1r, y2r, y3r);
            store4_blocks4_8(a_im + 16 * k, y0i, y1i, y2i, y3i);
        }
    }

    for (int k = 0; k < 16; ++k) {
        for (int j = 0; j < 16; j += 8) {
            const int io = k * 16 + j;
            const int oo = k * 64 + j;
            __m256 a1r, a1i, a2r, a2i, a3r, a3i;
            cmul_256<INV>(_mm256_load_ps(a_re + io + 256), _mm256_load_ps(a_im + io + 256),
                          _mm256_load_ps(tbl.s2_c1 + j),   _mm256_load_ps(tbl.s2_s1 + j), a1r, a1i);
            cmul_256<INV>(_mm256_load_ps(a_re + io + 512), _mm256_load_ps(a_im + io + 512),
                          _mm256_load_ps(tbl.s2_c2 + j),   _mm256_load_ps(tbl.s2_s2 + j), a2r, a2i);
            cmul_256<INV>(_mm256_load_ps(a_re + io + 768), _mm256_load_ps(a_im + io + 768),
                          _mm256_load_ps(tbl.s2_c3 + j),   _mm256_load_ps(tbl.s2_s3 + j), a3r, a3i);
            __m256 y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
            radix4_256<INV>(
                _mm256_load_ps(a_re + io), _mm256_load_ps(a_im + io),
                a1r, a1i, a2r, a2i, a3r, a3i,
                y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i);
            _mm256_store_ps(b_re + oo,      y0r); _mm256_store_ps(b_im + oo,      y0i);
            _mm256_store_ps(b_re + oo + 16, y1r); _mm256_store_ps(b_im + oo + 16, y1i);
            _mm256_store_ps(b_re + oo + 32, y2r); _mm256_store_ps(b_im + oo + 32, y2i);
            _mm256_store_ps(b_re + oo + 48, y3r); _mm256_store_ps(b_im + oo + 48, y3i);
        }
    }

    for (int k = 0; k < 4; ++k) {
        const int in_base = k * 64, out_base = k * 256;
        for (int j = 0; j < 64; j += 8) {
            const int io = in_base + j, oo = out_base + j;
            __m256 a1r, a1i, a2r, a2i, a3r, a3i;
            cmul_256<INV>(_mm256_load_ps(b_re + io + 256), _mm256_load_ps(b_im + io + 256),
                          _mm256_load_ps(tbl.s3_c1 + j),   _mm256_load_ps(tbl.s3_s1 + j), a1r, a1i);
            cmul_256<INV>(_mm256_load_ps(b_re + io + 512), _mm256_load_ps(b_im + io + 512),
                          _mm256_load_ps(tbl.s3_c2 + j),   _mm256_load_ps(tbl.s3_s2 + j), a2r, a2i);
            cmul_256<INV>(_mm256_load_ps(b_re + io + 768), _mm256_load_ps(b_im + io + 768),
                          _mm256_load_ps(tbl.s3_c3 + j),   _mm256_load_ps(tbl.s3_s3 + j), a3r, a3i);
            __m256 y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
            radix4_256<INV>(
                _mm256_load_ps(b_re + io), _mm256_load_ps(b_im + io),
                a1r, a1i, a2r, a2i, a3r, a3i,
                y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i);
            _mm256_store_ps(a_re + oo,       y0r); _mm256_store_ps(a_im + oo,       y0i);
            _mm256_store_ps(a_re + oo + 64,  y1r); _mm256_store_ps(a_im + oo + 64,  y1i);
            _mm256_store_ps(a_re + oo + 128, y2r); _mm256_store_ps(a_im + oo + 128, y2i);
            _mm256_store_ps(a_re + oo + 192, y3r); _mm256_store_ps(a_im + oo + 192, y3i);
        }
    }

    for (int j = 0; j < 256; j += 8) {
        __m256 a1r, a1i, a2r, a2i, a3r, a3i;
        cmul_256<INV>(_mm256_load_ps(a_re + j + 256), _mm256_load_ps(a_im + j + 256),
                      _mm256_load_ps(tbl.s4_c1 + j),  _mm256_load_ps(tbl.s4_s1 + j), a1r, a1i);
        cmul_256<INV>(_mm256_load_ps(a_re + j + 512), _mm256_load_ps(a_im + j + 512),
                      _mm256_load_ps(tbl.s4_c2 + j),  _mm256_load_ps(tbl.s4_s2 + j), a2r, a2i);
        cmul_256<INV>(_mm256_load_ps(a_re + j + 768), _mm256_load_ps(a_im + j + 768),
                      _mm256_load_ps(tbl.s4_c3 + j),  _mm256_load_ps(tbl.s4_s3 + j), a3r, a3i);
        __m256 y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
        radix4_256<INV>(
            _mm256_load_ps(a_re + j), _mm256_load_ps(a_im + j),
            a1r, a1i, a2r, a2i, a3r, a3i,
            y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i);
        _mm256_store_ps(b_re + j,       y0r); _mm256_store_ps(b_im + j,       y0i);
        _mm256_store_ps(b_re + j + 256, y1r); _mm256_store_ps(b_im + j + 256, y1i);
        _mm256_store_ps(b_re + j + 512, y2r); _mm256_store_ps(b_im + j + 512, y2i);
        _mm256_store_ps(b_re + j + 768, y3r); _mm256_store_ps(b_im + j + 768, y3i);
    }
}

static inline void r2c_2048_windowed(const float* __restrict x,
                                     const float* __restrict win,
                                     float* __restrict spec_re,
                                     float* __restrict spec_im,
                                     float* __restrict tmp_re,
                                     float* __restrict tmp_im) {
    for (int k = 0; k < 1024; k += 8) {
        const __m256 a = _mm256_mul_ps(_mm256_loadu_ps(x + 2 * k),     _mm256_loadu_ps(win + 2 * k));
        const __m256 b = _mm256_mul_ps(_mm256_loadu_ps(x + 2 * k + 8), _mm256_loadu_ps(win + 2 * k + 8));
        const __m256 ev = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a, b, 0x88)), 0xD8));
        const __m256 od = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a, b, 0xDD)), 0xD8));
        _mm256_store_ps(tmp_re + k, ev);
        _mm256_store_ps(tmp_im + k, od);
    }

    fft1024_soa<false>(tmp_re, tmp_im, spec_re, spec_im);

    const Tables2048& tbl = tables2048();
    const float z0r = spec_re[0], z0i = spec_im[0];
    const float z512r = spec_re[512], z512i = spec_im[512];
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256i rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);

    int k = 1;
    for (; k + 8 <= 512; k += 8) {
        const int m_lo = 1024 - (k + 7);
        const __m256 zkr = _mm256_loadu_ps(spec_re + k);
        const __m256 zki = _mm256_loadu_ps(spec_im + k);
        const __m256 zmr = _mm256_permutevar8x32_ps(_mm256_loadu_ps(spec_re + m_lo), rev8);
        const __m256 zmi = _mm256_permutevar8x32_ps(_mm256_loadu_ps(spec_im + m_lo), rev8);

        const __m256 er  = _mm256_mul_ps(half, _mm256_add_ps(zkr, zmr));
        const __m256 ei  = _mm256_mul_ps(half, _mm256_sub_ps(zki, zmi));
        const __m256 or_ = _mm256_mul_ps(half, _mm256_add_ps(zki, zmi));
        const __m256 oi  = _mm256_mul_ps(half, _mm256_sub_ps(zmr, zkr));

        const __m256 ck = _mm256_loadu_ps(tbl.rc + k);
        const __m256 sk = _mm256_loadu_ps(tbl.rs + k);
        const __m256 tr = _mm256_fmadd_ps(ck, or_, _mm256_mul_ps(sk, oi));
        const __m256 ti = _mm256_fnmadd_ps(sk, or_, _mm256_mul_ps(ck, oi));

        _mm256_storeu_ps(spec_re + k, _mm256_add_ps(er, tr));
        _mm256_storeu_ps(spec_im + k, _mm256_add_ps(ei, ti));
        _mm256_storeu_ps(spec_re + m_lo, _mm256_permutevar8x32_ps(_mm256_sub_ps(er, tr), rev8));
        _mm256_storeu_ps(spec_im + m_lo, _mm256_permutevar8x32_ps(_mm256_sub_ps(ti, ei), rev8));
    }
    for (; k < 512; ++k) {
        const int m = 1024 - k;
        const float zkr = spec_re[k], zki = spec_im[k];
        const float zmr = spec_re[m], zmi = spec_im[m];
        const float er  = 0.5f * (zkr + zmr);
        const float ei  = 0.5f * (zki - zmi);
        const float or_ = 0.5f * (zki + zmi);
        const float oi  = 0.5f * (zmr - zkr);
        const float ck = tbl.rc[k], sk = tbl.rs[k];
        const float tr = ck * or_ + sk * oi;
        const float ti = ck * oi - sk * or_;
        spec_re[k] = er + tr;
        spec_im[k] = ei + ti;
        spec_re[m] = er - tr;
        spec_im[m] = ti - ei;
    }

    spec_re[0]    = z0r + z0i;
    spec_im[0]    = 0.0f;
    spec_re[512]  = z512r;
    spec_im[512]  = -z512i;
    spec_re[1024] = z0r - z0i;
    spec_im[1024] = 0.0f;
}

static inline void c2r_2048_raw(const float* __restrict spec_re,
                                const float* __restrict spec_im,
                                float* __restrict a_re,
                                float* __restrict a_im,
                                float* __restrict b_re,
                                float* __restrict b_im,
                                float* __restrict out_real) {
    const Tables2048& tbl = tables2048();
    const __m256i rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);

    a_re[0]   = spec_re[0] + spec_re[1024];
    a_im[0]   = spec_re[0] - spec_re[1024];
    a_re[512] = 2.0f * spec_re[512];
    a_im[512] = -2.0f * spec_im[512];

    int k = 1;
    for (; k + 8 <= 512; k += 8) {
        const int m_lo = 1024 - (k + 7);
        const __m256 xkr = _mm256_loadu_ps(spec_re + k);
        const __m256 xki = _mm256_loadu_ps(spec_im + k);
        const __m256 xmr = _mm256_permutevar8x32_ps(_mm256_loadu_ps(spec_re + m_lo), rev8);
        const __m256 xmi = _mm256_permutevar8x32_ps(_mm256_loadu_ps(spec_im + m_lo), rev8);

        const __m256 er = _mm256_add_ps(xkr, xmr);
        const __m256 ei = _mm256_sub_ps(xki, xmi);
        const __m256 dr = _mm256_sub_ps(xkr, xmr);
        const __m256 di = _mm256_add_ps(xki, xmi);

        const __m256 ck = _mm256_loadu_ps(tbl.rc + k);
        const __m256 sk = _mm256_loadu_ps(tbl.rs + k);
        const __m256 or_ = _mm256_fnmadd_ps(sk, di, _mm256_mul_ps(ck, dr));
        const __m256 oi  = _mm256_fmadd_ps(sk, dr, _mm256_mul_ps(ck, di));

        _mm256_storeu_ps(a_re + k, _mm256_sub_ps(er, oi));
        _mm256_storeu_ps(a_im + k, _mm256_add_ps(ei, or_));
        _mm256_storeu_ps(a_re + m_lo, _mm256_permutevar8x32_ps(_mm256_add_ps(er, oi), rev8));
        _mm256_storeu_ps(a_im + m_lo, _mm256_permutevar8x32_ps(_mm256_sub_ps(or_, ei), rev8));
    }
    for (; k < 512; ++k) {
        const int m = 1024 - k;
        const float xkr = spec_re[k], xki = spec_im[k];
        const float xmr = spec_re[m], xmi = spec_im[m];
        const float er = xkr + xmr;
        const float ei = xki - xmi;
        const float dr = xkr - xmr;
        const float di = xki + xmi;
        const float ck = tbl.rc[k], sk = tbl.rs[k];
        const float or_ = ck * dr - sk * di;
        const float oi  = sk * dr + ck * di;
        a_re[k] = er - oi;
        a_im[k] = ei + or_;
        a_re[m] = er + oi;
        a_im[m] = or_ - ei;
    }

    fft1024_soa<true>(a_re, a_im, b_re, b_im);

    for (int i = 0; i < 1024; i += 8) {
        const __m256 vr = _mm256_load_ps(b_re + i);
        const __m256 vi = _mm256_load_ps(b_im + i);
        const __m256 lo = _mm256_unpacklo_ps(vr, vi);
        const __m256 hi = _mm256_unpackhi_ps(vr, vi);
        _mm256_store_ps(out_real + 2 * i,     _mm256_permute2f128_ps(lo, hi, 0x20));
        _mm256_store_ps(out_real + 2 * i + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
    }
}

static inline void c2r_2048_ola(const float* __restrict spec_re,
                                const float* __restrict spec_im,
                                float* __restrict a_re,
                                float* __restrict a_im,
                                float* __restrict b_re,
                                float* __restrict b_im,
                                const float* __restrict win_first_norm,
                                const float* __restrict win_second_norm,
                                float* __restrict prev_ola,
                                float* __restrict out_hop,
                                bool emit_hop) {
    const Tables2048& tbl = tables2048();
    const __m256i rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);

    a_re[0]   = spec_re[0] + spec_re[1024];
    a_im[0]   = spec_re[0] - spec_re[1024];
    a_re[512] = 2.0f * spec_re[512];
    a_im[512] = -2.0f * spec_im[512];

    int k = 1;
    for (; k + 8 <= 512; k += 8) {
        const int m_lo = 1024 - (k + 7);
        const __m256 xkr = _mm256_loadu_ps(spec_re + k);
        const __m256 xki = _mm256_loadu_ps(spec_im + k);
        const __m256 xmr = _mm256_permutevar8x32_ps(_mm256_loadu_ps(spec_re + m_lo), rev8);
        const __m256 xmi = _mm256_permutevar8x32_ps(_mm256_loadu_ps(spec_im + m_lo), rev8);

        const __m256 er = _mm256_add_ps(xkr, xmr);
        const __m256 ei = _mm256_sub_ps(xki, xmi);
        const __m256 dr = _mm256_sub_ps(xkr, xmr);
        const __m256 di = _mm256_add_ps(xki, xmi);

        const __m256 ck = _mm256_loadu_ps(tbl.rc + k);
        const __m256 sk = _mm256_loadu_ps(tbl.rs + k);
        const __m256 or_ = _mm256_fnmadd_ps(sk, di, _mm256_mul_ps(ck, dr));
        const __m256 oi  = _mm256_fmadd_ps(sk, dr, _mm256_mul_ps(ck, di));

        _mm256_storeu_ps(a_re + k, _mm256_sub_ps(er, oi));
        _mm256_storeu_ps(a_im + k, _mm256_add_ps(ei, or_));
        _mm256_storeu_ps(a_re + m_lo, _mm256_permutevar8x32_ps(_mm256_add_ps(er, oi), rev8));
        _mm256_storeu_ps(a_im + m_lo, _mm256_permutevar8x32_ps(_mm256_sub_ps(or_, ei), rev8));
    }
    for (; k < 512; ++k) {
        const int m = 1024 - k;
        const float xkr = spec_re[k], xki = spec_im[k];
        const float xmr = spec_re[m], xmi = spec_im[m];
        const float er = xkr + xmr;
        const float ei = xki - xmi;
        const float dr = xkr - xmr;
        const float di = xki + xmi;
        const float ck = tbl.rc[k], sk = tbl.rs[k];
        const float or_ = ck * dr - sk * di;
        const float oi  = sk * dr + ck * di;
        a_re[k] = er - oi;
        a_im[k] = ei + or_;
        a_re[m] = er + oi;
        a_im[m] = or_ - ei;
    }

    fft1024_soa<true>(a_re, a_im, b_re, b_im);

    if (emit_hop) {
        for (int i = 0; i < 512; i += 8) {
            const __m256 vr = _mm256_load_ps(b_re + i);
            const __m256 vi = _mm256_load_ps(b_im + i);
            const __m256 lo = _mm256_unpacklo_ps(vr, vi);
            const __m256 hi = _mm256_unpackhi_ps(vr, vi);
            const __m256 t0 = _mm256_permute2f128_ps(lo, hi, 0x20);
            const __m256 t1 = _mm256_permute2f128_ps(lo, hi, 0x31);
            const int o = 2 * i;
            _mm256_store_ps(out_hop + o,
                _mm256_fmadd_ps(t0, _mm256_load_ps(win_first_norm + o), _mm256_load_ps(prev_ola + o)));
            _mm256_store_ps(out_hop + o + 8,
                _mm256_fmadd_ps(t1, _mm256_load_ps(win_first_norm + o + 8), _mm256_load_ps(prev_ola + o + 8)));
        }
    }
    for (int i = 0; i < 512; i += 8) {
        const __m256 vr = _mm256_load_ps(b_re + 512 + i);
        const __m256 vi = _mm256_load_ps(b_im + 512 + i);
        const __m256 lo = _mm256_unpacklo_ps(vr, vi);
        const __m256 hi = _mm256_unpackhi_ps(vr, vi);
        const __m256 t0 = _mm256_permute2f128_ps(lo, hi, 0x20);
        const __m256 t1 = _mm256_permute2f128_ps(lo, hi, 0x31);
        const int o = 2 * i;
        _mm256_store_ps(prev_ola + o,     _mm256_mul_ps(t0, _mm256_load_ps(win_second_norm + o)));
        _mm256_store_ps(prev_ola + o + 8, _mm256_mul_ps(t1, _mm256_load_ps(win_second_norm + o + 8)));
    }
}

#else
#error "fft2048.h requires AVX2+FMA or AVX-512F"
#endif

} // namespace wha_fft
