#pragma once
#if defined(__AVX2__) && defined(__FMA__)
#define WHA_AVX2 1
#include <immintrin.h>

namespace simd {

inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}

inline float hmax(__m256 v) {
    __m128 s = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_max_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_max_ss(s, _mm_shuffle_ps(s, s, 1)));
}

inline double hsum(__m256d v) {
    __m128d s = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}

inline __m256 pow_ps(__m256 x, __m256 y) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256i bias = _mm256_set1_epi32(0x3f3504f3);
    __m256i ix = _mm256_sub_epi32(_mm256_castps_si256(x), bias);
    const __m256 e = _mm256_cvtepi32_ps(_mm256_srai_epi32(ix, 23));
    ix = _mm256_add_epi32(_mm256_and_si256(ix, _mm256_set1_epi32(0x007fffff)), bias);
    const __m256 m = _mm256_castsi256_ps(ix);

    const __m256 z  = _mm256_div_ps(_mm256_sub_ps(m, one), _mm256_add_ps(m, one));
    const __m256 z2 = _mm256_mul_ps(z, z);
    __m256 p = _mm256_set1_ps(0.3205989f);                       
    p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(0.4121986f));      
    p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(0.5770780f));      
    p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(0.9617967f));      
    p = _mm256_fmadd_ps(p, z2, _mm256_set1_ps(2.8853901f));      
    const __m256 log2x = _mm256_fmadd_ps(p, z, e);

    __m256 t = _mm256_mul_ps(y, log2x);
    t = _mm256_max_ps(_mm256_set1_ps(-126.0f), _mm256_min_ps(t, _mm256_set1_ps(127.0f)));
    const __m256 n = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 f = _mm256_sub_ps(t, n);
    __m256 q = _mm256_set1_ps(1.5403530e-4f);
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(1.3333558e-3f));
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(9.6181291e-3f));
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(5.5504109e-2f));
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(2.4022651e-1f));
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(6.9314718e-1f));
    q = _mm256_fmadd_ps(q, f, one);
    const __m256i ex = _mm256_slli_epi32(_mm256_cvtps_epi32(n), 23);
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(q), ex));
}

} 
#endif
