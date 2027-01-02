#ifndef DEQUANTIZE_H
#define DEQUANTIZE_H

#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

inline void dequantize_band(
    const std::vector<int32_t>& quantized,
    float step,
    std::vector<float>& out_band)
{
    const size_t n = quantized.size();
    out_band.resize(n);
    const int32_t* __restrict src = quantized.data();
    float* __restrict dst = out_band.data();
    size_t i = 0;
#if defined(__AVX512F__)
    const __m512 vs = _mm512_set1_ps(step);
    for (; i + 16 <= n; i += 16) {
        const __m512i q = _mm512_loadu_si512(src + i);
        _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_cvtepi32_ps(q), vs));
    }
#elif defined(__AVX2__)
    const __m256 vs = _mm256_set1_ps(step);
    for (; i + 8 <= n; i += 8) {
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_cvtepi32_ps(q), vs));
    }
#endif
    for (; i < n; ++i)
        dst[i] = static_cast<float>(src[i]) * step;
}

#endif // DEQUANTIZE_H
