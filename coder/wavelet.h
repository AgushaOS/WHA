#pragma once
#ifndef WAVELET_H
#define WAVELET_H

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <new>
#include <stdexcept>
#include <vector>
#include <immintrin.h>

#if !defined(__AVX2__) || !defined(__FMA__)
#error "wavelet.h requires -mavx2 -mfma"
#endif


class DD64in {
    template <class T>
    struct Aligned {
        using value_type = T;
        Aligned() = default;
        template <class U> Aligned(const Aligned<U>&) noexcept {}
        T* allocate(std::size_t n) {
            return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{64}));
        }
        void deallocate(T* p, std::size_t) noexcept {
            ::operator delete(p, std::align_val_t{64});
        }
        bool operator==(const Aligned&) const noexcept { return true; }
    };
    using Buffer = std::vector<float, Aligned<float>>;

protected:
    static constexpr int TOP = 3;
    static constexpr std::size_t LANES = 8;
    static constexpr std::size_t PAD = 32;
    static constexpr std::size_t EXT = 16;

    mutable Buffer tmp;
    mutable Buffer lanes_;
    mutable Buffer mid_;

        static constexpr float P[14] = {
        +6.33976889e-01f, -2.04375903e-01f, +1.14648718e-01f, -7.39295065e-02f,
        +5.00601158e-02f, -3.42904164e-02f, +2.33005210e-02f, -1.54667154e-02f,
        +9.92048622e-03f, -6.04968519e-03f, +3.46037668e-03f, -1.79324128e-03f,
        +8.11875791e-04f, -2.73513539e-04f
    };

    static constexpr float U[16] = {
        +3.17225450e-01f, -1.02888842e-01f, +5.84301239e-02f, -3.84035214e-02f,
        +2.66948653e-02f, -1.89346344e-02f, +1.34484834e-02f, -9.45049871e-03f,
        +6.50972210e-03f, -4.35909293e-03f, +2.81218074e-03f, -1.72939952e-03f,
        +9.98464475e-04f, -5.28973565e-04f, +2.56117803e-04f, -8.04457758e-05f
    };

    static constexpr float K_S     = 1.39062650f;
    static constexpr float K_D     = 0.72696063f;
    static constexpr float INV_K_S = 0.71910035f;
    static constexpr float INV_K_D = 1.37559030f;


    //     static constexpr float P[14] = {
    //     +6.33967757e-01f, -2.04221797e-01f, +1.14380829e-01f, -7.35915452e-02f,
    //     +4.96689603e-02f, -3.38928290e-02f, +2.29113773e-02f, -1.51245147e-02f,
    //     +9.62680578e-03f, -5.82688907e-03f, +3.29355872e-03f, -1.69024675e-03f,
    //     +7.46994570e-04f, -2.48440629e-04f
    // };

    // static constexpr float U[16] = {
    //     +3.16952378e-01f, -1.02127828e-01f, +5.72405644e-02f, -3.68827730e-02f,
    //     +2.49655154e-02f, -1.71241555e-02f, +1.16798906e-02f, -7.82463699e-03f,
    //     +5.10188052e-03f, -3.20967147e-03f, +1.93264126e-03f, -1.10165728e-03f,
    //     +5.87636954e-04f, -2.86775321e-04f, +1.31440596e-04f, -3.44515647e-05f
    // };

    // static constexpr float K_S     = 1.39041770f;
    // static constexpr float K_D     = 0.72706980f;
    // static constexpr float INV_K_S = 0.71920836f;
    // static constexpr float INV_K_D = 1.37538385f;


#ifdef __AVX512F__
    using Vec = __m512;
    static Vec vload(const float* p) { return _mm512_loadu_ps(p); }
    static void vstore(float* p, Vec v) { _mm512_storeu_ps(p, v); }
    static Vec vset(float v) { return _mm512_set1_ps(v); }
    static Vec vadd(Vec a, Vec b) { return _mm512_add_ps(a, b); }
    static Vec vfmadd(Vec a, Vec b, Vec c) { return _mm512_fmadd_ps(a, b, c); }
    static Vec vfnmadd(Vec a, Vec b, Vec c) { return _mm512_fnmadd_ps(a, b, c); }
#else
    using Vec = __m256;
    static Vec vload(const float* p) { return _mm256_loadu_ps(p); }
    static void vstore(float* p, Vec v) { _mm256_storeu_ps(p, v); }
    static Vec vset(float v) { return _mm256_set1_ps(v); }
    static Vec vadd(Vec a, Vec b) { return _mm256_add_ps(a, b); }
    static Vec vfmadd(Vec a, Vec b, Vec c) { return _mm256_fmadd_ps(a, b, c); }
    static Vec vfnmadd(Vec a, Vec b, Vec c) { return _mm256_fnmadd_ps(a, b, c); }
#endif
    static constexpr int W = sizeof(Vec) / sizeof(float);

    static __m256 load(const float* p) { return _mm256_loadu_ps(p); }
    static void store(float* p, __m256 v) { _mm256_storeu_ps(p, v); }

    static std::size_t reflect(std::ptrdiff_t i, std::size_t N) {
        const std::ptrdiff_t period = 2 * (std::ptrdiff_t(N) - 1);
        i %= period;
        if (i < 0) i += period;
        return std::size_t(i < std::ptrdiff_t(N) ? i : period - i);
    }

    template <std::size_t S>
    static void copy_sample(float* dst, const float* src) {
        if constexpr (S == 1) *dst = *src;
        else store(dst, load(src));
    }

    template <std::size_t S>
    static void extend(float* x, std::size_t len, std::size_t phase, std::size_t N) {
        const std::ptrdiff_t ph = std::ptrdiff_t(phase), s = std::ptrdiff_t(S);
        const std::ptrdiff_t n = std::ptrdiff_t(len), e = std::ptrdiff_t(EXT);
        if (len > EXT) {
            for (std::ptrdiff_t k = 1; k <= e; ++k) {
                copy_sample<S>(x - k * s, x + (k - ph) * s);
                copy_sample<S>(x + (n - 1 + k) * s, x + (n - k - ph) * s);
            }
        } else {
            for (std::ptrdiff_t k = 1; k <= e; ++k) {
                const std::ptrdiff_t l = -k, r = n - 1 + k;
                copy_sample<S>(x + l * s, x + std::ptrdiff_t(reflect(2 * l + ph, N) >> 1) * s);
                copy_sample<S>(x + r * s, x + std::ptrdiff_t(reflect(2 * r + ph, N) >> 1) * s);
            }
        }
    }

    static inline void extend_striped8(float* x, std::size_t M, std::size_t phase) {
        const __m256i idx_l = _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6);
        const __m256i idx_r = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 7);
        const std::ptrdiff_t ph = std::ptrdiff_t(phase);
        const std::ptrdiff_t m = std::ptrdiff_t(M);
        for (std::ptrdiff_t k = 1; k <= std::ptrdiff_t(EXT); ++k) {
            const __m256 prev_end = _mm256_load_ps(x + (m - k) * 8);
            const __m256 shifted_l = _mm256_permutevar8x32_ps(prev_end, idx_l);
            float* dst_l = x - k * 8;
            _mm256_store_ps(dst_l, shifted_l);
            const std::ptrdiff_t refl_l = k - ph;
            dst_l[0] = (refl_l < m) ? x[refl_l * 8 + 0] : x[(refl_l - m) * 8 + 1];

            const __m256 next_beg = _mm256_load_ps(x + (k - 1) * 8);
            const __m256 shifted_r = _mm256_permutevar8x32_ps(next_beg, idx_r);
            float* dst_r = x + (m - 1 + k) * 8;
            _mm256_store_ps(dst_r, shifted_r);
            const std::ptrdiff_t refl_r = m - k - ph;
            dst_r[7] = (refl_r >= 0) ? x[refl_r * 8 + 7] : x[(refl_r + m) * 8 + 6];
        }
    }

    template <int K, int FIRST, std::size_t S, bool ADD, int V>
    static void fir_step(const float* src, float* dst, const float (&c)[K]) {
        constexpr std::ptrdiff_t s = std::ptrdiff_t(S);
        Vec acc[V];
        #pragma GCC unroll 4
        for (int v = 0; v < V; ++v) acc[v] = vload(dst + W * v);
        #pragma GCC unroll 16
        for (int k = 0; k < K; ++k) {
            const Vec ck = vset(c[k]);
            const float* a = src + (FIRST - k) * s;
            const float* b = src + (FIRST + k + 1) * s;
            #pragma GCC unroll 4
            for (int v = 0; v < V; ++v) {
                const Vec x = vadd(vload(a + W * v), vload(b + W * v));
                if constexpr (ADD) acc[v] = vfmadd(ck, x, acc[v]);
                else               acc[v] = vfnmadd(ck, x, acc[v]);
            }
        }
        #pragma GCC unroll 4
        for (int v = 0; v < V; ++v) vstore(dst + W * v, acc[v]);
    }

    template <int K, int FIRST, std::size_t S, bool ADD>
    static void fir(const float* __restrict src, float* __restrict dst,
                    std::size_t count, const float (&c)[K]) {
        std::size_t o = 0;
        for (; o + 4 * W <= count; o += 4 * W)
            fir_step<K, FIRST, S, ADD, 4>(src + o, dst + o, c);
        for (; o < count; o += W)
            fir_step<K, FIRST, S, ADD, 1>(src + o, dst + o, c);
    }

    template <std::size_t S>
    static void split(const float* __restrict in, float* __restrict even,
                      float* __restrict odd, std::size_t half) {
        std::size_t i = 0;
        if constexpr (S == 1) {
            for (; i + 8 <= half; i += 8) {
                const __m256 a = load(in + 2 * i), b = load(in + 2 * i + 8);
                const __m256 e = _mm256_shuffle_ps(a, b, 0x88);
                const __m256 o = _mm256_shuffle_ps(a, b, 0xDD);
                store(even + i, _mm256_castpd_ps(
                    _mm256_permute4x64_pd(_mm256_castps_pd(e), 0xD8)));
                store(odd + i, _mm256_castpd_ps(
                    _mm256_permute4x64_pd(_mm256_castps_pd(o), 0xD8)));
            }
        }
        for (; i < half; ++i) {
            copy_sample<S>(even + i * S, in + 2 * i * S);
            copy_sample<S>(odd + i * S, in + (2 * i + 1) * S);
        }
    }

    template <std::size_t S>
    static void merge(const float* __restrict even, const float* __restrict odd,
                      float* __restrict out, std::size_t half) {
        std::size_t i = 0;
        if constexpr (S == 1) {
            for (; i + 8 <= half; i += 8) {
                const __m256 e = load(even + i), o = load(odd + i);
                const __m256 lo = _mm256_unpacklo_ps(e, o);
                const __m256 hi = _mm256_unpackhi_ps(e, o);
                store(out + 2 * i,     _mm256_permute2f128_ps(lo, hi, 0x20));
                store(out + 2 * i + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
            }
        }
        for (; i < half; ++i) {
            copy_sample<S>(out + 2 * i * S, even + i * S);
            copy_sample<S>(out + (2 * i + 1) * S, odd + i * S);
        }
    }

    template <std::size_t S>
    void buffers(std::size_t half, float*& even, float*& odd) const {
        const std::size_t stride = (half + 2 * PAD) * S;
        if (tmp.size() < 2 * stride) tmp.resize(2 * stride);
        even = tmp.data() + PAD * S;
        odd  = even + stride;
    }

    template <std::size_t S>
    void decompose_block(float* data, std::size_t N) const {
        const std::size_t half = N >> 1;
        float *even, *odd;
        buffers<S>(half, even, odd);
        split<S>(data, even, odd, half);
        extend<S>(even, half, 0, N);
        fir<14, 0, S, false>(even, odd, half * S, P);
        extend<S>(odd, half, 1, N);
        fir<16, -1, S, true>(odd, even, half * S, U);
        std::copy_n(even, half * S, data);
        std::copy_n(odd, half * S, data + half * S);
    }

    template <std::size_t S>
    void reconstruct_block(float* data, std::size_t N) const {
        const std::size_t half = N >> 1;
        float *even, *odd;
        buffers<S>(half, even, odd);
        std::copy_n(data, half * S, even);
        std::copy_n(data + half * S, half * S, odd);
        extend<S>(odd, half, 1, N);
        fir<16, -1, S, false>(odd, even, half * S, U);
        extend<S>(even, half, 0, N);
        fir<14, 0, S, true>(even, odd, half * S, P);
        merge<S>(even, odd, data, half);
    }

    static void transpose8(__m256 (&r)[8]) {
        __m256 t[8], u[8];
        for (int i = 0; i < 4; ++i) {
            t[2 * i]     = _mm256_unpacklo_ps(r[2 * i], r[2 * i + 1]);
            t[2 * i + 1] = _mm256_unpackhi_ps(r[2 * i], r[2 * i + 1]);
        }
        for (int i = 0; i < 2; ++i) {
            u[4 * i]     = _mm256_shuffle_ps(t[4 * i],     t[4 * i + 2], 0x44);
            u[4 * i + 1] = _mm256_shuffle_ps(t[4 * i],     t[4 * i + 2], 0xEE);
            u[4 * i + 2] = _mm256_shuffle_ps(t[4 * i + 1], t[4 * i + 3], 0x44);
            u[4 * i + 3] = _mm256_shuffle_ps(t[4 * i + 1], t[4 * i + 3], 0xEE);
        }
        for (int i = 0; i < 4; ++i) {
            r[i]     = _mm256_permute2f128_ps(u[i], u[i + 4], 0x20);
            r[i + 4] = _mm256_permute2f128_ps(u[i], u[i + 4], 0x31);
        }
    }

    static void from_lanes(const float* in, float* const (&out)[8], std::size_t m) {
        std::size_t t = 0;
        for (; t + 8 <= m; t += 8) {
            __m256 r[8];
            for (int i = 0; i < 8; ++i) r[i] = load(in + (t + i) * 8);
            transpose8(r);
            for (int i = 0; i < 8; ++i) store(out[i] + t, r[i]);
        }
        for (; t < m; ++t)
            for (int k = 0; k < 8; ++k) out[k][t] = in[t * 8 + k];
    }

    static void to_lanes(const float* in, float* out, std::size_t m) {
        std::size_t t = 0;
        for (; t + 8 <= m; t += 8) {
            __m256 r[8];
            for (int j = 0; j < 8; ++j) r[j] = load(in + j * m + t);
            transpose8(r);
            for (int i = 0; i < 8; ++i) store(out + (t + i) * 8, r[i]);
        }
        for (; t < m; ++t)
            for (int j = 0; j < 8; ++j) out[t * 8 + j] = in[j * m + t];
    }

    static inline void split_to_striped8(const float* __restrict in,
                                         float* __restrict s_even,
                                         float* __restrict s_odd,
                                         std::size_t M) {
        const std::size_t stride = 2 * M;
        for (std::size_t t = 0; t < M; t += 8) {
            __m256 ev[8], od[8];
            for (int j = 0; j < 8; ++j) {
                const float* p = in + j * stride + 2 * t;
                const __m256 a = _mm256_loadu_ps(p);
                const __m256 b = _mm256_loadu_ps(p + 8);
                const __m256 e = _mm256_shuffle_ps(a, b, 0x88);
                const __m256 o = _mm256_shuffle_ps(a, b, 0xDD);
                ev[j] = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(e), 0xD8));
                od[j] = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(o), 0xD8));
            }
            transpose8(ev);
            for (int i = 0; i < 8; ++i) _mm256_store_ps(s_even + (t + i) * 8, ev[i]);
            transpose8(od);
            for (int i = 0; i < 8; ++i) _mm256_store_ps(s_odd + (t + i) * 8, od[i]);
        }
    }

    static inline void lift_striped8(float* __restrict s_even,
                                     float* __restrict s_odd,
                                     std::size_t M) {
        extend_striped8(s_even, M, 0);
        fir<14, 0, 8, false>(s_even, s_odd, M * 8, P);
        extend_striped8(s_odd, M, 1);
        fir<16, -1, 8, true>(s_odd, s_even, M * 8, U);
    }

    void decompose_striped_rec(const float* __restrict in_striped, std::size_t L, int depth,
                               float* scratch, float* out_flat, std::size_t& out_offset) const {
        if (depth == 0) {
            float* ptrs[8];
            for (int j = 0; j < 8; ++j) ptrs[j] = out_flat + out_offset + j * L;
            from_lanes(in_striped, ptrs, L);
            out_offset += 8 * L;
            return;
        }
        const std::size_t M = L >> 1;
        const std::size_t stride = (M + 2 * PAD) * 8;
        float* s_even = scratch + PAD * 8;
        float* s_odd  = s_even + stride;
        for (std::size_t i = 0; i < M; ++i) {
            _mm256_store_ps(s_even + i * 8, _mm256_load_ps(in_striped + (2 * i) * 8));
            _mm256_store_ps(s_odd  + i * 8, _mm256_load_ps(in_striped + (2 * i + 1) * 8));
        }
        lift_striped8(s_even, s_odd, M);
        float* next_scratch = scratch + 2 * stride;
        decompose_striped_rec(s_even, M, depth - 1, next_scratch, out_flat, out_offset);
        decompose_striped_rec(s_odd,  M, depth - 1, next_scratch, out_flat, out_offset);
    }

    static inline bool can_stripe_top(std::size_t N, int top) {
        if (top <= 0 || N == 0) return false;
        const std::size_t shift = static_cast<std::size_t>(top + 3);
        const std::size_t m_min = N >> shift;
        return (m_min >= EXT) && ((m_min & 7) == 0) && ((m_min << shift) == N);
    }

    void decompose_top_fast(const float* __restrict in, float* __restrict out,
                            std::size_t N, int top) const {
        if (!can_stripe_top(N, top)) {
            if (in != out) std::memcpy(out, in, N * sizeof(float));
            decompose_tree<1>(out, N, top);
            return;
        }
        const std::size_t M0 = N >> 4;
        const std::size_t need = (4 * M0 + std::size_t(top) * 4 * PAD + 64) * 8;
        if (tmp.size() < need) tmp.resize(need);
        const std::size_t stride0 = (M0 + 2 * PAD) * 8;
        float* s_even = tmp.data() + PAD * 8;
        float* s_odd  = s_even + stride0;
        split_to_striped8(in, s_even, s_odd, M0);
        lift_striped8(s_even, s_odd, M0);
        float* next_scratch = tmp.data() + 2 * stride0;
        std::size_t out_offset = 0;
        decompose_striped_rec(s_even, M0, top - 1, next_scratch, out, out_offset);
        decompose_striped_rec(s_odd,  M0, top - 1, next_scratch, out, out_offset);
    }

    template <class LeafFn>
    void decompose_lanes_rec(const float* __restrict in, std::size_t n, int depth,
                             float* scratch, std::size_t& sub_idx, LeafFn&& on_leaf) const {
        if (depth == 0) {
            on_leaf(in, sub_idx++);
            return;
        }
        const std::size_t half = n >> 1;
        const std::size_t stride = (half + 2 * PAD) * LANES;
        float* even = scratch + PAD * LANES;
        float* odd  = even + stride;
        for (std::size_t i = 0; i < half; ++i) {
            _mm256_store_ps(even + i * 8, _mm256_load_ps(in + (2 * i) * 8));
            _mm256_store_ps(odd  + i * 8, _mm256_load_ps(in + (2 * i + 1) * 8));
        }
        extend<LANES>(even, half, 0, n);
        fir<14, 0, LANES, false>(even, odd, half * LANES, P);
        extend<LANES>(odd, half, 1, n);
        fir<16, -1, LANES, true>(odd, even, half * LANES, U);
        float* next_scratch = scratch + 2 * stride;
        decompose_lanes_rec(even, half, depth - 1, next_scratch, sub_idx, on_leaf);
        decompose_lanes_rec(odd,  half, depth - 1, next_scratch, sub_idx, on_leaf);
    }

    template <std::size_t S>
    void decompose_tree(float* data, std::size_t n, int depth) const {
        if (depth <= 0 || n == 0) return;
        decompose_block<S>(data, n);
        decompose_tree<S>(data, n >> 1, depth - 1);
        decompose_tree<S>(data + (n >> 1) * S, n >> 1, depth - 1);
    }

    template <std::size_t S>
    void reconstruct_tree(float* data, std::size_t n, int depth) const {
        if (depth <= 0 || n == 0) return;
        reconstruct_tree<S>(data, n >> 1, depth - 1);
        reconstruct_tree<S>(data + (n >> 1) * S, n >> 1, depth - 1);
        reconstruct_block<S>(data, n);
    }

    float* lanes(std::size_t N) const {
        if (lanes_.size() < N) lanes_.resize(N);
        return lanes_.data();
    }

    float* mid(std::size_t N) const {
        if (mid_.size() < N) mid_.resize(N);
        return mid_.data();
    }

    static void check(std::size_t N, int level) {
        if (level < 0 || level >= 31 || N % (std::size_t(1) << level) != 0)
            throw std::invalid_argument("size must be divisible by 2^level");
    }

public:
    std::vector<float>& wpt_decompose(std::vector<float>& s, int level) {
        const std::size_t N = s.size();
        check(N, level);
        const int top = std::min(level, TOP);
        decompose_top_fast(s.data(), s.data(), N, top);
        if (level > TOP && N) {
            const std::size_t m = N / LANES;
            const int bot = level - TOP;
            const std::size_t size = N >> level;
            float* x = lanes(N);
            to_lanes(s.data(), x, m);
            const std::size_t need = (2 * m + std::size_t(bot) * 4 * PAD + 64) * LANES;
            if (tmp.size() < need) tmp.resize(need);
            std::size_t sub_idx = 0;
            decompose_lanes_rec(x, m, bot, tmp.data(), sub_idx,
                [&](const float* leaf, std::size_t sub) {
                    float* out[8];
                    for (std::size_t j = 0; j < LANES; ++j)
                        out[j] = s.data() + j * m + sub * size;
                    from_lanes(leaf, out, size);
                });
        }
        return s;
    }

    std::vector<float>& wpt_reconstruct(std::vector<float>& s, int level) {
        const std::size_t N = s.size();
        check(N, level);
        if (level > TOP && N) {
            const std::size_t m = N / LANES;
            float* x = lanes(N);
            to_lanes(s.data(), x, m);
            reconstruct_tree<LANES>(x, m, level - TOP);
            float* out[8];
            for (int j = 0; j < 8; ++j) out[j] = s.data() + j * m;
            from_lanes(x, out, m);
        }
        reconstruct_tree<1>(s.data(), N, std::min(level, TOP));
        return s;
    }
};

class PWPT : public DD64in {
public:
    void wpt_into(const float* signal, std::size_t N, int levels,
                  std::vector<std::vector<float>>& tree)
    {
        check(N, levels);
        const std::size_t bands = std::size_t(1) << levels;
        const std::size_t size = N >> levels;
        tree.resize(bands);
        for (auto& b : tree) b.resize(size);
        wpt_core_to_bands(signal, N, levels, tree);
    }

    void wpt_stereo_into(const float* interleaved, std::size_t N, int levels,
                         std::vector<std::vector<float>>& left_tree,
                         std::vector<std::vector<float>>& right_tree)
    {
        check(N, levels);
        const std::size_t bands = std::size_t(1) << levels;
        const std::size_t size = N >> levels;
        left_tree.resize(bands);
        right_tree.resize(bands);
        for (std::size_t i = 0; i < bands; ++i) {
            left_tree[i].resize(size);
            right_tree[i].resize(size);
        }
        if (work_l_.size() < N) work_l_.resize(N);
        if (work_r_.size() < N) work_r_.resize(N);
        deinterleave2(interleaved, work_l_.data(), work_r_.data(), N);
        wpt_core_to_bands(work_l_.data(), N, levels, left_tree);
        wpt_core_to_bands(work_r_.data(), N, levels, right_tree);
    }

    std::vector<std::vector<float>> wpt(
        const std::vector<float>& signal,
        int levels,
        float /*bitrate*/,
        int /*sr*/,
        int /*channels*/)
    {
        std::vector<std::vector<float>> tree;
        wpt_into(signal.data(), signal.size(), levels, tree);
        return tree;
    }

    std::vector<std::vector<float>> wpt_interleaved(
        const std::vector<float>& signal,
        int channel,
        int levels,
        float /*bitrate*/,
        int /*sr*/,
        int channels)
    {
        if (channels <= 0 || channel < 0 || channel >= channels)
            throw std::invalid_argument("Invalid interleaved WPT channel");
        const std::size_t step = static_cast<std::size_t>(channels);
        const std::size_t n = signal.size() / step;
        check(n, levels);
        work_l_.resize(n);
        const float* src = signal.data() + channel;
        for (std::size_t i = 0; i < n; ++i)
            work_l_[i] = src[i * step];
        std::vector<std::vector<float>> tree;
        wpt_into(work_l_.data(), n, levels, tree);
        return tree;
    }

private:
    std::vector<float> work_l_, work_r_;

    static inline void deinterleave2(const float* __restrict in,
                                     float* __restrict l,
                                     float* __restrict r,
                                     std::size_t n) {
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256 a = _mm256_loadu_ps(in + 2 * i);
            const __m256 b = _mm256_loadu_ps(in + 2 * i + 8);
            const __m256 e = _mm256_shuffle_ps(a, b, 0x88);
            const __m256 o = _mm256_shuffle_ps(a, b, 0xDD);
            _mm256_storeu_ps(l + i, _mm256_castpd_ps(
                _mm256_permute4x64_pd(_mm256_castps_pd(e), 0xD8)));
            _mm256_storeu_ps(r + i, _mm256_castpd_ps(
                _mm256_permute4x64_pd(_mm256_castps_pd(o), 0xD8)));
        }
        for (; i < n; ++i) {
            l[i] = in[2 * i];
            r[i] = in[2 * i + 1];
        }
    }

    static inline std::size_t inv_gray(std::size_t i) {
        for (std::size_t g = i >> 1; g; g >>= 1) i ^= g;
        return i;
    }

    void wpt_core_to_bands(const float* __restrict signal, std::size_t N, int levels,
                           std::vector<std::vector<float>>& tree) {
        const std::size_t bands = std::size_t(1) << levels;
        const std::size_t size = N >> levels;

        if (levels <= TOP || N == 0) {
            float* m = mid(N);
            decompose_top_fast(signal, m, N, levels);
            for (std::size_t i = 0; i < bands; ++i) {
                const float* p = m + (i ^ (i >> 1)) * size;
                std::memcpy(tree[i].data(), p, size * sizeof(float));
            }
            return;
        }

        const std::size_t m = N / LANES;
        const std::size_t subs = bands / LANES;
        const int bot = levels - TOP;
        float* mbuf = mid(N);
        decompose_top_fast(signal, mbuf, N, TOP);
        float* x = lanes(N);
        to_lanes(mbuf, x, m);

        const std::size_t need = (2 * m + std::size_t(bot) * 4 * PAD + 64) * LANES;
        if (tmp.size() < need) tmp.resize(need);
        std::size_t sub_idx = 0;
        decompose_lanes_rec(x, m, bot, tmp.data(), sub_idx,
            [&](const float* leaf, std::size_t sub) {
                float* out[8];
                for (std::size_t j = 0; j < LANES; ++j)
                    out[j] = tree[inv_gray(j * subs + sub)].data();
                from_lanes(leaf, out, size);
            });
    }
};

#endif // WAVELET_H
