#ifndef BIT_ALLOC_H
#define BIT_ALLOC_H

#include <vector>
#include <cmath>
#include <algorithm>
#include <climits>
#include <cstdint>
#include "simd_utils.h"

struct DualAllocResult {
    std::vector<int> bits0;
    std::vector<int> bits1;
    int used_bits;
    int new_reservoir;
};

inline void allocate_bits_dual_into(
    const std::vector<float>& priority0,
    const std::vector<float>& priority1,
    const std::vector<int>& coeff_counts,
    int total_bits_budget,
    std::vector<int>& min_bits_in,
    std::vector<int>& max_bits_in,
    const std::vector<float>& energy0,
    const std::vector<float>& energy1,
    int reservoir,
    int reservoir_max,
    float target_kbps,
    bool stereo,
    std::vector<int>& bits0,
    std::vector<int>& bits1,
    int& used_bits_out,
    int& new_reservoir_out)
{
    const int n = static_cast<int>(priority0.size());
    const float eps = 1e-12f;

    for (auto& x : max_bits_in) {
        x = 8;
    }

    alignas(64) int   max_b_s[64], active_s[64], sort_idx_s[64];
    alignas(64) float s2_0_s[64], s2_1_s[64], factor0_s[64], factor1_s[64];
    alignas(64) float global_score_s[64], inv_sqrt_cc_s[64], base_gain0_s[64], base_gain1_s[64];
    static thread_local std::vector<int>   max_b_h, active_h, sort_idx_h;
    static thread_local std::vector<float> s2_0_h, s2_1_h, factor0_h, factor1_h;
    static thread_local std::vector<float> global_score_h, inv_sqrt_cc_h, base_gain0_h, base_gain1_h;
    int   *max_b = max_b_s, *active = active_s, *sort_idx = sort_idx_s;
    float *s2_0 = s2_0_s, *s2_1 = s2_1_s, *factor0 = factor0_s, *factor1 = factor1_s;
    float *global_score = global_score_s, *inv_sqrt_cc = inv_sqrt_cc_s;
    float *base_gain0 = base_gain0_s, *base_gain1 = base_gain1_s;
    if (__builtin_expect(n > 64, 0)) {
        max_b_h.resize(n); active_h.resize(n); sort_idx_h.resize(n);
        s2_0_h.resize(n); s2_1_h.resize(n); factor0_h.resize(n); factor1_h.resize(n);
        global_score_h.resize(n); inv_sqrt_cc_h.resize(n);
        base_gain0_h.resize(n); base_gain1_h.resize(n);
        max_b = max_b_h.data(); active = active_h.data(); sort_idx = sort_idx_h.data();
        s2_0 = s2_0_h.data(); s2_1 = s2_1_h.data();
        factor0 = factor0_h.data(); factor1 = factor1_h.data();
        global_score = global_score_h.data(); inv_sqrt_cc = inv_sqrt_cc_h.data();
        base_gain0 = base_gain0_h.data(); base_gain1 = base_gain1_h.data();
    }
    bits0.assign(min_bits_in.begin(), min_bits_in.end());
    bits1.assign(min_bits_in.begin(), min_bits_in.end());
    for (int i = 0; i < n; ++i) active[i] = 1;

        for (int64_t i = 0; i < energy0.size() * (target_kbps / (stereo ? 2 : 1) >= 24.0f ? 4 : 1) / 16; i++) {
            bits0[i] = 2;
        }

        if (energy0.size() == 32) {
            bits0[1] = 3;
        }

        for (int64_t i = 1; i < energy0.size() * 1 / 16; i++) {
               // if (energy1[i] >= energy0[i] * 0.01) {
                    bits1[i] = 2;
                //}
            }

    if (target_kbps / (stereo ? 2 : 1) <= 96.0f) {
        for (int64_t i = energy0.size() * 13 / 16; i < energy0.size(); i++) {
            max_bits_in[i] = 0;
        }
    }

    if (stereo) {
        if (target_kbps < 128) {
            if (target_kbps < 96) {
                if (target_kbps < 48) {
                    if (priority0.size() == 16) {
                        bits0[0] = 3;
                        bits1[0] = 3;                        
                    } 
                    else {
                        if (energy0[0] > energy1[0]) {
                            bits0[0] = 4;
                            bits1[0] = 3;
                        } else {
                            bits0[0] = 3;
                            bits1[0] = 4; 
                        }
                    }
                } else {
                    if (energy0[0] > energy1[0]) {
                        bits0[0] = 4;
                        bits1[0] = 3;
                    } else {
                        bits0[0] = 3;
                        bits1[0] = 4; 
                    }
                }
            } else {
                bits0[0] = 4;
                bits1[0] = 4;
            }
        } else {
            if (energy0[0] > energy1[0]) {
                bits0[0] = 5;
                bits1[0] = 4;
            } else {
                bits1[0] = 5;
                bits0[0] = 4; 
            }
        }
    } else {
        if (target_kbps <= 64) {
            bits0[0] = 4;
        } else {
            bits0[0] = 5;
        }
    }

    {
        int i = 0;
#if defined(__AVX512F__)
        const __m512 veps  = _mm512_set1_ps(eps);
        const __m512 vhalf = _mm512_set1_ps(0.5f);
        const __m512 vexp  = _mm512_set1_ps(0.6f);
        const __m512 vone  = _mm512_set1_ps(1.0f);
        for (; i + 16 <= n; i += 16) {
            const __m512 cc = _mm512_cvtepi32_ps(_mm512_loadu_si512(coeff_counts.data() + i));
            const __m512 inv = _mm512_div_ps(vone, _mm512_add_ps(cc, veps));
            const __m512 s0 = _mm512_mul_ps(_mm512_loadu_ps(energy0.data() + i), inv);
            const __m512 s1 = _mm512_mul_ps(_mm512_loadu_ps(energy1.data() + i), inv);
            const __m512 p0 = _mm512_loadu_ps(priority0.data() + i);
            const __m512 p1 = _mm512_loadu_ps(priority1.data() + i);
            const __m512 sp0 = _mm512_max_ps(_mm512_mul_ps(vhalf, p0), veps);
            const __m512 sp1 = _mm512_max_ps(_mm512_mul_ps(vhalf, p1), veps);
            const __m512 f0 = _mm512_mul_ps(s0, simd::pow_ps(sp0, vexp));
            const __m512 f1 = _mm512_mul_ps(s1, simd::pow_ps(sp1, vexp));
            const __m512 sq = _mm512_sqrt_ps(cc);
            const __m512 isq = _mm512_div_ps(vone, sq);
            _mm512_storeu_ps(s2_0 + i, s0);
            _mm512_storeu_ps(s2_1 + i, s1);
            _mm512_storeu_ps(factor0 + i, f0);
            _mm512_storeu_ps(factor1 + i, f1);
            _mm512_storeu_ps(inv_sqrt_cc + i, isq);
            _mm512_storeu_ps(global_score + i, _mm512_mul_ps(_mm512_add_ps(f0, f1), sq));
            _mm512_storeu_ps(base_gain0 + i, _mm512_mul_ps(_mm512_mul_ps(f0, _mm512_max_ps(p0, veps)), isq));
            _mm512_storeu_ps(base_gain1 + i, _mm512_mul_ps(_mm512_mul_ps(f1, _mm512_max_ps(p1, veps)), isq));
            for (int k = 0; k < 16; ++k)
                max_b[i + k] = std::min(std::max(max_bits_in[i + k], 0), 31);
        }
#elif defined(WHA_AVX2)
        const __m256 veps  = _mm256_set1_ps(eps);
        const __m256 vhalf = _mm256_set1_ps(0.5f);
        const __m256 vexp  = _mm256_set1_ps(0.6f);
        const __m256 vone  = _mm256_set1_ps(1.0f);
        for (; i + 8 <= n; i += 8) {
            const __m256 cc = _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(coeff_counts.data() + i)));
            const __m256 inv = _mm256_div_ps(vone, _mm256_add_ps(cc, veps));
            const __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(energy0.data() + i), inv);
            const __m256 s1 = _mm256_mul_ps(_mm256_loadu_ps(energy1.data() + i), inv);
            const __m256 p0 = _mm256_loadu_ps(priority0.data() + i);
            const __m256 p1 = _mm256_loadu_ps(priority1.data() + i);
            const __m256 sp0 = _mm256_max_ps(_mm256_mul_ps(vhalf, p0), veps);
            const __m256 sp1 = _mm256_max_ps(_mm256_mul_ps(vhalf, p1), veps);
            const __m256 f0 = _mm256_mul_ps(s0, simd::pow_ps(sp0, vexp));
            const __m256 f1 = _mm256_mul_ps(s1, simd::pow_ps(sp1, vexp));
            const __m256 sq = _mm256_sqrt_ps(cc);
            const __m256 isq = _mm256_div_ps(vone, sq);
            _mm256_storeu_ps(s2_0 + i, s0);
            _mm256_storeu_ps(s2_1 + i, s1);
            _mm256_storeu_ps(factor0 + i, f0);
            _mm256_storeu_ps(factor1 + i, f1);
            _mm256_storeu_ps(inv_sqrt_cc + i, isq);
            _mm256_storeu_ps(global_score + i, _mm256_mul_ps(_mm256_add_ps(f0, f1), sq));
            _mm256_storeu_ps(base_gain0 + i, _mm256_mul_ps(_mm256_mul_ps(f0, _mm256_max_ps(p0, veps)), isq));
            _mm256_storeu_ps(base_gain1 + i, _mm256_mul_ps(_mm256_mul_ps(f1, _mm256_max_ps(p1, veps)), isq));
            for (int k = 0; k < 8; ++k)
                max_b[i + k] = std::min(std::max(max_bits_in[i + k], 0), 31);
        }
#endif
        for (; i < n; i++) {
            max_b[i] = std::min(std::max(max_bits_in[i], 0), 31);
            float inv = 1.0f / (coeff_counts[i] + eps);
            s2_0[i] = energy0[i] * inv;
            s2_1[i] = energy1[i] * inv;
            float sp0 = 0.5f * priority0[i];
            float sp1 = 0.5f * priority1[i];
            factor0[i] = s2_0[i] * std::pow(std::max(sp0, eps), 0.6f);
            factor1[i] = s2_1[i] * std::pow(std::max(sp1, eps), 0.6f);
            float sq = std::sqrt(static_cast<float>(coeff_counts[i]));
            inv_sqrt_cc[i] = 1.0f / sq;
            global_score[i] = (factor0[i] + factor1[i]) * sq;
            base_gain0[i] = factor0[i] * std::max(priority0[i], eps) * inv_sqrt_cc[i];
            base_gain1[i] = factor1[i] * std::max(priority1[i], eps) * inv_sqrt_cc[i];
        }
    }

    int used_bits = 0;
    for (int i = 0; i < n; i++) used_bits += (bits0[i] + bits1[i]) * coeff_counts[i];
    float bits_per_coeff = total_bits_budget / (float)(n + eps);
    int target_active = n;
    if (bits_per_coeff < 6.0f) target_active = std::max(1, (int)(n * 0.65f));
    if (bits_per_coeff < 4.0f) target_active = std::max(1, (int)(n * 0.45f));
    if (bits_per_coeff < 3.0f) target_active = std::max(1, (int)(n * 0.30f));

    if (target_active < n) {
        for (int i = 0; i < n; i++) sort_idx[i] = i;
        std::sort(sort_idx, sort_idx + n, [&](int a, int b) { return global_score[a] > global_score[b]; });
        for (int i = target_active; i < n; i++) {
            active[sort_idx[i]] = 0;
            bits0[sort_idx[i]] = 0;
            bits1[sort_idx[i]] = 0;
        }
    }

    struct BitAllocTables {
        float delta[32];
        BitAllocTables() {
            float exp2_t[33], dec_t[33];
            for (int b = 0; b <= 32; b++) {
                exp2_t[b] = std::exp2f(-2.0f * b);
                dec_t[b] = 1.0f / (1.0f + 0.25f * b);
            }
            for (int b = 0; b < 32; b++)
                delta[b] = dec_t[b] * exp2_t[b] - dec_t[b + 1] * exp2_t[b + 1];
        }
    };
    static const BitAllocTables tbl;

    struct GainEntry {   
        float gain;
        uint16_t idx;
        uint8_t is0;
        uint8_t next_bits;
        bool operator<(const GainEntry& other) const { return gain < other.gain; }
    };
    GainEntry gain_heap_s[128];
    std::vector<GainEntry> gain_heap_h;
    GainEntry* heap_ptr = gain_heap_s;
    if (__builtin_expect(n > 64, 0)) {
        gain_heap_h.resize(static_cast<size_t>(n) * 2);
        heap_ptr = gain_heap_h.data();
    }
    int heap_sz = 0;

    auto push_gain = [&](int i, bool is0) {
        if (!active[i]) return;
        const int bits = is0 ? bits0[i] : bits1[i];
        if (bits >= max_b[i]) return;
        const int trial = bits + 1;
        if (used_bits + coeff_counts[i] > total_bits_budget) return;
        const float gain = (is0 ? base_gain0[i] : base_gain1[i]) * tbl.delta[bits];
        if (gain > 0.0f) {
            heap_ptr[heap_sz++] = {gain, static_cast<uint16_t>(i), static_cast<uint8_t>(is0),
                                   static_cast<uint8_t>(trial)};
            std::push_heap(heap_ptr, heap_ptr + heap_sz);
        }
    };
    for (int i = 0; i < n; i++) { if (active[i]) { push_gain(i, true); push_gain(i, false); } }
    while (heap_sz > 0 && used_bits < total_bits_budget) {
        std::pop_heap(heap_ptr, heap_ptr + heap_sz);
        const GainEntry top = heap_ptr[--heap_sz];
        const int i = top.idx;
        const bool is0 = top.is0;
        const int cur_bits = is0 ? bits0[i] : bits1[i];
        const int step_bits = (top.next_bits - cur_bits) * coeff_counts[i];
        if (used_bits + step_bits > total_bits_budget) continue;
        if (is0) bits0[i] = top.next_bits; else bits1[i] = top.next_bits;
        used_bits += step_bits;
        push_gain(i, is0);
    }
    if (used_bits > total_bits_budget) {
        for (int i = 0; i < n; i++) {
            while (used_bits > total_bits_budget) {
                bool reduced = false;
                if (bits0[i] > min_bits_in[i] && bits0[i] > 2) { bits0[i]--; used_bits -= coeff_counts[i]; reduced = true; }
                if (used_bits <= total_bits_budget) break;
                if (bits1[i] > min_bits_in[i] && bits1[i] > 2) { bits1[i]--; used_bits -= coeff_counts[i]; reduced = true; }
                if (used_bits <= total_bits_budget) break;
                if (!reduced) break;  
            }
        }
    }
    int new_reservoir = (used_bits <= total_bits_budget) ?
        std::min(reservoir_max, reservoir + (total_bits_budget - used_bits)) :
        std::max(0, reservoir - (used_bits - total_bits_budget));


    used_bits_out = used_bits;
    new_reservoir_out = new_reservoir;
}

inline DualAllocResult allocate_bits_dual(
    const std::vector<float>& priority0,
    const std::vector<float>& priority1,
    const std::vector<int>& coeff_counts,
    int total_bits_budget,
    std::vector<int>& min_bits_in,
    std::vector<int>& max_bits_in,
    const std::vector<float>& energy0,
    const std::vector<float>& energy1,
    int reservoir,
    int reservoir_max,
    float target_kbps,
    bool stereo)
{
    DualAllocResult res;
    allocate_bits_dual_into(priority0, priority1, coeff_counts, total_bits_budget,
                            min_bits_in, max_bits_in, energy0, energy1,
                            reservoir, reservoir_max, target_kbps, stereo,
                            res.bits0, res.bits1, res.used_bits, res.new_reservoir);
    return res;
}

#endif // BIT_ALLOC_H
