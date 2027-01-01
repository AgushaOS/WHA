#pragma once
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif
 
struct OverlapAddState {
    std::vector<float> accum;
    std::vector<float> weight;
    size_t             head_offset = 0;
    int                output_pos  = 0;
    int                current_pos = 0;
    int                num_channels = 1;
    size_t             write_batch_frames = 8192;
 
    void init(int ch, size_t batch) {
        num_channels       = ch;
        write_batch_frames = batch;
        accum.reserve(4096 * static_cast<size_t>(ch));
        weight.reserve(4096 * static_cast<size_t>(ch));
    }
};
 
inline void make_window(std::vector<float>& window,
                        std::vector<float>& window_sq,
                        int block_size, int left_overlap, int right_overlap)
{
    window.assign(block_size, 1.0f);
    window_sq.assign(block_size, 1.0f);
    if (left_overlap > 1) {
        for (int i = 0; i < left_overlap; ++i) {
            float t = (float)i / left_overlap;
            float w = t * t * (3.0f - 2.0f * t);
            window[i]    = w;
            window_sq[i] = w * w;
        }
    }
    if (right_overlap > 1) {
        for (int i = 0; i < right_overlap; ++i) {
            float t = (float)i / right_overlap;
            float w = t * t * (3.0f - 2.0f * t);
            window[block_size - 1 - i]    = w;
            window_sq[block_size - 1 - i] = w * w;
        }
    }
}
 
inline void overlap_add_block(OverlapAddState& ola,
                              const std::vector<std::vector<float>>& recon_chs,
                              int block_size,
                              const std::vector<float>& window,
                              const std::vector<float>& window_sq,
                              int local_start)
{
    const int ch = ola.num_channels;
    const size_t needed = (size_t)(ola.head_offset + block_size) * ch;
    if (ola.accum.size() < needed) {
        ola.accum.resize(needed, 0.0f);
        ola.weight.resize(needed, 0.0f);
    }
 
    float* accum_ptr  = ola.accum.data();
    float* weight_ptr = ola.weight.data();
    const float* win_ptr    = window.data();
    const float* win_sq_ptr = window_sq.data();
 
    const float* src_ptrs[8];
    if (ch == 2) {
        const float* __restrict l = recon_chs[0].data();
        const float* __restrict r = recon_chs[1].data();
        float* __restrict a = accum_ptr + (size_t)local_start * 2;
        float* __restrict w = weight_ptr + (size_t)local_start * 2;
        for (int i = 0; i < block_size; ++i) {
            a[2 * i]     += l[i] * win_ptr[i];
            a[2 * i + 1] += r[i] * win_ptr[i];
            w[2 * i]     += win_sq_ptr[i];
            w[2 * i + 1] += win_sq_ptr[i];
        }
    } else if (ch <= 8) {
        for (int c = 0; c < ch; ++c) src_ptrs[c] = recon_chs[c].data();
        for (int i = 0; i < block_size; ++i) {
            const float wv  = win_ptr[i];
            const float wsq = win_sq_ptr[i];
            const size_t base = (size_t)(local_start + i) * ch;
            for (int c = 0; c < ch; ++c) {
                accum_ptr [base + c] += src_ptrs[c][i] * wv;
                weight_ptr[base + c] += wsq;
            }
        }
    } else {
        for (int i = 0; i < block_size; ++i) {
            const float wv  = win_ptr[i];
            const float wsq = win_sq_ptr[i];
            const size_t base = (size_t)(local_start + i) * ch;
            for (int c = 0; c < ch; ++c) {
                accum_ptr [base + c] += recon_chs[c][i] * wv;
                weight_ptr[base + c] += wsq;
            }
        }
    }
}
 
inline int extract_ready_samples(OverlapAddState& ola,
                                 std::vector<float>& write_buf)
{
    const int ready = ola.current_pos - ola.output_pos;
    if (ready <= 0) return 0;
    const int ch = ola.num_channels;
 
    const size_t offset = write_buf.size();
    write_buf.resize(offset + (size_t)ready * ch);
    float* out_ptr = write_buf.data() + offset;
 
    const float* accum_ptr  = ola.accum.data();
    const float* weight_ptr = ola.weight.data();
    const size_t start_elem = ola.head_offset * ch;
 
    const float* __restrict a = accum_ptr + start_elem;
    const float* __restrict w = weight_ptr + start_elem;
    const int total = ready * ch;
    for (int i = 0; i < total; ++i) {
        const float d = w[i] > 1e-9f ? w[i] : 1.0f;
        const float v = a[i] / d;
        out_ptr[i] = w[i] > 1e-9f ? v : 0.0f;
    }
    ola.head_offset += ready;
    ola.output_pos   = ola.current_pos;
    return ready;
}
 
inline void compact_ola_buffer(OverlapAddState& ola) {
    if (ola.head_offset == 0) return;
 
    const size_t ch = (size_t)ola.num_channels;
    const size_t remove_elements = ola.head_offset * ch;
    const size_t total_elements  = ola.accum.size();
    if (remove_elements >= total_elements) {
        ola.accum.clear();
        ola.weight.clear();
        ola.head_offset = 0;
        return;
    }
    const size_t remaining = total_elements - remove_elements;
 
    std::memmove(ola.accum.data(),
                 ola.accum.data() + remove_elements,
                 remaining * sizeof(float));
    std::memmove(ola.weight.data(),
                 ola.weight.data() + remove_elements,
                 remaining * sizeof(float));
    ola.accum.resize(remaining);
    ola.weight.resize(remaining);
    ola.head_offset = 0;
}
 
inline int extract_remaining(OverlapAddState& ola,
                             std::vector<float>& write_buf)
{
    const int ch = ola.num_channels;
    const size_t remaining = ola.accum.size() / ch - ola.head_offset;
    if (remaining == 0) return 0;
 
    const size_t offset = write_buf.size();
    write_buf.resize(offset + remaining * ch);
    float* out_ptr = write_buf.data() + offset;
 
    const float* accum_ptr  = ola.accum.data();
    const float* weight_ptr = ola.weight.data();
    const size_t start_elem = ola.head_offset * ch;
 
    for (size_t i = 0; i < remaining; ++i) {
        const size_t local_idx = start_elem + i * ch;
        for (int c = 0; c < ch; ++c) {
            const float w = weight_ptr[local_idx + c];
            const float v = (w > 1e-9f) ? (accum_ptr[local_idx + c] / w) : 0.0f;
            out_ptr[i * ch + c] = v;
        }
    }
    return (int)remaining;
}

/* Fast direct-OLA state: keeps only the right_overlap tail (<= 96 frames)
   in L1 cache and writes the 95% flat middle directly via AVX-512/AVX2
   interleave with zero accum/weight traffic or divisions. */
struct DirectOlaState {
    alignas(64) float tail_accum[96 * 2] = {};
    alignas(64) float tail_weight[96]    = {};
    int tail_len     = 0;
    int num_channels = 2;

    void init(int ch) {
        num_channels = ch;
        tail_len = 0;
    }

    void add_block(const std::vector<std::vector<float>>& chs,
                   int block_size, int left_overlap, int right_overlap,
                   const std::vector<float>& window,
                   const std::vector<float>& window_sq,
                   std::vector<float>& dst_vec) {
        const int hop = block_size - right_overlap;
        const int ov  = std::min(left_overlap, tail_len);
        const size_t ch = static_cast<size_t>(num_channels);
        const size_t old_sz = dst_vec.size();
        dst_vec.resize(old_sz + static_cast<size_t>(hop) * ch);
        float* __restrict out = dst_vec.data() + old_sz;
        const float* __restrict win    = window.data();
        const float* __restrict win_sq = window_sq.data();

        if (num_channels == 2) {
            const float* __restrict l = chs[0].data();
            const float* __restrict r = chs[1].data();

            for (int i = 0; i < ov; ++i) {
                const float w  = win[i];
                const float wt = tail_weight[i] + win_sq[i];
                const float inv_wt = (wt > 1e-9f) ? (1.0f / wt) : 0.0f;
                out[2 * i]     = (tail_accum[2 * i]     + l[i] * w) * inv_wt;
                out[2 * i + 1] = (tail_accum[2 * i + 1] + r[i] * w) * inv_wt;
            }
            for (int i = ov; i < left_overlap; ++i) {
                const float wt = win_sq[i];
                const float inv_wt = (wt > 1e-9f) ? (win[i] / wt) : 0.0f;
                out[2 * i]     = l[i] * inv_wt;
                out[2 * i + 1] = r[i] * inv_wt;
            }

            int i = left_overlap;
#if defined(__AVX512F__)
            const __m512i idx_lo = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
            const __m512i idx_hi = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
            for (; i + 16 <= hop; i += 16) {
                const __m512 a = _mm512_loadu_ps(l + i);
                const __m512 b = _mm512_loadu_ps(r + i);
                _mm512_storeu_ps(out + 2 * i,      _mm512_permutex2var_ps(a, idx_lo, b));
                _mm512_storeu_ps(out + 2 * i + 16, _mm512_permutex2var_ps(a, idx_hi, b));
            }
#elif defined(__AVX2__)
            for (; i + 8 <= hop; i += 8) {
                const __m256 a  = _mm256_loadu_ps(l + i);
                const __m256 b  = _mm256_loadu_ps(r + i);
                const __m256 lo = _mm256_unpacklo_ps(a, b);
                const __m256 hi = _mm256_unpackhi_ps(a, b);
                _mm256_storeu_ps(out + 2 * i,     _mm256_permute2f128_ps(lo, hi, 0x20));
                _mm256_storeu_ps(out + 2 * i + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
            }
#endif
            for (; i < hop; ++i) {
                out[2 * i]     = l[i];
                out[2 * i + 1] = r[i];
            }

            for (int j = 0; j < right_overlap; ++j) {
                const int idx = hop + j;
                const float w = win[idx];
                tail_accum[2 * j]     = l[idx] * w;
                tail_accum[2 * j + 1] = r[idx] * w;
                tail_weight[j]        = win_sq[idx];
            }
            tail_len = right_overlap;
        } else {
            const float* __restrict s = chs[0].data();
            for (int i = 0; i < ov; ++i) {
                const float wt = tail_weight[i] + win_sq[i];
                const float inv_wt = (wt > 1e-9f) ? (1.0f / wt) : 0.0f;
                out[i] = (tail_accum[i] + s[i] * win[i]) * inv_wt;
            }
            for (int i = ov; i < left_overlap; ++i) {
                const float wt = win_sq[i];
                out[i] = (wt > 1e-9f) ? (s[i] * win[i] / wt) : 0.0f;
            }
            if (hop > left_overlap) {
                std::memcpy(out + left_overlap, s + left_overlap,
                            static_cast<size_t>(hop - left_overlap) * sizeof(float));
            }
            for (int j = 0; j < right_overlap; ++j) {
                const int idx = hop + j;
                tail_accum[j]  = s[idx] * win[idx];
                tail_weight[j] = win_sq[idx];
            }
            tail_len = right_overlap;
        }
    }

    void flush_tail(std::vector<float>& dst_vec) {
        if (tail_len <= 0) return;
        const size_t ch = static_cast<size_t>(num_channels);
        const size_t old_sz = dst_vec.size();
        dst_vec.resize(old_sz + static_cast<size_t>(tail_len) * ch);
        float* __restrict out = dst_vec.data() + old_sz;
        if (num_channels == 2) {
            for (int i = 0; i < tail_len; ++i) {
                const float wt = tail_weight[i];
                const float inv_wt = (wt > 1e-9f) ? (1.0f / wt) : 0.0f;
                out[2 * i]     = tail_accum[2 * i]     * inv_wt;
                out[2 * i + 1] = tail_accum[2 * i + 1] * inv_wt;
            }
        } else {
            for (int i = 0; i < tail_len; ++i) {
                const float wt = tail_weight[i];
                out[i] = (wt > 1e-9f) ? (tail_accum[i] / wt) : 0.0f;
            }
        }
        tail_len = 0;
    }
};