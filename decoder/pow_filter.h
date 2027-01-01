#pragma once
#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <stdexcept>
#include <cstring>
#include "fft2048.h"

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define WHA_DEC_AVX2 1
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
 
inline float powf(float x, float y) {
    if (x <= 0.0f) return 0.0f;
    return std::exp2f(y * std::log2f(x));
}

static inline float fast_log2f(float x) {
    int32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    const int32_t e = (bits - 0x3f3504f3) >> 23;
    bits -= e * (1 << 23);
    float m;
    std::memcpy(&m, &bits, sizeof(m));
    const float t = (m - 1.0f) / (m + 1.0f);
    const float t2 = t * t;
    return static_cast<float>(e) + t * (2.8853900818f + t2 * (0.9617966939f +
           t2 * (0.5770780164f + t2 * 0.4121985831f)));
}

static inline float fast_exp2f(float y) {
    const int32_t k = static_cast<int32_t>(y + 256.5f) - 256;
    const float f = y - static_cast<float>(k);
    const float poly = 1.0f + f * (0.6931471806f + f * (0.2402265070f +
        f * (0.0555041087f + f * (0.0096181291f + f * (0.0013333558f +
        f * 0.0001540353f)))));
    const int32_t bits = (k + 127) * (1 << 23);
    float scale;
    std::memcpy(&scale, &bits, sizeof(scale));
    return poly * scale;
}

class PowCodec {
public:
    static constexpr int NFFT  = 2048;
    static constexpr int HOP   = 1024;
    static constexpr int NBINS = NFFT / 2 + 1;
    static constexpr int PAD   = NFFT / 2;
 
    PowCodec(int num_channels, float gamma, bool /*encode*/, float kbps_per_channel)
        : num_channels_(num_channels), gamma_(gamma),
          kbps_per_channel_(kbps_per_channel),
          channels_(num_channels)
    {
        if (num_channels_ <= 0) throw std::runtime_error("PowCodec: bad channels");
        if (std::fabs(gamma_ - 0.85f) > 1e-6f)
            throw std::runtime_error("PowCodec: this optimized version requires gamma = 0.85");

        if (kbps_per_channel_ < 48.0f) {
            max_mag_multiplier_ = 16.0f;
        } else if (kbps_per_channel_ < 64.0f) {
            max_mag_multiplier_ = 4.0f;
        } else {
            max_mag_multiplier_ = 1.0f;
        }

        apply_subband_enhancement_ = (num_channels >= 2 ? (kbps_per_channel_ < 64.0f)
                                                        : (kbps_per_channel_ <= 64.0f));
        low_bitrate_mode_ = (kbps_per_channel_ < 32.0f);

        (void)wha_fft::tables2048();

        constexpr float inv_nfft = 1.0f / static_cast<float>(NFFT);
        alignas(64) float win_sq[NFFT];
        for (int i = 0; i < NFFT; ++i) {
            float s = std::sin(static_cast<float>(M_PI) * static_cast<float>(i) / static_cast<float>(NFFT));
            win_[i] = std::sqrt(std::sin(static_cast<float>(M_PI / 2.0) * s * s));
            win_sq[i] = win_[i] * win_[i];
        }
        for (int i = 0; i < HOP; ++i) {
            const float wn = win_sq[i] + win_sq[i + HOP];
            const float inv_wn = (wn > 1e-12f) ? (1.0f / wn) : 0.0f;
            win_first_norm_[i]  = win_[i]       * inv_nfft * inv_wn;
            win_second_norm_[i] = win_[i + HOP] * inv_nfft * inv_wn;
        }
    }

    ~PowCodec() = default;

    PowCodec(const PowCodec&) = delete;
    PowCodec& operator=(const PowCodec&) = delete;

    void process(const float* __restrict in, size_t frames, std::vector<float>& out) {
        if (frames == 0) return;
        out.reserve(out.size() + frames * static_cast<size_t>(num_channels_));

        if (num_channels_ == 2) {
            processStereo(in, frames, out);
            return;
        }
        if (num_channels_ == 1) {
            processMono(in, frames, out);
            return;
        }
        processGeneric(in, frames, out);
    }

    void flush(std::vector<float>& out) {
        const int64_t total_in = channels_[0].total_in;
        if (total_in == 0) return;

        if (!channels_[0].seeded) {
            for (int c = 0; c < num_channels_; ++c) {
                ChannelState& cs = channels_[c];
                std::memset(cs.frame_buf, 0, HOP * sizeof(float));
                if (cs.fill < HOP)
                    std::memset(cs.frame_buf + HOP + cs.fill, 0,
                                static_cast<size_t>(HOP - cs.fill) * sizeof(float));
                processFrame(cs.frame_buf, cs.prev_ola, nullptr, false);
                std::memcpy(cs.frame_buf, cs.frame_buf + HOP, HOP * sizeof(float));
                cs.fill = 0;
                cs.seeded = true;
            }
        }

        const size_t ch = static_cast<size_t>(num_channels_);
        alignas(64) float hop0[HOP];
        alignas(64) float hop1[HOP];
        std::vector<float> hop_gen;
        if (num_channels_ > 2) hop_gen.resize(ch * HOP);

        while (channels_[0].emitted < total_in) {
            const size_t n_emit = static_cast<size_t>(
                std::min<int64_t>(HOP, total_in - channels_[0].emitted));
            if (num_channels_ == 2) {
                for (int c = 0; c < 2; ++c) {
                    ChannelState& cs = channels_[c];
                    if (cs.fill < HOP)
                        std::memset(cs.frame_buf + HOP + cs.fill, 0,
                                    static_cast<size_t>(HOP - cs.fill) * sizeof(float));
                    processFrame(cs.frame_buf, cs.prev_ola, (c == 0) ? hop0 : hop1, true);
                    std::memcpy(cs.frame_buf, cs.frame_buf + HOP, HOP * sizeof(float));
                    cs.fill = 0;
                    cs.emitted += static_cast<int64_t>(n_emit);
                }
                appendStereoInterleaved(out, hop0, hop1, n_emit);
            } else if (num_channels_ == 1) {
                ChannelState& cs = channels_[0];
                if (cs.fill < HOP)
                    std::memset(cs.frame_buf + HOP + cs.fill, 0,
                                static_cast<size_t>(HOP - cs.fill) * sizeof(float));
                processFrame(cs.frame_buf, cs.prev_ola, hop0, true);
                std::memcpy(cs.frame_buf, cs.frame_buf + HOP, HOP * sizeof(float));
                cs.fill = 0;
                cs.emitted += static_cast<int64_t>(n_emit);
                const size_t old_sz = out.size();
                out.resize(old_sz + n_emit);
                std::memcpy(out.data() + old_sz, hop0, n_emit * sizeof(float));
            } else {
                for (int c = 0; c < num_channels_; ++c) {
                    ChannelState& cs = channels_[c];
                    if (cs.fill < HOP)
                        std::memset(cs.frame_buf + HOP + cs.fill, 0,
                                    static_cast<size_t>(HOP - cs.fill) * sizeof(float));
                    processFrame(cs.frame_buf, cs.prev_ola, hop_gen.data() + static_cast<size_t>(c) * HOP, true);
                    std::memcpy(cs.frame_buf, cs.frame_buf + HOP, HOP * sizeof(float));
                    cs.fill = 0;
                    cs.emitted += static_cast<int64_t>(n_emit);
                }
                const size_t old_sz = out.size();
                out.resize(old_sz + n_emit * ch);
                float* dst = out.data() + old_sz;
                for (size_t i = 0; i < n_emit; ++i)
                    for (int c = 0; c < num_channels_; ++c)
                        dst[i * ch + static_cast<size_t>(c)] = hop_gen[static_cast<size_t>(c) * HOP + i];
            }
        }
    }
 
    void reset() {
        for (auto& cs : channels_) cs = ChannelState{};
    }
 
private:
    struct alignas(64) ChannelState {
        alignas(64) float frame_buf[NFFT] = {};
        alignas(64) float prev_ola[HOP]   = {};
        int     fill     = 0;
        int64_t total_in = 0;
        int64_t emitted  = 0;
        bool    seeded   = false;
    };

    int   num_channels_;
    float gamma_;
    float kbps_per_channel_;
    float max_mag_multiplier_        = 1.0f;
    bool  apply_subband_enhancement_ = false;
    bool  low_bitrate_mode_          = false;

    std::vector<ChannelState> channels_;

    alignas(64) float win_[NFFT];
    alignas(64) float win_first_norm_[HOP];
    alignas(64) float win_second_norm_[HOP];

    alignas(64) float spec_re_[1040];
    alignas(64) float spec_im_[1040];
    alignas(64) float tmp_re_[1040];
    alignas(64) float tmp_im_[1040];
    alignas(64) float mag_sq_[1040];
    alignas(64) float gain_[1040];

    static inline void deinterleaveStereo(const float* __restrict in,
                                          float* __restrict q0,
                                          float* __restrict q1,
                                          size_t n) {
        size_t f = 0;
#if defined(__AVX512F__)
        const __m512i idx_ev = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i idx_od = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        for (; f + 16 <= n; f += 16) {
            const __m512 a = _mm512_loadu_ps(in + 2 * f);
            const __m512 b = _mm512_loadu_ps(in + 2 * f + 16);
            _mm512_storeu_ps(q0 + f, _mm512_permutex2var_ps(a, idx_ev, b));
            _mm512_storeu_ps(q1 + f, _mm512_permutex2var_ps(a, idx_od, b));
        }
#elif defined(WHA_DEC_AVX2)
        for (; f + 8 <= n; f += 8) {
            const __m256 a = _mm256_loadu_ps(in + 2 * f);
            const __m256 b = _mm256_loadu_ps(in + 2 * f + 8);
            const __m256 c0 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a, b, 0x88)), 0xD8));
            const __m256 c1 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a, b, 0xDD)), 0xD8));
            _mm256_storeu_ps(q0 + f, c0);
            _mm256_storeu_ps(q1 + f, c1);
        }
#endif
        for (; f < n; ++f) {
            q0[f] = in[2 * f];
            q1[f] = in[2 * f + 1];
        }
    }

    static inline void appendStereoInterleaved(std::vector<float>& out,
                                               const float* __restrict s0,
                                               const float* __restrict s1,
                                               size_t n) {
        const size_t old_sz = out.size();
        out.resize(old_sz + n * 2);
        float* __restrict dst = out.data() + old_sz;
        size_t f = 0;
#if defined(__AVX512F__)
        const __m512i idx_lo = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        const __m512i idx_hi = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
        for (; f + 16 <= n; f += 16) {
            const __m512 a = _mm512_loadu_ps(s0 + f);
            const __m512 b = _mm512_loadu_ps(s1 + f);
            _mm512_storeu_ps(dst + 2 * f,      _mm512_permutex2var_ps(a, idx_lo, b));
            _mm512_storeu_ps(dst + 2 * f + 16, _mm512_permutex2var_ps(a, idx_hi, b));
        }
#elif defined(WHA_DEC_AVX2)
        for (; f + 8 <= n; f += 8) {
            const __m256 a = _mm256_loadu_ps(s0 + f);
            const __m256 b = _mm256_loadu_ps(s1 + f);
            const __m256 lo = _mm256_unpacklo_ps(a, b);
            const __m256 hi = _mm256_unpackhi_ps(a, b);
            _mm256_storeu_ps(dst + 2 * f,     _mm256_permute2f128_ps(lo, hi, 0x20));
            _mm256_storeu_ps(dst + 2 * f + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
        }
#endif
        for (; f < n; ++f) {
            dst[2 * f]     = s0[f];
            dst[2 * f + 1] = s1[f];
        }
    }

    inline void seedChannel(ChannelState& cs, float x_next) {
        cs.frame_buf[0] = x_next;
        for (int i = 1; i < HOP; ++i)
            cs.frame_buf[i] = cs.frame_buf[NFFT - i];
        processFrame(cs.frame_buf, cs.prev_ola, nullptr, false);
        std::memcpy(cs.frame_buf, cs.frame_buf + HOP, HOP * sizeof(float));
        cs.frame_buf[HOP] = x_next;
        cs.fill = 1;
        cs.seeded = true;
    }

    void processStereo(const float* __restrict in, size_t frames, std::vector<float>& out) {
        ChannelState& c0 = channels_[0];
        ChannelState& c1 = channels_[1];
        c0.total_in += static_cast<int64_t>(frames);
        c1.total_in += static_cast<int64_t>(frames);

        alignas(64) float hop0[HOP];
        alignas(64) float hop1[HOP];
        size_t pos = 0;

        if (!c0.seeded) {
            const size_t need = static_cast<size_t>(HOP - c0.fill);
            const size_t take = std::min(frames - pos, need);
            if (take > 0) {
                deinterleaveStereo(in + 2 * pos,
                                   c0.frame_buf + HOP + c0.fill,
                                   c1.frame_buf + HOP + c1.fill, take);
                c0.fill += static_cast<int>(take);
                c1.fill += static_cast<int>(take);
                pos += take;
            }
            if (c0.fill == HOP && pos < frames) {
                seedChannel(c0, in[2 * pos]);
                seedChannel(c1, in[2 * pos + 1]);
                ++pos;
            } else {
                return;
            }
        }

        while (pos < frames) {
            const size_t need = static_cast<size_t>(HOP - c0.fill);
            const size_t take = std::min(frames - pos, need);
            deinterleaveStereo(in + 2 * pos,
                               c0.frame_buf + HOP + c0.fill,
                               c1.frame_buf + HOP + c1.fill, take);
            c0.fill += static_cast<int>(take);
            c1.fill += static_cast<int>(take);
            pos += take;

            if (c0.fill == HOP) {
                processFrame(c0.frame_buf, c0.prev_ola, hop0, true);
                processFrame(c1.frame_buf, c1.prev_ola, hop1, true);
                std::memcpy(c0.frame_buf, c0.frame_buf + HOP, HOP * sizeof(float));
                std::memcpy(c1.frame_buf, c1.frame_buf + HOP, HOP * sizeof(float));
                c0.fill = 0;
                c1.fill = 0;
                c0.emitted += HOP;
                c1.emitted += HOP;
                appendStereoInterleaved(out, hop0, hop1, HOP);
            }
        }
    }

    void processMono(const float* __restrict in, size_t frames, std::vector<float>& out) {
        ChannelState& c0 = channels_[0];
        c0.total_in += static_cast<int64_t>(frames);

        alignas(64) float hop0[HOP];
        size_t pos = 0;

        if (!c0.seeded) {
            const size_t need = static_cast<size_t>(HOP - c0.fill);
            const size_t take = std::min(frames - pos, need);
            if (take > 0) {
                std::memcpy(c0.frame_buf + HOP + c0.fill, in + pos, take * sizeof(float));
                c0.fill += static_cast<int>(take);
                pos += take;
            }
            if (c0.fill == HOP && pos < frames) {
                seedChannel(c0, in[pos]);
                ++pos;
            } else {
                return;
            }
        }
        float lanes[8] = {};
        for (int i = 0; i < NBINS - 1; i += 8)
            for (int k = 0; k < 8; ++k)
                lanes[k] = mag_sq[i + k] > lanes[k] ? mag_sq[i + k] : lanes[k];
        float max_mag_sq = mag_sq[NBINS - 1];
        for (int k = 0; k < 8; ++k)
            max_mag_sq = std::max(max_mag_sq, lanes[k]);
#endif

        while (pos < frames) {
            const size_t need = static_cast<size_t>(HOP - c0.fill);
            const size_t take = std::min(frames - pos, need);
            std::memcpy(c0.frame_buf + HOP + c0.fill, in + pos, take * sizeof(float));
            c0.fill += static_cast<int>(take);
            pos += take;

            if (c0.fill == HOP) {
                processFrame(c0.frame_buf, c0.prev_ola, hop0, true);
                std::memcpy(c0.frame_buf, c0.frame_buf + HOP, HOP * sizeof(float));
                c0.fill = 0;
                c0.emitted += HOP;
                const size_t old_sz = out.size();
                out.resize(old_sz + HOP);
                std::memcpy(out.data() + old_sz, hop0, HOP * sizeof(float));
            }
        }
    }

    void processGeneric(const float* __restrict in, size_t frames, std::vector<float>& out) {
        const size_t ch = static_cast<size_t>(num_channels_);
        for (int c = 0; c < num_channels_; ++c)
            channels_[c].total_in += static_cast<int64_t>(frames);

        std::vector<float> hop_gen(ch * HOP);
        size_t pos = 0;

        if (!channels_[0].seeded) {
            const size_t need = static_cast<size_t>(HOP - channels_[0].fill);
            const size_t take = std::min(frames - pos, need);
            if (take > 0) {
                for (int c = 0; c < num_channels_; ++c) {
                    float* dst = channels_[c].frame_buf + HOP + channels_[c].fill;
                    for (size_t i = 0; i < take; ++i)
                        dst[i] = in[(pos + i) * ch + static_cast<size_t>(c)];
                    channels_[c].fill += static_cast<int>(take);
                }
                pos += take;
            }
            if (channels_[0].fill == HOP && pos < frames) {
                for (int c = 0; c < num_channels_; ++c)
                    seedChannel(channels_[c], in[pos * ch + static_cast<size_t>(c)]);
                ++pos;
            } else {
                return;
            }
        }

        while (pos < frames) {
            const size_t need = static_cast<size_t>(HOP - channels_[0].fill);
            const size_t take = std::min(frames - pos, need);
            for (int c = 0; c < num_channels_; ++c) {
                float* dst = channels_[c].frame_buf + HOP + channels_[c].fill;
                for (size_t i = 0; i < take; ++i)
                    dst[i] = in[(pos + i) * ch + static_cast<size_t>(c)];
                channels_[c].fill += static_cast<int>(take);
            }
            pos += take;

            if (channels_[0].fill == HOP) {
                for (int c = 0; c < num_channels_; ++c) {
                    ChannelState& cs = channels_[c];
                    processFrame(cs.frame_buf, cs.prev_ola, hop_gen.data() + static_cast<size_t>(c) * HOP, true);
                    std::memcpy(cs.frame_buf, cs.frame_buf + HOP, HOP * sizeof(float));
                    cs.fill = 0;
                    cs.emitted += HOP;
                }
                const size_t old_sz = out.size();
                out.resize(old_sz + HOP * ch);
                float* dst = out.data() + old_sz;
                for (size_t i = 0; i < HOP; ++i)
                    for (int c = 0; c < num_channels_; ++c)
                        dst[i * ch + static_cast<size_t>(c)] = hop_gen[static_cast<size_t>(c) * HOP + i];
            }
        }
    }

    void processFrame(const float* __restrict frame_in,
                      float* __restrict prev_ola,
                      float* __restrict out_hop,
                      bool emit_hop) {
        constexpr float EPS    = 1e-15f;
        constexpr float EPS_SQ = EPS * EPS;
        const float SHAPE_EXPONENT = 0.5f / (low_bitrate_mode_ ? 0.75f : gamma_);
        const float GAIN_EXPONENT  = SHAPE_EXPONENT - 0.5f;
        constexpr int NUM_SUBBANDS = 32;

        wha_fft::r2c_2048_windowed(frame_in, win_, spec_re_, spec_im_, tmp_re_, tmp_im_);

        float max_mag_sq = 0.0f;
#if defined(__AVX512F__)
        __m512 vmax = _mm512_setzero_ps();
        for (int i = 0; i < 1024; i += 16) {
            const __m512 re = _mm512_load_ps(spec_re_ + i);
            const __m512 im = _mm512_load_ps(spec_im_ + i);
            const __m512 m  = _mm512_fmadd_ps(im, im, _mm512_mul_ps(re, re));
            _mm512_store_ps(mag_sq_ + i, m);
            vmax = _mm512_max_ps(vmax, m);
        }
        max_mag_sq = _mm512_reduce_max_ps(vmax);
#elif defined(WHA_DEC_AVX2)
        __m256 vmax = _mm256_setzero_ps();
        for (int i = 0; i < 1024; i += 8) {
            const __m256 re = _mm256_load_ps(spec_re_ + i);
            const __m256 im = _mm256_load_ps(spec_im_ + i);
            const __m256 m  = _mm256_fmadd_ps(im, im, _mm256_mul_ps(re, re));
            _mm256_store_ps(mag_sq_ + i, m);
            vmax = _mm256_max_ps(vmax, m);
        }
        {
            __m128 vm128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
            vm128 = _mm_max_ps(vm128, _mm_movehl_ps(vm128, vm128));
            max_mag_sq = _mm_cvtss_f32(_mm_max_ss(vm128, _mm_shuffle_ps(vm128, vm128, 1)));
        }
#endif
        mag_sq_[1024] = spec_re_[1024] * spec_re_[1024];
        if (mag_sq_[1024] > max_mag_sq) max_mag_sq = mag_sq_[1024];

        float max_mag = (max_mag_sq > EPS_SQ) ? std::sqrt(max_mag_sq) : EPS;
        max_mag *= max_mag_multiplier_;
        const float inv_max_sq = 1.0f / (max_mag * max_mag);

#if defined(__AVX512F__)
        {
            const __m512 vinv = _mm512_set1_ps(inv_max_sq);
            const __m512 vsafe = _mm512_set1_ps(1e-37f);
            const __m512 veps = _mm512_set1_ps(EPS_SQ);
            const __m512 vexp = _mm512_set1_ps(GAIN_EXPONENT);
            const __m512 one  = _mm512_set1_ps(1.0f);
            const __m512i bias = _mm512_set1_epi32(0x3f3504f3);
            const __m512 c_l3 = _mm512_set1_ps(0.4121985831f);
            const __m512 c_l2 = _mm512_set1_ps(0.5770780164f);
            const __m512 c_l1 = _mm512_set1_ps(0.9617966939f);
            const __m512 c_l0 = _mm512_set1_ps(2.8853900818f);
            const __m512 c_256_5 = _mm512_set1_ps(256.5f);
            const __m512i i_256 = _mm512_set1_epi32(256);
            const __m512i i_127 = _mm512_set1_epi32(127);
            const __m512 c_e6 = _mm512_set1_ps(0.0001540353f);
            const __m512 c_e5 = _mm512_set1_ps(0.0013333558f);
            const __m512 c_e4 = _mm512_set1_ps(0.0096181291f);
            const __m512 c_e3 = _mm512_set1_ps(0.0555041087f);
            const __m512 c_e2 = _mm512_set1_ps(0.2402265070f);
            const __m512 c_e1 = _mm512_set1_ps(0.6931471806f);
            for (int i = 0; i < 1024; i += 16) {
                const __m512 msq = _mm512_load_ps(mag_sq_ + i);
                const __m512 sn  = _mm512_max_ps(_mm512_mul_ps(msq, vinv), vsafe);
                const __m512i bits = _mm512_castps_si512(sn);
                const __m512i e = _mm512_srai_epi32(_mm512_sub_epi32(bits, bias), 23);
                const __m512 m  = _mm512_castsi512_ps(_mm512_sub_epi32(bits, _mm512_slli_epi32(e, 23)));
                const __m512 den = _mm512_add_ps(m, one);
                __m512 rcp = _mm512_rcp14_ps(den);
                rcp = _mm512_mul_ps(rcp, _mm512_fnmadd_ps(den, rcp, _mm512_set1_ps(2.0f)));
                const __m512 t  = _mm512_mul_ps(_mm512_sub_ps(m, one), rcp);
                const __m512 t2 = _mm512_mul_ps(t, t);
                __m512 p = _mm512_fmadd_ps(t2, c_l3, c_l2);
                p = _mm512_fmadd_ps(t2, p, c_l1);
                p = _mm512_fmadd_ps(t2, p, c_l0);
                const __m512 lg = _mm512_fmadd_ps(t, p, _mm512_cvtepi32_ps(e));

                const __m512 y = _mm512_mul_ps(vexp, lg);
                const __m512i k = _mm512_sub_epi32(_mm512_cvttps_epi32(_mm512_add_ps(y, c_256_5)), i_256);
                const __m512 f = _mm512_sub_ps(y, _mm512_cvtepi32_ps(k));
                __m512 q = _mm512_fmadd_ps(f, c_e6, c_e5);
                q = _mm512_fmadd_ps(f, q, c_e4);
                q = _mm512_fmadd_ps(f, q, c_e3);
                q = _mm512_fmadd_ps(f, q, c_e2);
                q = _mm512_fmadd_ps(f, q, c_e1);
                q = _mm512_fmadd_ps(f, q, one);
                const __m512 sc = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(k, i_127), 23));
                const __mmask16 gt = _mm512_cmp_ps_mask(msq, veps, _CMP_GT_OQ);
                const __m512 g = _mm512_maskz_mul_ps(gt, q, sc);
                if (!apply_subband_enhancement_) {
                    _mm512_store_ps(spec_re_ + i, _mm512_mul_ps(_mm512_load_ps(spec_re_ + i), g));
                    _mm512_store_ps(spec_im_ + i, _mm512_mul_ps(_mm512_load_ps(spec_im_ + i), g));
                } else {
                    _mm512_store_ps(gain_ + i, g);
                }
            }
        }
#elif defined(WHA_DEC_AVX2)
        {
            const __m256 vinv = _mm256_set1_ps(inv_max_sq);
            const __m256 vsafe = _mm256_set1_ps(1e-37f);
            const __m256 veps = _mm256_set1_ps(EPS_SQ);
            const __m256 vexp = _mm256_set1_ps(GAIN_EXPONENT);
            const __m256 one = _mm256_set1_ps(1.0f);
            const __m256i bias = _mm256_set1_epi32(0x3f3504f3);
            const __m256 c_l3 = _mm256_set1_ps(0.4121985831f);
            const __m256 c_l2 = _mm256_set1_ps(0.5770780164f);
            const __m256 c_l1 = _mm256_set1_ps(0.9617966939f);
            const __m256 c_l0 = _mm256_set1_ps(2.8853900818f);
            const __m256 c_256_5 = _mm256_set1_ps(256.5f);
            const __m256i i_256 = _mm256_set1_epi32(256);
            const __m256i i_127 = _mm256_set1_epi32(127);
            const __m256 c_e6 = _mm256_set1_ps(0.0001540353f);
            const __m256 c_e5 = _mm256_set1_ps(0.0013333558f);
            const __m256 c_e4 = _mm256_set1_ps(0.0096181291f);
            const __m256 c_e3 = _mm256_set1_ps(0.0555041087f);
            const __m256 c_e2 = _mm256_set1_ps(0.2402265070f);
            const __m256 c_e1 = _mm256_set1_ps(0.6931471806f);
            for (int i = 0; i < 1024; i += 8) {
                const __m256 msq = _mm256_load_ps(mag_sq_ + i);
                const __m256 sn = _mm256_max_ps(_mm256_mul_ps(msq, vinv), vsafe);
                const __m256i bits = _mm256_castps_si256(sn);
                const __m256i e = _mm256_srai_epi32(_mm256_sub_epi32(bits, bias), 23);
                const __m256 m = _mm256_castsi256_ps(_mm256_sub_epi32(bits, _mm256_slli_epi32(e, 23)));
                const __m256 den = _mm256_add_ps(m, one);
                __m256 rcp = _mm256_rcp_ps(den);
                rcp = _mm256_mul_ps(rcp, _mm256_fnmadd_ps(den, rcp, _mm256_set1_ps(2.0f)));
                const __m256 t = _mm256_mul_ps(_mm256_sub_ps(m, one), rcp);
                const __m256 t2 = _mm256_mul_ps(t, t);
                __m256 p = _mm256_fmadd_ps(t2, c_l3, c_l2);
                p = _mm256_fmadd_ps(t2, p, c_l1);
                p = _mm256_fmadd_ps(t2, p, c_l0);
                const __m256 lg = _mm256_fmadd_ps(t, p, _mm256_cvtepi32_ps(e));

                const __m256 y = _mm256_mul_ps(vexp, lg);
                const __m256i k = _mm256_sub_epi32(_mm256_cvttps_epi32(_mm256_add_ps(y, c_256_5)), i_256);
                const __m256 f = _mm256_sub_ps(y, _mm256_cvtepi32_ps(k));
                __m256 q = _mm256_fmadd_ps(f, c_e6, c_e5);
                q = _mm256_fmadd_ps(f, q, c_e4);
                q = _mm256_fmadd_ps(f, q, c_e3);
                q = _mm256_fmadd_ps(f, q, c_e2);
                q = _mm256_fmadd_ps(f, q, c_e1);
                q = _mm256_fmadd_ps(f, q, one);
                const __m256 sc = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k, i_127), 23));
                const __m256 g = _mm256_and_ps(_mm256_mul_ps(q, sc), _mm256_cmp_ps(msq, veps, _CMP_GT_OQ));
                if (!apply_subband_enhancement_) {
                    _mm256_store_ps(spec_re_ + i, _mm256_mul_ps(_mm256_load_ps(spec_re_ + i), g));
                    _mm256_store_ps(spec_im_ + i, _mm256_mul_ps(_mm256_load_ps(spec_im_ + i), g));
                } else {
                    _mm256_store_ps(gain_ + i, g);
                }
            }
        }
#endif
        {
            const float n = mag_sq_[1024] * inv_max_sq;
            const float safe_n = n > 1e-37f ? n : 1e-37f;
            const float g = mag_sq_[1024] > EPS_SQ ? fast_exp2f(GAIN_EXPONENT * fast_log2f(safe_n)) : 0.0f;
            gain_[1024] = g;
            if (!apply_subband_enhancement_) {
                spec_re_[1024] *= g;
                spec_im_[1024] = 0.0f;
            }
            g_first = VBINS;
        }
#endif
        for (int i = g_first; i < NBINS; ++i) {
            const float n = mag_sq[i] * inv_max_sq;
            const float safe_n = n > 1e-37f ? n : 1e-37f;
            const float g = fast_exp2f(GAIN_EXPONENT * fast_log2f(safe_n));
            gain[i] = mag_sq[i] > EPS_SQ ? g : 0.0f;
        }

        if (apply_subband_enhancement_) {
            constexpr int base_size = NBINS / NUM_SUBBANDS;
            constexpr int remainder = NBINS % NUM_SUBBANDS;
            constexpr int LOW_BANDS = 16;
            constexpr int LOW_BINS =
                LOW_BANDS * base_size + (remainder < LOW_BANDS ? remainder : LOW_BANDS);
            constexpr float CV_THRESHOLD   = 0.65f;
            constexpr float PEAK_THRESHOLD = 2.0f;
            const bool steep = kbps_per_channel_ < 24.0f;

            alignas(64) float mag[LOW_BINS + 16];
            int mi = 0;
#if defined(__AVX512F__)
            for (; mi + 16 <= LOW_BINS; mi += 16)
                _mm512_store_ps(mag + mi, _mm512_mul_ps(_mm512_load_ps(gain_ + mi), _mm512_sqrt_ps(_mm512_load_ps(mag_sq_ + mi))));
#elif defined(WHA_DEC_AVX2)
            for (; mi + 8 <= LOW_BINS; mi += 8)
                _mm256_store_ps(mag + mi, _mm256_mul_ps(_mm256_load_ps(gain_ + mi), _mm256_sqrt_ps(_mm256_load_ps(mag_sq_ + mi))));
#endif
            for (; mi < LOW_BINS; ++mi)
                mag[mi] = gain_[mi] * std::sqrt(mag_sq_[mi]);

            int offset = 0;
            for (int band = 0; band < LOW_BANDS; ++band) {
                const int size = base_size + (band < remainder ? 1 : 0);
                float sum = 0.0f, sum_sq = 0.0f, max_val = 0.0f;
                int j = 0;
#if defined(__AVX512F__)
                __m512 vsum = _mm512_setzero_ps(), vsq = vsum, vmax_b = vsum;
                for (; j + 16 <= size; j += 16) {
                    const __m512 x = _mm512_loadu_ps(mag + offset + j);
                    vsum   = _mm512_add_ps(vsum, x);
                    vsq    = _mm512_fmadd_ps(x, x, vsq);
                    vmax_b = _mm512_max_ps(vmax_b, x);
                }
                sum     = _mm512_reduce_add_ps(vsum);
                sum_sq  = _mm512_reduce_add_ps(vsq);
                max_val = _mm512_reduce_max_ps(vmax_b);
#elif defined(WHA_DEC_AVX2)
                __m256 vsum = _mm256_setzero_ps(), vsq = vsum, vmax_b = vsum;
                for (; j + 8 <= size; j += 8) {
                    const __m256 x = _mm256_loadu_ps(mag + offset + j);
                    vsum   = _mm256_add_ps(vsum, x);
                    vsq    = _mm256_fmadd_ps(x, x, vsq);
                    vmax_b = _mm256_max_ps(vmax_b, x);
                }
                {
                    __m128 s = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
                    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                    sum = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
                    __m128 q = _mm_add_ps(_mm256_castps256_ps128(vsq), _mm256_extractf128_ps(vsq, 1));
                    q = _mm_add_ps(q, _mm_movehl_ps(q, q));
                    sum_sq = _mm_cvtss_f32(_mm_add_ss(q, _mm_shuffle_ps(q, q, 1)));
                    __m128 m = _mm_max_ps(_mm256_castps256_ps128(vmax_b), _mm256_extractf128_ps(vmax_b, 1));
                    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
                    max_val = _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 1)));
                }
#endif
                for (; j < size; ++j) {
                    const float x = mag[offset + j];
                    sum += x;
                    sum_sq += x * x;
                    if (x > max_val) max_val = x;
                }
                const float inv_size = 1.0f / static_cast<float>(size);
                const float level = sum * inv_size;

                if (level > EPS) {
                    const float variance = std::max(0.0f, sum_sq * inv_size - level * level);
                    const float inv_lvl_eps = 1.0f / (level + EPS);
                    const float cv = std::sqrt(variance) * inv_lvl_eps;
                    const float peak_ratio = max_val * inv_lvl_eps;

                    if (cv > CV_THRESHOLD || peak_ratio > PEAK_THRESHOLD) {
                        const float inv_level = 1.0f / level;
                        int i = offset;
                        const int end = offset + size;
#if defined(__AVX512F__)
                        const __m512 vinv_l = _mm512_set1_ps(inv_level);
                        const __m512 vone   = _mm512_set1_ps(1.0f);
                        if (steep) {
                            for (; i + 16 <= end; i += 16) {
                                const __m512 r = _mm512_min_ps(_mm512_mul_ps(_mm512_loadu_ps(mag + i), vinv_l), vone);
                                const __m512 fac = _mm512_mul_ps(r, _mm512_sqrt_ps(r));
                                _mm512_storeu_ps(gain_ + i, _mm512_mul_ps(_mm512_loadu_ps(gain_ + i), fac));
                            }
                        } else {
                            for (; i + 16 <= end; i += 16) {
                                const __m512 r = _mm512_min_ps(_mm512_mul_ps(_mm512_loadu_ps(mag + i), vinv_l), vone);
                                _mm512_storeu_ps(gain_ + i, _mm512_mul_ps(_mm512_loadu_ps(gain_ + i), _mm512_sqrt_ps(r)));
                            }
                        }
#elif defined(WHA_DEC_AVX2)
                        const __m256 vinv_l = _mm256_set1_ps(inv_level);
                        const __m256 vone   = _mm256_set1_ps(1.0f);
                        if (steep) {
                            for (; i + 8 <= end; i += 8) {
                                const __m256 r = _mm256_min_ps(_mm256_mul_ps(_mm256_loadu_ps(mag + i), vinv_l), vone);
                                const __m256 fac = _mm256_mul_ps(r, _mm256_sqrt_ps(r));
                                _mm256_storeu_ps(gain_ + i, _mm256_mul_ps(_mm256_loadu_ps(gain_ + i), fac));
                            }
                        } else {
                            for (; i + 8 <= end; i += 8) {
                                const __m256 r = _mm256_min_ps(_mm256_mul_ps(_mm256_loadu_ps(mag + i), vinv_l), vone);
                                _mm256_storeu_ps(gain_ + i, _mm256_mul_ps(_mm256_loadu_ps(gain_ + i), _mm256_sqrt_ps(r)));
                            }
                        }
#endif
                        for (; i < end; ++i) {
                            const float x = mag[i];
                            if (x < level && mag_sq_[i] > EPS_SQ) {
                                const float r = x * inv_level;
                                const float sr = std::sqrt(r);
                                gain_[i] *= steep ? (r * sr) : sr;
                            }
                        }
                    }
                }
                offset += size;
            }

            /* Apply gain_ to SoA spec_re_/spec_im_ */
#if defined(__AVX512F__)
            for (int i = 0; i < 1024; i += 16) {
                const __m512 g = _mm512_load_ps(gain_ + i);
                _mm512_store_ps(spec_re_ + i, _mm512_mul_ps(_mm512_load_ps(spec_re_ + i), g));
                _mm512_store_ps(spec_im_ + i, _mm512_mul_ps(_mm512_load_ps(spec_im_ + i), g));
            }
#elif defined(WHA_DEC_AVX2)
            for (int i = 0; i < 1024; i += 8) {
                const __m256 g = _mm256_load_ps(gain_ + i);
                _mm256_store_ps(spec_re_ + i, _mm256_mul_ps(_mm256_load_ps(spec_re_ + i), g));
                _mm256_store_ps(spec_im_ + i, _mm256_mul_ps(_mm256_load_ps(spec_im_ + i), g));
            }
#endif
            spec_re_[1024] *= gain_[1024];
            spec_im_[1024] = 0.0f;
        }

        wha_fft::c2r_2048_ola(spec_re_, spec_im_,
                              tmp_re_, tmp_im_,
                              spec_re_, spec_im_,
                              win_first_norm_, win_second_norm_,
                              prev_ola, out_hop, emit_hop);
    }
};
