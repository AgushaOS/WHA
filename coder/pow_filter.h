#pragma once
#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <stdexcept>
#include <cstring>
#include <cfloat>
#include "simd_utils.h"
#include "fft2048.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

inline float powf(float x, float y) {
    if (x <= 0.0f) return 0.0f;
    return std::exp2f(y * std::log2f(x));
}

class PowCodec {
    static std::string wisdom_path() {
        const std::string name = "fftw_wisdom.dat";
        if (std::ifstream(name).good()) return name;
#ifdef __linux__
        char exe[4096];
        const ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe));
        if (n > 0 && n < static_cast<ssize_t>(sizeof(exe))) {
            const std::string path(exe, static_cast<size_t>(n));
            return path.substr(0, path.rfind('/') + 1) + name;
        }
#endif
        return name;
    }
public:
    static constexpr int NFFT  = 2048;
    static constexpr int HOP   = 1024;
    static constexpr int NBINS = NFFT / 2 + 1;
    static constexpr int PAD   = NFFT / 2;

    PowCodec(int num_channels, float gamma, float kbps_per_channel)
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

        low_bitrate_mode_ = (kbps_per_channel_ < 32.0f);

        /* Pre-trigger static FFT2048 table initialization */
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
    float max_mag_multiplier_ = 1.0f;
    bool  low_bitrate_mode_   = false;

    std::vector<ChannelState> channels_;

    alignas(64) float win_[NFFT];
    alignas(64) float win_first_norm_[HOP];
    alignas(64) float win_second_norm_[HOP];

    /* Scratch buffers for FFT (16 KB total, L1-resident) */
    alignas(64) float spec_re_[1040];
    alignas(64) float spec_im_[1040];
    alignas(64) float tmp_re_[1040];
    alignas(64) float tmp_im_[1040];
    alignas(64) float mags_[1040];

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
#elif defined(WHA_AVX2)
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
#elif defined(WHA_AVX2)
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

    void processFrame(const float* __restrict frame,
                      float* __restrict prev_ola,
                      float* __restrict out_hop,
                      bool emit_hop) {
        constexpr float EPS    = 1e-15f;
        constexpr float EPS_SQ = EPS * EPS;
        const float pow_gamma = low_bitrate_mode_ ? 0.75f : gamma_;
        const float SCALE_EXPONENT = (pow_gamma - 1.0f) * 0.5f;

        wha_fft::r2c_2048_windowed(frame, win_, spec_re_, spec_im_, tmp_re_, tmp_im_);

        /* Pure SoA magnitude^2 + max_mag_sq + spectral scaling (zero AoS shuffle!) */
        float max_mag_sq = 0.0f;
#if defined(__AVX512F__)
        __m512 vmax = _mm512_setzero_ps();
        for (int i = 0; i < 1024; i += 16) {
            const __m512 re = _mm512_load_ps(spec_re_ + i);
            const __m512 im = _mm512_load_ps(spec_im_ + i);
            const __m512 m  = _mm512_fmadd_ps(im, im, _mm512_mul_ps(re, re));
            _mm512_store_ps(mags_ + i, m);
            vmax = _mm512_max_ps(vmax, m);
        }
        max_mag_sq = _mm512_reduce_max_ps(vmax);
        const float nyq_m = spec_re_[1024] * spec_re_[1024];
        if (nyq_m > max_mag_sq) max_mag_sq = nyq_m;

        float max_mag = (max_mag_sq > EPS_SQ) ? std::sqrt(max_mag_sq) : EPS;
        max_mag *= max_mag_multiplier_;
        const float inv_max_sq = 1.0f / (max_mag * max_mag);

        const __m512 vinv = _mm512_set1_ps(inv_max_sq);
        const __m512 vexp = _mm512_set1_ps(SCALE_EXPONENT);
        const __m512 veps = _mm512_set1_ps(EPS_SQ);
        const __m512 vmin = _mm512_set1_ps(FLT_MIN);
        for (int i = 0; i < 1024; i += 16) {
            const __m512 m = _mm512_load_ps(mags_ + i);
            const __m512 x = _mm512_max_ps(_mm512_mul_ps(m, vinv), vmin);
            const __mmask16 gt = _mm512_cmp_ps_mask(m, veps, _CMP_GT_OQ);
            const __m512 sc = _mm512_maskz_mov_ps(gt, simd::pow_ps(x, vexp));
            _mm512_store_ps(spec_re_ + i, _mm512_mul_ps(_mm512_load_ps(spec_re_ + i), sc));
            _mm512_store_ps(spec_im_ + i, _mm512_mul_ps(_mm512_load_ps(spec_im_ + i), sc));
        }
#elif defined(WHA_AVX2)
        __m256 vmax = _mm256_setzero_ps();
        for (int i = 0; i < 1024; i += 8) {
            const __m256 re = _mm256_load_ps(spec_re_ + i);
            const __m256 im = _mm256_load_ps(spec_im_ + i);
            const __m256 m  = _mm256_fmadd_ps(im, im, _mm256_mul_ps(re, re));
            _mm256_store_ps(mags_ + i, m);
            vmax = _mm256_max_ps(vmax, m);
        }
        max_mag_sq = simd::hmax(vmax);
        const float nyq_m = spec_re_[1024] * spec_re_[1024];
        if (nyq_m > max_mag_sq) max_mag_sq = nyq_m;

        float max_mag = (max_mag_sq > EPS_SQ) ? std::sqrt(max_mag_sq) : EPS;
        max_mag *= max_mag_multiplier_;
        const float inv_max_sq = 1.0f / (max_mag * max_mag);

        const __m256 vinv = _mm256_set1_ps(inv_max_sq);
        const __m256 vexp = _mm256_set1_ps(SCALE_EXPONENT);
        const __m256 veps = _mm256_set1_ps(EPS_SQ);
        const __m256 vmin = _mm256_set1_ps(FLT_MIN);
        for (int i = 0; i < 1024; i += 8) {
            const __m256 m = _mm256_load_ps(mags_ + i);
            const __m256 x = _mm256_max_ps(_mm256_mul_ps(m, vinv), vmin);
            const __m256 sc = _mm256_and_ps(simd::pow_ps(x, vexp),
                                            _mm256_cmp_ps(m, veps, _CMP_GT_OQ));
            _mm256_store_ps(spec_re_ + i, _mm256_mul_ps(_mm256_load_ps(spec_re_ + i), sc));
            _mm256_store_ps(spec_im_ + i, _mm256_mul_ps(_mm256_load_ps(spec_im_ + i), sc));
        }
#endif
        const float nyq_sc = (nyq_m > EPS_SQ) ? powf(nyq_m * inv_max_sq, SCALE_EXPONENT) : 0.0f;
        spec_re_[1024] *= nyq_sc;
        spec_im_[1024] = 0.0f;

        /* Reuse mags_/tmp_re_? No, keep tmp_re_/tmp_im_ + separate scratch or reuse spec_re_?
           Note: c2r_2048_ola reads spec_re_/spec_im_ into a_re/a_im (tmp_re_/tmp_im_) FIRST,
           then FFTs a -> b (into spec_re_/spec_im_ — safe because spec is no longer read!). */
        wha_fft::c2r_2048_ola(spec_re_, spec_im_,
                              tmp_re_, tmp_im_,
                              spec_re_, spec_im_,
                              win_first_norm_, win_second_norm_,
                              prev_ola, out_hop, emit_hop);
    }
};
