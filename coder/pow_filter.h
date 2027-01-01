#pragma once
#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <stdexcept>
#include <cstring>
#include <fftw3.h>
#include <cfloat>
#include <string>
#include <fstream>
#ifdef __linux__
#include <unistd.h>
#endif
#include "simd_utils.h"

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
    static constexpr int FFT_BATCH = 1;
    static constexpr int NBINS = NFFT / 2 + 1;
    static constexpr int PAD   = NFFT / 2;

    PowCodec(int num_channels, float gamma, float kbps_per_channel)
       : num_channels_(num_channels), gamma_(gamma), 
         kbps_per_channel_(kbps_per_channel),
         channels_(num_channels), ch_out_(num_channels)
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

         in_     = fftwf_alloc_real(NFFT);
         out_    = fftwf_alloc_complex(NBINS);
         
         if (!in_ || !out_) throw std::runtime_error("PowCodec: FFTW alloc failed");
         
         const std::string wisdom_file = wisdom_path();
         fftwf_import_wisdom_from_filename(wisdom_file.c_str());
         r2c_ = fftwf_plan_dft_r2c_1d(NFFT, in_, out_, FFTW_MEASURE | FFTW_WISDOM_ONLY);
         c2r_ = fftwf_plan_dft_c2r_1d(NFFT, out_, in_, FFTW_MEASURE | FFTW_WISDOM_ONLY);
         if (!r2c_ || !c2r_) {
             if (r2c_) fftwf_destroy_plan(r2c_);
             if (c2r_) fftwf_destroy_plan(c2r_);
             r2c_ = fftwf_plan_dft_r2c_1d(NFFT, in_, out_, FFTW_MEASURE);
             c2r_ = fftwf_plan_dft_c2r_1d(NFFT, out_, in_, FFTW_MEASURE);
             fftwf_export_wisdom_to_filename(wisdom_file.c_str());
         }
         if (!r2c_ || !c2r_) throw std::runtime_error("PowCodec: FFTW plan failed");

         win_.resize(NFFT);
         win_scaled_.resize(NFFT);
         win_sq_.resize(NFFT);
         inv_win_norm_.resize(HOP);
         constexpr float inv_nfft = 1.0f / static_cast<float>(NFFT);
         for (int i = 0; i < NFFT; ++i) {
             float s = std::sin((float)M_PI * (float)i / (float)NFFT);
             win_[i] = std::sqrt(std::sin((float)(M_PI / 2.0) * s * s));
             win_scaled_[i] = win_[i] * inv_nfft;
             win_sq_[i] = win_[i] * win_[i];
         }
         for (int i = 0; i < HOP; ++i) {
             const float wn = win_sq_[i] + win_sq_[i + HOP];
             inv_win_norm_[i] = (wn > 1e-12f) ? (1.0f / wn) : 0.0f;
         }

         for (auto& ch : channels_) {
             ch.queue.reserve(12288);
             ch.acc.reserve(12288);
         }
     }

    ~PowCodec() {
        if (r2c_) fftwf_destroy_plan(r2c_);
        if (c2r_) fftwf_destroy_plan(c2r_);
        fftwf_free(in_); fftwf_free(out_);
    }

    PowCodec(const PowCodec&) = delete;
    PowCodec& operator=(const PowCodec&) = delete;

    void process(const float* in, size_t frames, std::vector<float>& out) {
        if (frames == 0) return;
        out.reserve(out.size() + frames * num_channels_);
        if (num_channels_ == 2) {
            size_t old0 = channels_[0].queue.size();
            size_t old1 = channels_[1].queue.size();
            channels_[0].queue.resize(old0 + frames);
            channels_[1].queue.resize(old1 + frames);
            float* q0 = channels_[0].queue.data() + old0;
            float* q1 = channels_[1].queue.data() + old1;
            size_t f = 0;
#ifdef WHA_AVX2
            for (; f + 8 <= frames; f += 8) {
                const __m256 a = _mm256_loadu_ps(in + 2 * f);
                const __m256 b = _mm256_loadu_ps(in + 2 * f + 8);
                const __m256 c0 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a, b, 0x88)), 0xD8));
                const __m256 c1 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a, b, 0xDD)), 0xD8));
                _mm256_storeu_ps(q0 + f, c0);
                _mm256_storeu_ps(q1 + f, c1);
            }
#endif
            for (; f < frames; ++f) {
                q0[f] = in[2 * f];
                q1[f] = in[2 * f + 1];
            }
            channels_[0].total_in += frames;
            channels_[1].total_in += frames;
        } else if (num_channels_ == 1) {
            size_t old0 = channels_[0].queue.size();
            channels_[0].queue.resize(old0 + frames);
            std::memcpy(channels_[0].queue.data() + old0, in, frames * sizeof(float));
            channels_[0].total_in += frames;
        } else {
            for (int c = 0; c < num_channels_; ++c) {
                size_t old_size = channels_[c].queue.size();
                channels_[c].queue.resize(old_size + frames);
                for (size_t f = 0; f < frames; ++f)
                    channels_[c].queue[old_size + f] = in[f * num_channels_ + c];
                channels_[c].total_in += frames;
            }
        }
        for (auto& channel_out : ch_out_)
            channel_out.clear();
        processChannels(false);
        interleaveOutput(out);
    }

    void flush(std::vector<float>& out) {
        for (auto& channel_out : ch_out_)
            channel_out.clear();
        processChannels(true);
        interleaveOutput(out);
    }

    void reset() {
        for (auto& cs : channels_) cs = ChannelState{};
    }

private:
    struct ChannelState {
        std::vector<float> queue;
        std::vector<float> acc;
        int64_t queue_start = 0;
        int64_t acc_start   = 0;
        int64_t next_frame  = 0;
        int64_t emitted     = 0;
        int64_t total_in    = 0;
        bool seeded      = false;
        bool tail_padded = false;
    };

    int num_channels_;
    float gamma_;
    float kbps_per_channel_; 
    float max_mag_multiplier_ = 1.0f; 
    bool low_bitrate_mode_ = false;
    
    std::vector<ChannelState> channels_;
    std::vector<std::vector<float>> ch_out_; 
    fftwf_plan r2c_{};
    fftwf_plan c2r_{};
    float* in_ = nullptr;
    fftwf_complex* out_ = nullptr;
    std::vector<float> win_;
    std::vector<float> win_scaled_;
    std::vector<float> win_sq_;
    std::vector<float> inv_win_norm_;

    void interleaveOutput(std::vector<float>& out) {
        const size_t n_out = ch_out_.empty() ? 0 : ch_out_[0].size();
        if (n_out == 0) return;
        size_t out_old_size = out.size();
        out.resize(out_old_size + n_out * num_channels_);
        float* dst = out.data() + out_old_size;
        if (num_channels_ == 2) {
            const float* s0 = ch_out_[0].data();
            const float* s1 = ch_out_[1].data();
            size_t f = 0;
#ifdef WHA_AVX2
            for (; f + 8 <= n_out; f += 8) {
                const __m256 a = _mm256_loadu_ps(s0 + f);
                const __m256 b = _mm256_loadu_ps(s1 + f);
                const __m256 lo = _mm256_unpacklo_ps(a, b);
                const __m256 hi = _mm256_unpackhi_ps(a, b);
                _mm256_storeu_ps(dst + 2 * f,     _mm256_permute2f128_ps(lo, hi, 0x20));
                _mm256_storeu_ps(dst + 2 * f + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
            }
#endif
            for (; f < n_out; ++f) {
                dst[2 * f]     = s0[f];
                dst[2 * f + 1] = s1[f];
            }
        } else if (num_channels_ == 1) {
            std::memcpy(dst, ch_out_[0].data(), n_out * sizeof(float));
        } else {
            for (size_t f = 0; f < n_out; ++f)
                for (int c = 0; c < num_channels_; ++c)
                    dst[f * num_channels_ + c] = ch_out_[c][f];
        }
    }

    void processFrame(const float* frame) {
        constexpr float EPS = 1e-15f;
        constexpr float EPS_SQ = EPS * EPS;
        const float pow_gamma = low_bitrate_mode_ ? 0.75f : gamma_;
        const float SCALE_EXPONENT = (pow_gamma - 1.0f) * 0.5f;
#ifdef WHA_AVX2
        for (int i = 0; i < NFFT; i += 8)
            _mm256_store_ps(in_ + i, _mm256_mul_ps(_mm256_loadu_ps(frame + i), _mm256_loadu_ps(win_.data() + i)));
#else
        for (int i = 0; i < NFFT; ++i)
            in_[i] = frame[i] * win_[i];
#endif
        fftwf_execute(r2c_);

#ifdef WHA_AVX2
        constexpr int VBINS = NBINS & ~7;
        float* spec = reinterpret_cast<float*>(out_);
        alignas(32) float mags[VBINS];   

        __m256 vmax = _mm256_setzero_ps();
        for (int i = 0; i < VBINS; i += 8) {
            const __m256 a = _mm256_loadu_ps(spec + 2 * i);
            const __m256 b = _mm256_loadu_ps(spec + 2 * i + 8);
            const __m256 m = _mm256_hadd_ps(_mm256_mul_ps(a, a), _mm256_mul_ps(b, b));
            _mm256_store_ps(mags + i, m);
            vmax = _mm256_max_ps(vmax, m);
        }
        float max_mag_sq = simd::hmax(vmax);
        for (int i = VBINS; i < NBINS; ++i)
            max_mag_sq = std::max(max_mag_sq, out_[i][0] * out_[i][0] + out_[i][1] * out_[i][1]);
#else
        float max_mag_sq = 0.0f;
        for (int i = 0; i < NBINS; ++i) {
            const float re = out_[i][0];
            const float im = out_[i][1];
            max_mag_sq = std::max(max_mag_sq, re * re + im * im);
        }
#endif

        float max_mag = EPS;
        if (max_mag_sq > EPS_SQ)
            max_mag = std::sqrt(max_mag_sq);
        max_mag *= max_mag_multiplier_;
        const float inv_max_sq = 1.0f / (max_mag * max_mag);

        int first = 0;
#ifdef WHA_AVX2
        const __m256 vinv = _mm256_set1_ps(inv_max_sq);
        const __m256 vexp = _mm256_set1_ps(SCALE_EXPONENT);
        const __m256 veps = _mm256_set1_ps(EPS_SQ);
        const __m256 vmin = _mm256_set1_ps(FLT_MIN);
        for (int i = 0; i < VBINS; i += 8) {
            const __m256 m = _mm256_load_ps(mags + i);
            const __m256 x = _mm256_max_ps(_mm256_mul_ps(m, vinv), vmin);
            const __m256 scale = _mm256_and_ps(simd::pow_ps(x, vexp),
                                               _mm256_cmp_ps(m, veps, _CMP_GT_OQ));
            float* pa = spec + 2 * i;
            float* pb = pa + 8;
            _mm256_storeu_ps(pa, _mm256_mul_ps(_mm256_loadu_ps(pa), _mm256_unpacklo_ps(scale, scale)));
            _mm256_storeu_ps(pb, _mm256_mul_ps(_mm256_loadu_ps(pb), _mm256_unpackhi_ps(scale, scale)));
        }
        first = VBINS;
#endif
        for (int i = first; i < NBINS; ++i) {
            const float re = out_[i][0];
            const float im = out_[i][1];
            const float mag_sq = re * re + im * im;
            const float scale = mag_sq > EPS_SQ
                ? powf(mag_sq * inv_max_sq, SCALE_EXPONENT) : 0.0f;
            out_[i][0] = re * scale;
            out_[i][1] = im * scale;
        }
        fftwf_execute(c2r_);
    }

    void ensureAcc(ChannelState& cs, int64_t end_pos) {
        const int64_t cur_end = cs.acc_start + (int64_t)cs.acc.size();
        if (end_pos <= cur_end) return;
        const size_t new_size = (size_t)(end_pos - cs.acc_start);
        cs.acc.resize(new_size, 0.0f);
    }

    void prepareChannel(ChannelState& cs, bool final) {
        if (!cs.seeded) {
            if (cs.queue.size() < (size_t)PAD + 1 && !final) return;
            const int have = (int)cs.queue.size();
            cs.queue.resize(static_cast<size_t>(PAD + have));
            std::memmove(cs.queue.data() + PAD, cs.queue.data(), static_cast<size_t>(have) * sizeof(float));
            if (have >= PAD + 1) {
                for (int i = 0; i < PAD; ++i)
                    cs.queue[i] = cs.queue[PAD + PAD - i];
            } else {
                std::memset(cs.queue.data(), 0, static_cast<size_t>(PAD) * sizeof(float));
            }
            cs.queue_start = 0;
            cs.next_frame = 0;
            cs.seeded = true;
        }

        if (final && !cs.tail_padded) {
            cs.tail_padded = true;
            if (cs.queue_start == 0) {
                const int64_t real_end = (int64_t)PAD + cs.total_in;
                if ((int64_t)cs.queue.size() < real_end)
                    cs.queue.resize((size_t)real_end, 0.0f);
                if (cs.total_in >= (int64_t)PAD + 2) {
                    for (int i = 0; i < PAD; ++i) {
                        const int64_t idx = real_end - 2 - i;
                        float v = (idx >= 0 && idx < (int64_t)cs.queue.size()) ? cs.queue[(size_t)idx] : 0.0f;
                        cs.queue.push_back(v);
                    }
                } else {
                    cs.queue.resize(cs.queue.size() + (size_t)PAD, 0.0f);
                }
            } else {
                cs.queue.resize(cs.queue.size() + (size_t)NFFT + (size_t)PAD, 0.0f);
            }
        }
    }

    void processChannels(bool final) {
        for (auto& cs : channels_)
            prepareChannel(cs, final);

        while (true) {
            const int64_t next_frame = channels_[0].next_frame;
            const int64_t input_end = PAD + channels_[0].total_in;
            if (final && next_frame >= input_end)
                break;

            int batch_frames = 0;
            while (batch_frames < FFT_BATCH) {
                const int64_t frame_pos = next_frame +
                    static_cast<int64_t>(batch_frames) * HOP;
                if (final && frame_pos >= input_end)
                    break;

                bool frame_available = true;
                for (int channel = 0; channel < num_channels_; ++channel) {
                    ChannelState& cs = channels_[channel];
                    if (cs.next_frame != next_frame ||
                        cs.total_in != channels_[0].total_in)
                        throw std::runtime_error("POW channel frame states diverged");

                    int64_t q_idx = frame_pos - cs.queue_start;
                    if (q_idx < 0) {
                        cs.queue_start = frame_pos;
                        q_idx = 0;
                    }
                    const int64_t avail =
                        static_cast<int64_t>(cs.queue.size()) - q_idx;
                    if (avail < NFFT) {
                        if (!final) {
                            frame_available = false;
                            break;
                        }
                        cs.queue.resize(static_cast<size_t>(q_idx + NFFT), 0.0f);
                    }

                }
                if (!frame_available)
                    break;
                ++batch_frames;
            }

            if (batch_frames == 0 || (!final && batch_frames < FFT_BATCH))
                break;

            for (int channel = 0; channel < num_channels_; ++channel) {
                ChannelState& cs = channels_[channel];
                for (int frame = 0; frame < batch_frames; ++frame) {
                    const int64_t frame_pos = next_frame +
                        static_cast<int64_t>(frame) * HOP;
                    const int64_t q_idx = frame_pos - cs.queue_start;
                    processFrame(cs.queue.data() + q_idx);
                    ensureAcc(cs, frame_pos + NFFT);
                    const int64_t a_idx = frame_pos - cs.acc_start;
                    float* acc_ptr = cs.acc.data() + a_idx;
#ifdef WHA_AVX2
                    for (int i = 0; i < NFFT; i += 8) {
                        const __m256 o = _mm256_load_ps(in_ + i);
                        const __m256 w = _mm256_loadu_ps(win_scaled_.data() + i);
                        const __m256 a = _mm256_loadu_ps(acc_ptr + i);
                        _mm256_storeu_ps(acc_ptr + i, _mm256_fmadd_ps(o, w, a));
                    }
#else
                    for (int i = 0; i < NFFT; ++i)
                        acc_ptr[i] += in_[i] * win_scaled_[i];
#endif
                }
                cs.next_frame += static_cast<int64_t>(batch_frames) * HOP;
            }
        }

        for (int channel = 0; channel < num_channels_; ++channel) {
            ChannelState& cs = channels_[channel];
            std::vector<float>& out = ch_out_[channel];
            const int64_t input_end = PAD + cs.total_in;
            const int64_t finalized = cs.next_frame;
            int64_t emit_end = std::min(finalized, input_end);
            if (emit_end < cs.emitted)
                emit_end = cs.emitted;
            const int64_t emit_start =
                std::min(emit_end, std::max<int64_t>(cs.emitted, PAD));
            const size_t output_start = out.size();
            const size_t output_count = static_cast<size_t>(emit_end - emit_start);
            out.resize(output_start + output_count);
            float* dst = out.data() + output_start;
            for (int64_t p = emit_start; p < emit_end; ) {
                const int64_t phase = p % HOP;
                const int64_t n = std::min<int64_t>(HOP - phase, emit_end - p);
                const float* src = cs.acc.data() + (p - cs.acc_start);
                const float* w0 = win_sq_.data() + phase;
                if (p < HOP) {
                    for (int64_t i = 0; i < n; ++i) dst[i] = src[i] / w0[i];
                } else {
                    const float* invw = inv_win_norm_.data() + phase;
                    int64_t i = 0;
#ifdef WHA_AVX2
                    for (; i + 8 <= n; i += 8)
                        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(src + i), _mm256_loadu_ps(invw + i)));
#endif
                    for (; i < n; ++i) dst[i] = src[i] * invw[i];
                }
                dst += n;
                p += n;
            }
            cs.emitted = emit_end;

            int64_t q_drop = cs.next_frame - cs.queue_start;
            if (q_drop >= 2048) {
                if (q_drop < static_cast<int64_t>(cs.queue.size())) {
                    const size_t drop = static_cast<size_t>(q_drop);
                    const size_t remaining = cs.queue.size() - drop;
                    std::memmove(cs.queue.data(), cs.queue.data() + drop,
                                 remaining * sizeof(float));
                    cs.queue.resize(remaining);
                    cs.queue_start += static_cast<int64_t>(drop);
                } else {
                    cs.queue_start += static_cast<int64_t>(cs.queue.size());
                    cs.queue.clear();
                }
            }

            const int64_t a_drop = cs.emitted - cs.acc_start;
            if (a_drop >= 2048) {
                if (a_drop < static_cast<int64_t>(cs.acc.size())) {
                    const size_t drop = static_cast<size_t>(a_drop);
                    const size_t remaining = cs.acc.size() - drop;
                    std::memmove(cs.acc.data(), cs.acc.data() + drop,
                                 remaining * sizeof(float));
                    cs.acc.resize(remaining);
                    cs.acc_start += static_cast<int64_t>(drop);
                } else {
                    cs.acc_start += static_cast<int64_t>(cs.acc.size());
                    cs.acc.clear();
                }
            }
        }
    }

};

