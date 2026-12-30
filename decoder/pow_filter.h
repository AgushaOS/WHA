#pragma once
#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <stdexcept>
#include <cstring>
#include <fstream>
#include <fftw3.h>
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
         
         apply_subband_enhancement_ = (num_channels >= 2 ? (kbps_per_channel_ < 64.0f) : (kbps_per_channel_ <= 64.0f));
         low_bitrate_mode_ = (kbps_per_channel_ < 32.0f);
 
         in_     = fftwf_alloc_real(NFFT);
         out_c_  = fftwf_alloc_complex(NBINS);
         in_c2r_ = fftwf_alloc_complex(NBINS);
         out_    = fftwf_alloc_real(NFFT);
         
         if (!in_ || !out_c_ || !in_c2r_ || !out_) throw std::runtime_error("PowCodec: FFTW alloc failed");
         
         const char* wisdom_file = "fftw_wisdom.dat";
         std::ifstream wisdom_probe(wisdom_file, std::ios::binary);
         if (!wisdom_probe.good()) {
             std::ifstream decoder_wisdom_probe("decoder/fftw_wisdom.dat",
                                                std::ios::binary);
             if (decoder_wisdom_probe.good())
                 wisdom_file = "decoder/fftw_wisdom.dat";
         }
         wisdom_probe.close();
         fftwf_import_wisdom_from_filename(wisdom_file);
         r2c_ = fftwf_plan_dft_r2c_1d(NFFT, in_, out_c_, FFTW_MEASURE | FFTW_WISDOM_ONLY);
         if (!r2c_) r2c_ = fftwf_plan_dft_r2c_1d(NFFT, in_, out_c_, FFTW_ESTIMATE);
         c2r_ = fftwf_plan_dft_c2r_1d(NFFT, in_c2r_, out_, FFTW_MEASURE | FFTW_WISDOM_ONLY);
         if (!c2r_) c2r_ = fftwf_plan_dft_c2r_1d(NFFT, in_c2r_, out_, FFTW_ESTIMATE);
         
         if (!r2c_ || !c2r_) throw std::runtime_error("PowCodec: FFTW plan failed");
         
         win_.resize(NFFT);
         win_scaled_.resize(NFFT);
         win_sq_.resize(NFFT);
         win_norm_.resize(HOP);
         inv_win_norm_.resize(HOP);
         constexpr float inv_nfft = 1.0f / static_cast<float>(NFFT);
         for (int i = 0; i < NFFT; ++i) {
             float s = std::sin((float)M_PI * (float)i / (float)NFFT);
             win_[i] = std::sqrt(std::sin((float)(M_PI / 2.0) * s * s));
             win_scaled_[i] = win_[i] * inv_nfft;
             win_sq_[i] = win_[i] * win_[i];
         }
         for (int i = 0; i < HOP; ++i) {
             win_norm_[i] = win_sq_[i] + win_sq_[i + HOP];
             inv_win_norm_[i] = (win_norm_[i] > 1e-12f) ? (1.0f / win_norm_[i]) : 0.0f;
         }
         for (auto& ch : channels_) {
             ch.queue.reserve(20480);
             ch.acc.reserve(20480);
         }
         
     }
 
    ~PowCodec() {
        if (r2c_) fftwf_destroy_plan(r2c_);
        if (c2r_) fftwf_destroy_plan(c2r_);
        fftwf_free(in_); fftwf_free(out_c_); fftwf_free(in_c2r_); fftwf_free(out_);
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
#ifdef WHA_DEC_AVX2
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
        for (int c = 0; c < num_channels_; ++c) {
            ch_out_[c].clear();
            processChannel(channels_[c], ch_out_[c], false);
        }
        interleaveOutput(out);
    }

    void flush(std::vector<float>& out) {
        for (int c = 0; c < num_channels_; ++c) {
            ch_out_[c].clear();
            processChannel(channels_[c], ch_out_[c], true);
        }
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
    bool apply_subband_enhancement_ = false; 
    bool low_bitrate_mode_ = false;
    
    std::vector<ChannelState> channels_;
    std::vector<std::vector<float>> ch_out_; 
    fftwf_plan r2c_{};
    fftwf_plan c2r_{};
    float* in_ = nullptr;
    fftwf_complex* out_c_ = nullptr;
    fftwf_complex* in_c2r_ = nullptr;
    float* out_ = nullptr;
    std::vector<float> win_;
    std::vector<float> win_scaled_;
    std::vector<float> win_sq_;
    std::vector<float> win_norm_;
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
#ifdef WHA_DEC_AVX2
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
 
 
    void processFrame(const float* __restrict frame_in, float* __restrict acc_ptr) {
        constexpr float EPS = 1e-15f;
        constexpr float EPS_SQ = EPS * EPS;

        const float SHAPE_EXPONENT =
            0.5f / (low_bitrate_mode_ ? 0.75f : gamma_);

        constexpr int NUM_SUBBANDS = 32;

#ifdef WHA_DEC_AVX2
        for (int i = 0; i < NFFT; i += 8)
            _mm256_store_ps(in_ + i, _mm256_mul_ps(_mm256_loadu_ps(frame_in + i), _mm256_loadu_ps(win_.data() + i)));
#else
        for (int i = 0; i < NFFT; ++i)
            in_[i] = frame_in[i] * win_[i];
#endif

        fftwf_execute(r2c_);

        alignas(32) float mag_sq[NBINS];
        alignas(32) float gain[NBINS];

        const float GAIN_EXPONENT = SHAPE_EXPONENT - 0.5f;

#ifdef WHA_DEC_AVX2
        constexpr int VBINS = NBINS & ~7;
        const float* spec = reinterpret_cast<const float*>(out_c_);
        __m256 vmax = _mm256_setzero_ps();
        for (int i = 0; i < VBINS; i += 8) {
            const __m256 a = _mm256_loadu_ps(spec + 2 * i);
            const __m256 b = _mm256_loadu_ps(spec + 2 * i + 8);
            const __m256 re = _mm256_shuffle_ps(a, b, 0x88);
            const __m256 im = _mm256_shuffle_ps(a, b, 0xDD);
            const __m256 m_perm = _mm256_fmadd_ps(im, im, _mm256_mul_ps(re, re));
            const __m256 m = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(m_perm), 0xD8));
            _mm256_store_ps(mag_sq + i, m);
            vmax = _mm256_max_ps(vmax, m);
        }
        __m128 vm128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        vm128 = _mm_max_ps(vm128, _mm_movehl_ps(vm128, vm128));
        float max_mag_sq = _mm_cvtss_f32(_mm_max_ss(vm128, _mm_shuffle_ps(vm128, vm128, 1)));
        for (int i = VBINS; i < NBINS; ++i) {
            const float re = out_c_[i][0];
            const float im = out_c_[i][1];
            const float m = re * re + im * im;
            mag_sq[i] = m;
            if (m > max_mag_sq) max_mag_sq = m;
        }
#else
        for (int i = 0; i < NBINS; ++i) {
            const float re = out_c_[i][0];
            const float im = out_c_[i][1];
            mag_sq[i] = re * re + im * im;
        }
        float lanes[8] = {};
        for (int i = 0; i < NBINS - 1; i += 8)
            for (int k = 0; k < 8; ++k)
                lanes[k] = mag_sq[i + k] > lanes[k] ? mag_sq[i + k] : lanes[k];
        float max_mag_sq = mag_sq[NBINS - 1];
        for (int k = 0; k < 8; ++k)
            max_mag_sq = std::max(max_mag_sq, lanes[k]);
#endif

        float max_mag = EPS;
        if (max_mag_sq > EPS_SQ)
            max_mag = std::sqrt(max_mag_sq);
        max_mag *= max_mag_multiplier_;

        const float inv_max_sq = 1.0f / (max_mag * max_mag);

        int g_first = 0;
#ifdef WHA_DEC_AVX2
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
            for (int i = 0; i < VBINS; i += 8) {
                const __m256 msq = _mm256_load_ps(mag_sq + i);
                const __m256 n = _mm256_mul_ps(msq, vinv);
                const __m256 sn = _mm256_max_ps(n, vsafe);
                const __m256i bits = _mm256_castps_si256(sn);
                const __m256i e = _mm256_srai_epi32(_mm256_sub_epi32(bits, bias), 23);
                const __m256 m = _mm256_castsi256_ps(_mm256_sub_epi32(bits, _mm256_slli_epi32(e, 23)));
                const __m256 t = _mm256_div_ps(_mm256_sub_ps(m, one), _mm256_add_ps(m, one));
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
                _mm256_store_ps(gain + i, g);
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
            constexpr float CV_THRESHOLD = 0.65f;
            constexpr float PEAK_THRESHOLD = 2.0f;
            const bool steep = kbps_per_channel_ < 24.0f;

            alignas(32) float mag[LOW_BINS];
            int mi = 0;
#ifdef WHA_DEC_AVX2
            for (; mi + 8 <= LOW_BINS; mi += 8) {
                const __m256 sm = _mm256_sqrt_ps(_mm256_load_ps(mag_sq + mi));
                _mm256_store_ps(mag + mi, _mm256_mul_ps(_mm256_load_ps(gain + mi), sm));
            }
#endif
            for (; mi < LOW_BINS; ++mi)
                mag[mi] = gain[mi] * std::sqrt(mag_sq[mi]);

            int offset = 0;
            for (int band = 0; band < LOW_BANDS; ++band) {
                const int size = base_size + (band < remainder ? 1 : 0);
                float sum = 0.0f, sum_sq = 0.0f, max_val = 0.0f;
                int j = 0;
#ifdef WHA_DEC_AVX2
                __m256 vsum = _mm256_setzero_ps();
                __m256 vsq  = _mm256_setzero_ps();
                __m256 vmax_b = _mm256_setzero_ps();
                for (; j + 8 <= size; j += 8) {
                    const __m256 x = _mm256_loadu_ps(mag + offset + j);
                    vsum = _mm256_add_ps(vsum, x);
                    vsq  = _mm256_fmadd_ps(x, x, vsq);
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
#ifdef WHA_DEC_AVX2
                        const __m256 vinv_l = _mm256_set1_ps(inv_level);
                        const __m256 vone   = _mm256_set1_ps(1.0f);
                        if (steep) {
                            for (; i + 8 <= end; i += 8) {
                                const __m256 r = _mm256_min_ps(_mm256_mul_ps(_mm256_loadu_ps(mag + i), vinv_l), vone);
                                const __m256 fac = _mm256_mul_ps(r, _mm256_sqrt_ps(r));
                                _mm256_storeu_ps(gain + i, _mm256_mul_ps(_mm256_loadu_ps(gain + i), fac));
                            }
                        } else {
                            for (; i + 8 <= end; i += 8) {
                                const __m256 r = _mm256_min_ps(_mm256_mul_ps(_mm256_loadu_ps(mag + i), vinv_l), vone);
                                const __m256 fac = _mm256_sqrt_ps(r);
                                _mm256_storeu_ps(gain + i, _mm256_mul_ps(_mm256_loadu_ps(gain + i), fac));
                            }
                        }
#endif
                        for (; i < end; ++i) {
                            const float x = mag[i];
                            if (x < level && mag_sq[i] > EPS_SQ) {
                                const float r = x * inv_level;
                                const float sr = std::sqrt(r);
                                gain[i] *= steep ? (r * sr) : sr;
                            }
                        }
                    }
                }
                offset += size;
            }
        }

        int ci = 0;
#ifdef WHA_DEC_AVX2
        {
            const float* src_c = reinterpret_cast<const float*>(out_c_);
            float* dst_c = reinterpret_cast<float*>(in_c2r_);
            for (; ci < VBINS; ci += 8) {
                const __m256 g = _mm256_load_ps(gain + ci);
                const __m256 lo = _mm256_unpacklo_ps(g, g);
                const __m256 hi = _mm256_unpackhi_ps(g, g);
                const __m256 ga = _mm256_permute2f128_ps(lo, hi, 0x20);
                const __m256 gb = _mm256_permute2f128_ps(lo, hi, 0x31);
                _mm256_storeu_ps(dst_c + 2 * ci,     _mm256_mul_ps(_mm256_loadu_ps(src_c + 2 * ci),     ga));
                _mm256_storeu_ps(dst_c + 2 * ci + 8, _mm256_mul_ps(_mm256_loadu_ps(src_c + 2 * ci + 8), gb));
            }
        }
#endif
        for (; ci < NBINS; ++ci) {
            in_c2r_[ci][0] = out_c_[ci][0] * gain[ci];
            in_c2r_[ci][1] = out_c_[ci][1] * gain[ci];
        }

        fftwf_execute(c2r_);

#ifdef WHA_DEC_AVX2
        for (int i = 0; i < NFFT; i += 8) {
            const __m256 o = _mm256_load_ps(out_ + i);
            const __m256 w = _mm256_loadu_ps(win_scaled_.data() + i);
            const __m256 a = _mm256_loadu_ps(acc_ptr + i);
            _mm256_storeu_ps(acc_ptr + i, _mm256_fmadd_ps(o, w, a));
        }
#else
        for (int i = 0; i < NFFT; ++i)
            acc_ptr[i] += out_[i] * win_scaled_[i];
#endif
    }
 
    void ensureAcc(ChannelState& cs, int64_t end_pos) {
        const int64_t cur_end = cs.acc_start + (int64_t)cs.acc.size();
        if (end_pos <= cur_end) return;
        const size_t new_size = (size_t)(end_pos - cs.acc_start);
        cs.acc.resize(new_size, 0.0f);
    }
 
    void processChannel(ChannelState& cs, std::vector<float>& out, bool final) {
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
 
        const int64_t input_end = (int64_t)PAD + cs.total_in;
        while (true) {
            if (final && cs.next_frame >= input_end) break;
            int64_t q_idx = cs.next_frame - cs.queue_start;
            if (q_idx < 0) { cs.queue_start = cs.next_frame; q_idx = 0; }
            int64_t avail = (int64_t)cs.queue.size() - q_idx;
            if (avail < NFFT) {
                if (!final) break;
                if (avail <= 0 && cs.next_frame >= input_end) break;
                cs.queue.resize((size_t)(q_idx + NFFT), 0.0f);
            }
            ensureAcc(cs, cs.next_frame + NFFT);
            const int64_t a_idx = cs.next_frame - cs.acc_start;
            processFrame(cs.queue.data() + q_idx, cs.acc.data() + a_idx);
            cs.next_frame += HOP;
        }
 
        const int64_t finalized = cs.next_frame;
        int64_t emit_end = std::min(finalized, input_end);
        if (emit_end < cs.emitted) emit_end = cs.emitted;
        const int64_t emit_start = std::max(cs.emitted, int64_t(PAD));
        const size_t emit_count =
            emit_end > emit_start ? (size_t)(emit_end - emit_start) : 0;
        const size_t out_start = out.size();
        out.resize(out_start + emit_count);
        float* out_ptr = emit_count ? out.data() + out_start : nullptr;
        const int64_t acc_len = static_cast<int64_t>(cs.acc.size());
        for (int64_t p = emit_start; p < emit_end; ) {
            const int64_t idx = p - cs.acc_start;
            const size_t phase = static_cast<size_t>(p) & (HOP - 1);
            int64_t chunk = std::min<int64_t>(emit_end - p, static_cast<int64_t>(HOP - phase));
            if (idx >= 0 && idx + chunk <= acc_len) {
                const float* src = cs.acc.data() + idx;
                const float* invw = inv_win_norm_.data() + phase;
                float* dst = out_ptr + (p - emit_start);
                int64_t i = 0;
#ifdef WHA_DEC_AVX2
                for (; i + 8 <= chunk; i += 8)
                    _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(src + i), _mm256_loadu_ps(invw + i)));
#endif
                for (; i < chunk; ++i)
                    dst[i] = src[i] * invw[i];
                p += chunk;
            } else {
                float v = 0.0f;
                if (idx >= 0 && idx < acc_len)
                    v = cs.acc[static_cast<size_t>(idx)] * inv_win_norm_[phase];
                out_ptr[static_cast<size_t>(p - emit_start)] = v;
                ++p;
            }
        }
        cs.emitted = emit_end;
 
        int64_t q_drop = cs.next_frame - cs.queue_start;
        if (q_drop >= 2048) {
            if (q_drop < (int64_t)cs.queue.size()) {
                size_t drop = (size_t)q_drop;
                size_t remaining = cs.queue.size() - drop;
                std::memmove(cs.queue.data(), cs.queue.data() + drop, remaining * sizeof(float));
                cs.queue.resize(remaining);
                cs.queue_start += drop;
            } else {
                cs.queue_start += (int64_t)cs.queue.size();
                cs.queue.clear();
            }
        }
 
        int64_t a_drop = cs.emitted - cs.acc_start;
        if (a_drop >= 2048) {
            if (a_drop < (int64_t)cs.acc.size()) {
                size_t drop = (size_t)a_drop;
                size_t remaining = cs.acc.size() - drop;
                std::memmove(cs.acc.data(), cs.acc.data() + drop, remaining * sizeof(float));
                cs.acc.resize(remaining);
                cs.acc_start += drop;
            } else {
                cs.acc_start += (int64_t)cs.acc.size();
                cs.acc.clear();
            }
        }
    }
 
 
};