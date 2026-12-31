#ifndef ENTROPY_DECODER_H
#define ENTROPY_DECODER_H

#include <vector>
#include <cstdint>
#include <cstring>
#include <cstddef>
#if defined(__SSE4_1__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef _MSC_VER
#include <intrin.h>
#endif

inline int32_t zigzag_decode(uint32_t n) {
    return static_cast<int32_t>((n >> 1) ^ -(n & 1u));
}

class BitReaderMSB {
private:
    const uint8_t* ptr_;
    const uint8_t* end_;
    uint64_t buf_ = 0;
    int bit_left_ = 64;

    static inline int clz64(uint64_t x) {
        if (x == 0) return 64;
#ifdef _MSC_VER
        unsigned long index;
        _BitScanReverse64(&index, x);
        return 63 - static_cast<int>(index);
#else
        return __builtin_clzll(x);
#endif
    }

    inline void refill_tail(int bit_off) {
        if (ptr_ >= end_) {
            ptr_ = end_;
            buf_ = 0;
            bit_left_ = 64;
            return;
        }
        const size_t rem = static_cast<size_t>(end_ - ptr_);
        uint64_t w = 0;
        for (size_t i = 0; i < rem; ++i)
            w |= static_cast<uint64_t>(ptr_[i]) << (56 - 8 * i);
        buf_ = w << bit_off;
        bit_left_ = 64 - bit_off;
    }

public:
    BitReaderMSB(const uint8_t* data, size_t size)
        : ptr_(data), end_(data + size), buf_(0), bit_left_(64) {
        refill();
    }

    inline void refill() {
        const int consumed = 64 - bit_left_;
        ptr_ += (consumed >> 3);
        const int bit_off = consumed & 7;
        if (__builtin_expect(ptr_ + 8 <= end_, 1)) {
            uint64_t w;
            std::memcpy(&w, ptr_, 8);
            buf_ = __builtin_bswap64(w) << bit_off;
            bit_left_ = 64 - bit_off;
        } else {
            refill_tail(bit_off);
        }
    }

    inline void ensure_bits(int min_bits) {
        if (bit_left_ < min_bits) refill();
    }

    inline bool read_bit() {
        if (__builtin_expect(bit_left_ < 1, 0)) refill();
        const bool b = (buf_ >> 63) != 0;
        buf_ <<= 1;
        --bit_left_;
        return b;
    }

    inline uint32_t read_bits_fast(int num_bits) {
        if (__builtin_expect(bit_left_ < num_bits, 0)) refill();
        const uint32_t result = static_cast<uint32_t>(buf_ >> (64 - num_bits));
        buf_ <<= num_bits;
        bit_left_ -= num_bits;
        return result;
    }

    inline uint64_t read_bits(int num_bits) {
        if (__builtin_expect(num_bits <= 0, 0)) return 0;
        if (__builtin_expect(num_bits <= 56, 1)) {
            if (bit_left_ < num_bits) refill();
            const uint64_t result = buf_ >> (64 - num_bits);
            buf_ <<= num_bits;
            bit_left_ -= num_bits;
            return result;
        }
        const uint64_t hi = read_bits(32);
        const int lo_bits = num_bits - 32;
        return (hi << lo_bits) | read_bits(lo_bits);
    }

    inline uint32_t peek_bits(int num_bits) {
        if (__builtin_expect(num_bits <= 0, 0)) return 0;
        if (bit_left_ < num_bits) refill();
        return static_cast<uint32_t>(buf_ >> (64 - num_bits));
    }

    inline void skip_bits(int num_bits) {
        buf_ <<= num_bits;
        bit_left_ -= num_bits;
    }

    inline uint32_t read_unary() {
        uint32_t q = 0;
        while (true) {
            if (bit_left_ < 32) refill();
            int avail = bit_left_;
            if (__builtin_expect(ptr_ + 8 > end_, 0)) {
                const int rem = available_bits();
                if (rem <= 0) break;
                if (rem < avail) avail = rem;
            }
            const uint64_t inv = ~buf_;
            const int leading_ones = clz64(inv);
            if (leading_ones < avail) {
                q += static_cast<uint32_t>(leading_ones);
                const int consume = leading_ones + 1;
                buf_ = (consume < 64) ? (buf_ << consume) : 0ULL;
                bit_left_ -= consume;
                break;
            }
            q += static_cast<uint32_t>(avail);
            buf_ = (avail < 64) ? (buf_ << avail) : 0ULL;
            bit_left_ -= avail;
        }
        return q;
    }

    inline uint32_t read_rice_sym(int k) {
        if (bit_left_ < 32) refill();
        if (__builtin_expect(ptr_ + 8 <= end_, 1)) {
            const uint64_t inv = ~buf_;
            const int q = clz64(inv);
            const int total = q + 1 + k;
            if (__builtin_expect(total < bit_left_, 1)) {
                buf_ <<= (q + 1);
                const uint32_t r = k ? static_cast<uint32_t>(buf_ >> (64 - k)) : 0u;
                if (k) buf_ <<= k;
                bit_left_ -= total;
                return (static_cast<uint32_t>(q) << k) | r;
            }
        }
        const uint32_t q = read_unary();
        const uint32_t r = k > 0 ? static_cast<uint32_t>(read_bits(k)) : 0u;
        return (q << k) | r;
    }

    struct RiceLutEntry {
        int8_t  val;
        uint8_t len; 
    };

    struct RiceFastLuts {
        RiceLutEntry t[4][512]; 
        RiceFastLuts() {
            for (int k = 0; k < 4; ++k) {
                for (int b = 0; b < 512; ++b) {
                    int q = 0;
                    for (int bit = 8; bit >= 0; --bit) {
                        if ((b >> bit) & 1) ++q;
                        else break;
                    }
                    const int total = q + 1 + k;
                    if (total <= 9) {
                        const uint32_t rem = k ? static_cast<uint32_t>((b >> (9 - total)) & ((1 << k) - 1)) : 0u;
                        const uint32_t u = (static_cast<uint32_t>(q) << k) | rem;
                        t[k][b] = { static_cast<int8_t>(zigzag_decode(u)), static_cast<uint8_t>(total) };
                    } else {
                        t[k][b] = { 0, 0 };
                    }
                }
            }
        }
    };

    static inline const RiceFastLuts& rice_fast_luts() {
        static const RiceFastLuts luts;
        return luts;
    }

    inline void decode_rice_signed_vec(int32_t* __restrict out, int n, int k) {
        const uint8_t* ptr = ptr_;
        const uint8_t* const end = end_;
        const uint8_t* const safe_end = (end >= ptr + 8) ? (end - 8) : ptr;
        uint64_t buf = buf_;
        int bit_left = bit_left_;

        auto local_refill = [&]() {
            const int consumed = 64 - bit_left;
            ptr += (consumed >> 3);
            const int bit_off = consumed & 7;
            if (__builtin_expect(ptr <= safe_end && ptr + 8 <= end, 1)) {
                uint64_t w;
                std::memcpy(&w, ptr, 8);
                buf = __builtin_bswap64(w) << bit_off;
                bit_left = 64 - bit_off;
            } else {
                ptr_ = ptr; buf_ = buf; bit_left_ = bit_left;
                refill_tail(bit_off);
                ptr = ptr_; buf = buf_; bit_left = bit_left_;
            }
        };

        int j = 0;
        if (k <= 3) {
            const RiceLutEntry* __restrict lut = rice_fast_luts().t[k];
            const int rshift = k ? (64 - k) : 63;
            for (; j + 4 <= n; ) {
                if (bit_left < 36) {
                    const int consumed = 64 - bit_left;
                    const uint8_t* np = ptr + (consumed >> 3);
                    if (__builtin_expect(np > safe_end || np + 8 > end, 0)) break;
                    ptr = np;
                    const int bit_off = consumed & 7;
                    uint64_t w;
                    std::memcpy(&w, ptr, 8);
                    buf = __builtin_bswap64(w) << bit_off;
                    bit_left = 64 - bit_off;
                }
                const RiceLutEntry e0 = lut[buf >> 55];
                if (__builtin_expect(e0.len != 0, 1)) {
                    buf <<= e0.len; bit_left -= e0.len; out[j++] = e0.val;
                    const RiceLutEntry e1 = lut[buf >> 55];
                    if (__builtin_expect(e1.len != 0, 1)) {
                        buf <<= e1.len; bit_left -= e1.len; out[j++] = e1.val;
                        const RiceLutEntry e2 = lut[buf >> 55];
                        if (__builtin_expect(e2.len != 0, 1)) {
                            buf <<= e2.len; bit_left -= e2.len; out[j++] = e2.val;
                            const RiceLutEntry e3 = lut[buf >> 55];
                            if (__builtin_expect(e3.len != 0, 1)) {
                                buf <<= e3.len; bit_left -= e3.len; out[j++] = e3.val;
                                continue;
                            }
                        }
                    }
                }
                if (bit_left < 32) local_refill();
                const int q = clz64(~buf);
                const int total = q + 1 + k;
                if (__builtin_expect(ptr + 8 <= end && total < bit_left, 1)) {
                    const uint32_t r = k ? static_cast<uint32_t>((buf << (q + 1)) >> rshift) : 0u;
                    buf <<= total;
                    bit_left -= total;
                    out[j++] = zigzag_decode((static_cast<uint32_t>(q) << k) | r);
                } else {
                    ptr_ = ptr; buf_ = buf; bit_left_ = bit_left;
                    const uint32_t qv = read_unary();
                    const uint32_t r = k ? static_cast<uint32_t>(read_bits(k)) : 0u;
                    out[j++] = zigzag_decode((qv << k) | r);
                    ptr = ptr_; buf = buf_; bit_left = bit_left_;
                }
            }
            for (; j < n; ++j) {
                if (bit_left < 9) local_refill();
                const RiceLutEntry e = lut[buf >> 55];
                if (__builtin_expect(e.len != 0 && e.len <= bit_left, 1)) {
                    buf <<= e.len;
                    bit_left -= e.len;
                    out[j] = e.val;
                } else {
                    if (bit_left < 32) local_refill();
                    const int q = clz64(~buf);
                    const int total = q + 1 + k;
                    if (__builtin_expect(ptr + 8 <= end && total < bit_left, 1)) {
                        const uint32_t r = k ? static_cast<uint32_t>((buf << (q + 1)) >> rshift) : 0u;
                        buf <<= total;
                        bit_left -= total;
                        out[j] = zigzag_decode((static_cast<uint32_t>(q) << k) | r);
                    } else {
                        ptr_ = ptr; buf_ = buf; bit_left_ = bit_left;
                        const uint32_t qv = read_unary();
                        const uint32_t r = k ? static_cast<uint32_t>(read_bits(k)) : 0u;
                        out[j] = zigzag_decode((qv << k) | r);
                        ptr = ptr_; buf = buf_; bit_left = bit_left_;
                    }
                }
            }
        } else {
            const int rshift = 64 - k;
            const int min_bl = 24 + k;
            for (; j < n; ++j) {
                if (bit_left < min_bl) {
                    const int consumed = 64 - bit_left;
                    const uint8_t* np = ptr + (consumed >> 3);
                    if (__builtin_expect(np > safe_end || np + 8 > end, 0)) break;
                    ptr = np;
                    const int bit_off = consumed & 7;
                    uint64_t w;
                    std::memcpy(&w, ptr, 8);
                    buf = __builtin_bswap64(w) << bit_off;
                    bit_left = 64 - bit_off;
                }
                const int q = clz64(~buf);
                const int total = q + 1 + k;
                if (__builtin_expect(total < bit_left, 1)) {
                    const uint32_t r = static_cast<uint32_t>((buf << (q + 1)) >> rshift);
                    buf <<= total;
                    bit_left -= total;
                    out[j] = zigzag_decode((static_cast<uint32_t>(q) << k) | r);
                } else {
                    ptr_ = ptr; buf_ = buf; bit_left_ = bit_left;
                    const uint32_t qv = read_unary();
                    const uint32_t r = static_cast<uint32_t>(read_bits(k));
                    out[j] = zigzag_decode((qv << k) | r);
                    ptr = ptr_; buf = buf_; bit_left = bit_left_;
                }
            }
            for (; j < n; ++j) {
                if (bit_left < min_bl) local_refill();
                const int q = clz64(~buf);
                const int total = q + 1 + k;
                if (__builtin_expect(ptr + 8 <= end && total < bit_left, 1)) {
                    const uint32_t r = static_cast<uint32_t>((buf << (q + 1)) >> rshift);
                    buf <<= total;
                    bit_left -= total;
                    out[j] = zigzag_decode((static_cast<uint32_t>(q) << k) | r);
                } else {
                    ptr_ = ptr; buf_ = buf; bit_left_ = bit_left;
                    const uint32_t qv = read_unary();
                    const uint32_t r = static_cast<uint32_t>(read_bits(k));
                    out[j] = zigzag_decode((qv << k) | r);
                    ptr = ptr_; buf = buf_; bit_left = bit_left_;
                }
            }
        }

        ptr_ = ptr;
        buf_ = buf;
        bit_left_ = bit_left;
    }

    template <int LUT_BITS, typename Entry>
    inline void decode_huff_lut_vec(const Entry* __restrict lut, int32_t* __restrict out, int n) {
        const uint8_t* ptr = ptr_;
        const uint8_t* const end = end_;
        uint64_t buf = buf_;
        int bit_left = bit_left_;
        constexpr int SHIFT = 64 - LUT_BITS;

        auto local_refill = [&]() {
            const int consumed = 64 - bit_left;
            ptr += (consumed >> 3);
            const int bit_off = consumed & 7;
            if (__builtin_expect(ptr + 8 <= end, 1)) {
                uint64_t w;
                std::memcpy(&w, ptr, 8);
                buf = __builtin_bswap64(w) << bit_off;
                bit_left = 64 - bit_off;
            } else {
                ptr_ = ptr; buf_ = buf; bit_left_ = bit_left;
                refill_tail(bit_off);
                ptr = ptr_; buf = buf_; bit_left = bit_left_;
            }
        };

        int j = 0;
        if constexpr (LUT_BITS <= 5) {
            for (; j + 8 <= n; j += 8) {
                if (bit_left < LUT_BITS * 8) {
                    const int consumed = 64 - bit_left;
                    const uint8_t* next_ptr = ptr + (consumed >> 3);
                    if (__builtin_expect(next_ptr + 8 > end, 0)) break;
                    ptr = next_ptr;
                    const int bit_off = consumed & 7;
                    uint64_t w;
                    std::memcpy(&w, ptr, 8);
                    buf = __builtin_bswap64(w) << bit_off;
                    bit_left = 64 - bit_off;
                }
                const Entry e0 = lut[buf >> SHIFT]; buf <<= e0.length;
                const Entry e1 = lut[buf >> SHIFT]; buf <<= e1.length;
                const Entry e2 = lut[buf >> SHIFT]; buf <<= e2.length;
                const Entry e3 = lut[buf >> SHIFT]; buf <<= e3.length;
                const Entry e4 = lut[buf >> SHIFT]; buf <<= e4.length;
                const Entry e5 = lut[buf >> SHIFT]; buf <<= e5.length;
                const Entry e6 = lut[buf >> SHIFT]; buf <<= e6.length;
                const Entry e7 = lut[buf >> SHIFT]; buf <<= e7.length;
                bit_left -= (e0.length + e1.length + e2.length + e3.length +
                             e4.length + e5.length + e6.length + e7.length);
                out[j]     = e0.symbol; out[j + 1] = e1.symbol;
                out[j + 2] = e2.symbol; out[j + 3] = e3.symbol;
                out[j + 4] = e4.symbol; out[j + 5] = e5.symbol;
                out[j + 6] = e6.symbol; out[j + 7] = e7.symbol;
            }
        } else {
            for (; j + 4 <= n; j += 4) {
                if (bit_left < LUT_BITS * 4) {
                    const int consumed = 64 - bit_left;
                    const uint8_t* next_ptr = ptr + (consumed >> 3);
                    if (__builtin_expect(next_ptr + 8 > end, 0)) break;
                    ptr = next_ptr;
                    const int bit_off = consumed & 7;
                    uint64_t w;
                    std::memcpy(&w, ptr, 8);
                    buf = __builtin_bswap64(w) << bit_off;
                    bit_left = 64 - bit_off;
                }
                const Entry e0 = lut[buf >> SHIFT]; buf <<= e0.length;
                const Entry e1 = lut[buf >> SHIFT]; buf <<= e1.length;
                const Entry e2 = lut[buf >> SHIFT]; buf <<= e2.length;
                const Entry e3 = lut[buf >> SHIFT]; buf <<= e3.length;
                bit_left -= (e0.length + e1.length + e2.length + e3.length);
                out[j]     = e0.symbol;
                out[j + 1] = e1.symbol;
                out[j + 2] = e2.symbol;
                out[j + 3] = e3.symbol;
            }
        }
        for (; j < n; ++j) {
            if (bit_left < LUT_BITS) local_refill();
            const Entry e = lut[buf >> SHIFT];
            buf <<= e.length;
            bit_left -= e.length;
            out[j] = e.symbol;
        }

        ptr_ = ptr;
        buf_ = buf;
        bit_left_ = bit_left;
    }

    template <int LUT_BITS, typename Entry>
    inline bool decode_kidx_lut_vec(const Entry* __restrict lut, uint32_t* __restrict out, size_t n) {
        const uint8_t* ptr = ptr_;
        const uint8_t* const end = end_;
        uint64_t buf = buf_;
        int bit_left = bit_left_;
        constexpr int SHIFT = 64 - LUT_BITS;

        auto local_refill = [&]() {
            const int consumed = 64 - bit_left;
            ptr += (consumed >> 3);
            const int bit_off = consumed & 7;
            if (__builtin_expect(ptr + 8 <= end, 1)) {
                uint64_t w;
                std::memcpy(&w, ptr, 8);
                buf = __builtin_bswap64(w) << bit_off;
                bit_left = 64 - bit_off;
            } else {
                ptr_ = ptr; buf_ = buf; bit_left_ = bit_left;
                refill_tail(bit_off);
                ptr = ptr_; buf = buf_; bit_left = bit_left_;
            }
        };

        for (size_t i = 0; i < n; ++i) {
            if (bit_left < LUT_BITS) local_refill();
            const Entry e = lut[buf >> SHIFT];
            if (__builtin_expect(e.length == 0, 0)) {
                ptr_ = ptr; buf_ = buf; bit_left_ = bit_left;
                return false;
            }
            buf <<= e.length;
            bit_left -= e.length;
            out[i] = static_cast<uint32_t>(static_cast<uint8_t>(e.symbol));
        }
        ptr_ = ptr;
        buf_ = buf;
        bit_left_ = bit_left;
        return true;
    }

    template <int LUT_BITS, typename PairEntry>
    inline void decode_pair_lut_vec(const PairEntry* __restrict lut,
                                    int32_t* __restrict out, int n) {
        constexpr int SHIFT = 64 - LUT_BITS;
        const uint8_t* ptr = ptr_;
        const uint8_t* const end = end_;
        uint64_t buf = buf_;
        int bit_left = bit_left_;

        auto local_refill = [&]() {
            const int consumed = 64 - bit_left;
            ptr += (consumed >> 3);
            const int bit_off = consumed & 7;
            if (__builtin_expect(ptr + 8 <= end, 1)) {
                uint64_t w;
                std::memcpy(&w, ptr, 8);
                buf = __builtin_bswap64(w) << bit_off;
                bit_left = 64 - bit_off;
            } else {
                ptr_ = ptr;
                refill_tail(bit_off);
                ptr = ptr_;
                buf = buf_;
                bit_left = bit_left_;
            }
        };

        int j = 0;
        if constexpr (LUT_BITS * 4 <= 56) {
            for (; j + 8 <= n; j += 8) {
                if (bit_left < LUT_BITS * 4) {
                    const int consumed = 64 - bit_left;
                    const uint8_t* np = ptr + (consumed >> 3);
                    if (__builtin_expect(np + 8 > end, 0)) break;
                    ptr = np;
                    const int bit_off = consumed & 7;
                    uint64_t w;
                    std::memcpy(&w, ptr, 8);
                    buf = __builtin_bswap64(w) << bit_off;
                    bit_left = 64 - bit_off;
                }
                const PairEntry e0 = lut[buf >> SHIFT]; buf <<= e0.len;
                const PairEntry e1 = lut[buf >> SHIFT]; buf <<= e1.len;
                const PairEntry e2 = lut[buf >> SHIFT]; buf <<= e2.len;
                const PairEntry e3 = lut[buf >> SHIFT]; buf <<= e3.len;
                bit_left -= (e0.len + e1.len + e2.len + e3.len);
                out[j]     = e0.v0; out[j + 1] = e0.v1;
                out[j + 2] = e1.v0; out[j + 3] = e1.v1;
                out[j + 4] = e2.v0; out[j + 5] = e2.v1;
                out[j + 6] = e3.v0; out[j + 7] = e3.v1;
            }
        }
        for (; j < n; j += 2) {
            if (bit_left < LUT_BITS) local_refill();
            const PairEntry e = lut[buf >> SHIFT];
            buf <<= e.len;
            bit_left -= e.len;
            out[j] = e.v0;
            if (j + 1 < n) out[j + 1] = e.v1;
        }

        ptr_ = ptr;
        buf_ = buf;
        bit_left_ = bit_left;
    }

    template <int LUT_BITS, typename Entry>
    inline void decode_quad_flat_vec(const Entry* __restrict lut,
                                     const int8_t (* __restrict vals)[4],
                                     int32_t* __restrict out, int n) {
        constexpr int SHIFT = 64 - LUT_BITS;
        const uint8_t* ptr = ptr_;
        const uint8_t* const end = end_;
        uint64_t buf = buf_;
        int bit_left = bit_left_;

        auto local_refill = [&]() {
            const int consumed = 64 - bit_left;
            ptr += (consumed >> 3);
            const int bit_off = consumed & 7;
            if (__builtin_expect(ptr + 8 <= end, 1)) {
                uint64_t w;
                std::memcpy(&w, ptr, 8);
                buf = __builtin_bswap64(w) << bit_off;
                bit_left = 64 - bit_off;
            } else {
                ptr_ = ptr;
                refill_tail(bit_off);
                ptr = ptr_;
                buf = buf_;
                bit_left = bit_left_;
            }
        };

        auto store4 = [](int32_t* dst, const int8_t* v) {
#if defined(__SSE4_1__) || defined(__AVX2__)
            uint32_t packed;
            std::memcpy(&packed, v, 4);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm_cvtepi8_epi32(_mm_cvtsi32_si128(static_cast<int>(packed))));
#else
            dst[0] = v[0]; dst[1] = v[1]; dst[2] = v[2]; dst[3] = v[3];
#endif
        };

        int j = 0;
        if constexpr (LUT_BITS * 4 <= 56) {
            for (; j + 16 <= n; j += 16) {
                if (bit_left < LUT_BITS * 4) {
                    const int consumed = 64 - bit_left;
                    const uint8_t* np = ptr + (consumed >> 3);
                    if (__builtin_expect(np + 8 > end, 0)) break;
                    ptr = np;
                    const int bit_off = consumed & 7;
                    uint64_t w;
                    std::memcpy(&w, ptr, 8);
                    buf = __builtin_bswap64(w) << bit_off;
                    bit_left = 64 - bit_off;
                }
                const Entry e0 = lut[buf >> SHIFT]; buf <<= e0.length;
                const Entry e1 = lut[buf >> SHIFT]; buf <<= e1.length;
                const Entry e2 = lut[buf >> SHIFT]; buf <<= e2.length;
                const Entry e3 = lut[buf >> SHIFT]; buf <<= e3.length;
                bit_left -= (e0.length + e1.length + e2.length + e3.length);
                store4(out + j,      vals[e0.symbol]);
                store4(out + j + 4,  vals[e1.symbol]);
                store4(out + j + 8,  vals[e2.symbol]);
                store4(out + j + 12, vals[e3.symbol]);
            }
        }
        for (; j < n; j += 4) {
            if (bit_left < LUT_BITS) local_refill();
            const Entry e = lut[buf >> SHIFT];
            buf <<= e.length;
            bit_left -= e.length;
            const int8_t* v = vals[e.symbol];
            if (__builtin_expect(j + 4 <= n, 1)) {
                store4(out + j, v);
            } else {
                for (int k = 0; k < 4 && j + k < n; ++k) out[j + k] = v[k];
            }
        }

        ptr_ = ptr;
        buf_ = buf;
        bit_left_ = bit_left;
    }

    inline int available_bits() const {
        const ptrdiff_t bytes_left = end_ - ptr_;
        const ptrdiff_t bits = (bytes_left << 3) - (64 - bit_left_);
        return bits > 0 ? static_cast<int>(bits) : 0;
    }
};

inline std::vector<uint32_t> rice_decode(BitReaderMSB& reader, int count, int k) {
    std::vector<uint32_t> out(count);
    for (int i = 0; i < count; ++i)
        out[i] = reader.read_rice_sym(k);
    return out;
}

inline void apply_inverse_lpc_order1(const std::vector<int32_t>& residual, std::vector<int32_t>& out) {
    size_t n = residual.size();
    out.resize(n);
    if (n == 0) return;
    out[0] = residual[0];
    for (size_t i = 1; i < n; ++i) out[i] = residual[i] + out[i - 1];
}

inline void apply_inverse_lpc_order2(const std::vector<int32_t>& residual, std::vector<int32_t>& out) {
    size_t n = residual.size();
    out.resize(n);
    if (n >= 1) out[0] = residual[0];
    if (n >= 2) out[1] = residual[1] + 2 * out[0];
    for (size_t i = 2; i < n; ++i) out[i] = residual[i] + 2 * out[i - 1] - out[i - 2];
}

inline void apply_inverse_lpc_order3(const std::vector<int32_t>& residual, std::vector<int32_t>& out) {
    size_t n = residual.size();
    out.resize(n);
    if (n >= 1) out[0] = residual[0];
    if (n >= 2) out[1] = residual[1] + 3 * out[0];
    if (n >= 3) out[2] = residual[2] + 3 * out[1] - 3 * out[0];
    for (size_t i = 3; i < n; ++i) out[i] = residual[i] + 3 * out[i - 1] - 3 * out[i - 2] + out[i - 3];
}

inline void apply_inverse_lpc(const std::vector<int32_t>& residual, int order, std::vector<int32_t>& out) {
    switch (order) {
        case 1: apply_inverse_lpc_order1(residual, out); break;
        case 2: apply_inverse_lpc_order2(residual, out); break;
        case 3: apply_inverse_lpc_order3(residual, out); break;
        default: out = residual; break;
    }
}

inline uint32_t zigzag_encode(int32_t n) {
    return (static_cast<uint32_t>(n) << 1) ^ static_cast<uint32_t>(n >> 31);
}

inline int compute_optimal_rice_k(const std::vector<uint32_t>& vals, int max_k = 7) {
    int    best_k    = 0;
    size_t best_bits = SIZE_MAX;
    for (int k = 0; k <= max_k; ++k) {
        size_t total = 0;
        for (uint32_t v : vals)
            total += (v >> k) + 1 + k;
        if (total < best_bits) {
            best_bits = total;
            best_k    = k;
        }
    }
    return best_k;
}

#endif // ENTROPY_DECODER_H
