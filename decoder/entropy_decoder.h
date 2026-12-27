#ifndef ENTROPY_DECODER_H
#define ENTROPY_DECODER_H

#include <vector>
#include <cstdint>
#include <cstring>
#include <cstddef>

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
                buf_ <<= consume;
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
            if (__builtin_expect(total <= bit_left_, 1)) {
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

        if (k == 0) {
            for (int j = 0; j < n; ++j) {
                if (bit_left < 32) local_refill();
                if (__builtin_expect(ptr + 8 <= end, 1)) {
                    const uint64_t inv = ~buf;
                    const int q = clz64(inv);
                    if (__builtin_expect(q + 1 <= bit_left, 1)) {
                        buf <<= (q + 1);
                        bit_left -= (q + 1);
                        out[j] = zigzag_decode(static_cast<uint32_t>(q));
                        continue;
                    }
                }
                ptr_ = ptr; buf_ = buf; bit_left_ = bit_left;
                out[j] = zigzag_decode(read_unary());
                ptr = ptr_; buf = buf_; bit_left = bit_left_;
            }
        } else {
            const int rshift = 64 - k;
            for (int j = 0; j < n; ++j) {
                if (bit_left < 32) local_refill();
                if (__builtin_expect(ptr + 8 <= end, 1)) {
                    const uint64_t inv = ~buf;
                    const int q = clz64(inv);
                    const int total = q + 1 + k;
                    if (__builtin_expect(total <= bit_left, 1)) {
                        buf <<= (q + 1);
                        const uint32_t r = static_cast<uint32_t>(buf >> rshift);
                        buf <<= k;
                        bit_left -= total;
                        out[j] = zigzag_decode((static_cast<uint32_t>(q) << k) | r);
                        continue;
                    }
                }
                ptr_ = ptr; buf_ = buf; bit_left_ = bit_left;
                const uint32_t q = read_unary();
                const uint32_t r = static_cast<uint32_t>(read_bits(k));
                out[j] = zigzag_decode((q << k) | r);
                ptr = ptr_; buf = buf_; bit_left = bit_left_;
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
                const int consumed = 64 - bit_left;
                const uint8_t* next_ptr = ptr + (consumed >> 3);
                if (__builtin_expect(next_ptr + 8 > end, 0)) break;
                ptr = next_ptr;
                const int bit_off = consumed & 7;
                uint64_t w;
                std::memcpy(&w, ptr, 8);
                buf = __builtin_bswap64(w) << bit_off;
                bit_left = 64 - bit_off;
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
                const int consumed = 64 - bit_left;
                const uint8_t* next_ptr = ptr + (consumed >> 3);
                if (__builtin_expect(next_ptr + 8 > end, 0)) break;
                ptr = next_ptr;
                const int bit_off = consumed & 7;
                uint64_t w;
                std::memcpy(&w, ptr, 8);
                buf = __builtin_bswap64(w) << bit_off;
                bit_left = 64 - bit_off;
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
