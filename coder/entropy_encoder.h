#ifndef ENTROPY_ENCODER_H
#define ENTROPY_ENCODER_H

#include <vector>
#include <cstdint>
#include <climits>
#include <cstring>
#include <algorithm>

inline uint32_t zigzag_encode(int32_t n) {
    return (static_cast<uint32_t>(n) << 1) ^ static_cast<uint32_t>(n >> 31);
}

inline std::vector<int32_t> apply_lpc(const std::vector<int32_t>& data, int order) {
    if (order == 0) return data;
    size_t n = data.size();
    std::vector<int32_t> residual(n);
    if (order == 1) {
        residual[0] = data[0];
        for (size_t i = 1; i < n; ++i)
            residual[i] = data[i] - data[i-1];
    } else if (order == 2) {
        if (n >= 1) residual[0] = data[0];
        if (n >= 2) residual[1] = data[1] - 2*data[0];
        for (size_t i = 2; i < n; ++i)
            residual[i] = data[i] - (2*data[i-1] - data[i-2]);
    } else if (order == 3) {
        if (n >= 1) residual[0] = data[0];
        if (n >= 2) residual[1] = data[1] - 3*data[0];
        if (n >= 3) residual[2] = data[2] - (3*data[1] - 3*data[0]);
        for (size_t i = 3; i < n; ++i)
            residual[i] = data[i] - (3*data[i-1] - 3*data[i-2] + data[i-3]);
    }
    return residual;
}

inline std::pair<int, int> rice_optimal_k_and_cost(const std::vector<uint32_t>& data) {
    if (data.empty()) return {0, 0};
    int costs[16] = {};
    for (uint32_t x : data) {
        for (int k = 0; k <= 15; ++k)
            costs[k] += static_cast<int>(x >> k);
    }
    const int n = static_cast<int>(data.size());
    int best_k = 0;
    int best_bits = INT_MAX;
    for (int k = 0; k <= 15; ++k) {
        int bits = costs[k] + n * (1 + k);
        if (bits < best_bits) {
            best_bits = bits;
            best_k = k;
        }
    }
    return {best_k, best_bits};
}

inline int estimate_order_bits(const std::vector<int32_t>& data, int order) {
    if (data.empty()) return 0;
    std::vector<int32_t> residual = apply_lpc(data, order);
    std::vector<uint32_t> uvals(residual.size());
    for (size_t i = 0; i < residual.size(); ++i)
        uvals[i] = zigzag_encode(residual[i]);
    auto [k, bits] = rice_optimal_k_and_cost(uvals);
    return bits + 2 + 4;
}

inline int select_best_order(const std::vector<int32_t>& data, int band_idx) {
    int max_order = (band_idx < 4) ? 3 : 1;
    int best_order = 0;
    int best_bits = INT_MAX;
    size_t n = data.size();
    for (int order = 0; order <= max_order; ++order) {
        if (order > (int)n) continue;
        int bits = estimate_order_bits(data, order);
        if (bits < best_bits) {
            best_bits = bits;
            best_order = order;
        }
    }
    return best_order;
}

class BitWriterMSB {
private:
    std::vector<uint8_t> data_;
    size_t byte_len_ = 0;
    uint64_t buffer_ = 0;
    int bit_count_ = 0;

    inline void grow_for(size_t extra) {
        const size_t need = byte_len_ + extra;
        if (need > data_.size()) {
            size_t new_cap = data_.size() ? data_.size() * 2 : 4096;
            while (new_cap < need) new_cap *= 2;
            data_.resize(new_cap);
        }
    }

    inline void emit_be64(uint64_t word) {
        if (__builtin_expect(byte_len_ + 8 > data_.size(), 0))
            grow_for(8);
        const uint64_t be = __builtin_bswap64(word);
        std::memcpy(data_.data() + byte_len_, &be, 8);
        byte_len_ += 8;
    }

public:
    BitWriterMSB() = default;

    explicit BitWriterMSB(size_t initial_bytes) {
        data_.resize(initial_bytes);
    }

    inline void reset(size_t reserve_bytes = 0) {
        if (reserve_bytes > data_.size())
            data_.resize(reserve_bytes);
        byte_len_ = 0;
        buffer_ = 0;
        bit_count_ = 0;
    }

    inline void ensure_extra_bytes(size_t extra) {
        if (__builtin_expect(byte_len_ + extra > data_.size(), 0))
            grow_for(extra);
    }

    inline void write_bit(bool bit) {
        buffer_ = (buffer_ << 1) | (bit ? 1ULL : 0ULL);
        if (++bit_count_ == 64) {
            emit_be64(buffer_);
            buffer_ = 0;
            bit_count_ = 0;
        }
    }

    inline void write_bits_masked(uint64_t value, int num_bits) {
        const int new_count = bit_count_ + num_bits;
        if (new_count < 64) {
            buffer_ = (buffer_ << num_bits) | value;
            bit_count_ = new_count;
        } else {
            const int space = 64 - bit_count_;
            const int rem = num_bits - space;
            emit_be64((buffer_ << space) | (value >> rem));
            buffer_ = rem ? (value & ((1ULL << rem) - 1ULL)) : 0ULL;
            bit_count_ = rem;
        }
    }

    inline void write_ones(uint32_t count) {
        while (count >= 56) {
            write_bits_masked((1ULL << 56) - 1ULL, 56);
            count -= 56;
        }
        if (count > 0)
            write_bits_masked((1ULL << count) - 1ULL, static_cast<int>(count));
    }

    inline void write_rice_sym(uint32_t x, int k) {
        const uint32_t q = x >> k;
        const int len = static_cast<int>(q) + 1 + k;
        if (__builtin_expect(len <= 56, 1)) {
            const uint32_t rmask = k ? ((1u << k) - 1u) : 0u;
            const uint64_t code = (((1ULL << q) - 1ULL) << (k + 1)) | (x & rmask);
            write_bits_masked(code, len);
        } else {
            write_ones(q);
            const uint32_t rmask = k ? ((1u << k) - 1u) : 0u;
            write_bits_masked(x & rmask, k + 1);
        }
    }

    inline void write_bits(uint64_t value, int num_bits) {
        if (__builtin_expect(num_bits <= 0, 0)) return;
        if (__builtin_expect(num_bits <= 56, 1)) {
            const uint64_t masked = value & ((1ULL << num_bits) - 1ULL);
            write_bits_masked(masked, num_bits);
            return;
        }
        while (num_bits > 0) {
            int space = 64 - bit_count_;
            int to_write = (num_bits < space) ? num_bits : space;

            int shift = num_bits - to_write;
            uint64_t mask = (to_write == 64) ? ~0ULL : ((1ULL << to_write) - 1ULL);
            uint64_t chunk = (shift >= 64) ? 0ULL : ((value >> shift) & mask);

            buffer_ = (to_write == 64) ? chunk : ((buffer_ << to_write) | chunk);
            bit_count_ += to_write;

            if (bit_count_ == 64) {
                emit_be64(buffer_);
                buffer_ = 0;
                bit_count_ = 0;
            }

            num_bits -= to_write;
        }
    }

    void flush64() {
        if (bit_count_ >= 64) {
            emit_be64(buffer_);
            buffer_ = 0;
            bit_count_ = 0;
        }
    }

    void flush() {
        if (bit_count_ > 0) {
            ensure_extra_bytes(8);
            const uint64_t shifted = buffer_ << (64 - bit_count_);
            const uint64_t be = __builtin_bswap64(shifted);
            const size_t nbytes = static_cast<size_t>((bit_count_ + 7) >> 3);
            std::memcpy(data_.data() + byte_len_, &be, nbytes);
            byte_len_ += nbytes;
            buffer_ = 0;
            bit_count_ = 0;
        }
        data_.resize(byte_len_);
    }

    inline void flush_no_shrink() {
        if (bit_count_ > 0) {
            ensure_extra_bytes(8);
            const uint64_t shifted = buffer_ << (64 - bit_count_);
            const uint64_t be = __builtin_bswap64(shifted);
            const size_t nbytes = static_cast<size_t>((bit_count_ + 7) >> 3);
            std::memcpy(data_.data() + byte_len_, &be, nbytes);
            byte_len_ += nbytes;
            buffer_ = 0;
            bit_count_ = 0;
        }
    }

    struct State {
        uint8_t* ptr;
        uint8_t* end;
        uint64_t buf;
        int bits;
    };

    inline State begin_fast(size_t reserve_extra_bytes) {
        ensure_extra_bytes(reserve_extra_bytes + 24);
        return State{data_.data() + byte_len_, data_.data() + data_.size() - 16, buffer_, bit_count_};
    }

    inline void end_fast(const State& st) {
        byte_len_ = static_cast<size_t>(st.ptr - data_.data());
        buffer_ = st.buf;
        bit_count_ = st.bits;
    }

    static inline void fast_put(State& st, uint64_t code, int len) {
        const int nc = st.bits + len;
        if (__builtin_expect(nc < 64, 1)) {
            st.buf = (st.buf << len) | code;
            st.bits = nc;
        } else {
            const int sp = 64 - st.bits;
            const int rem = len - sp;
            const uint64_t be = __builtin_bswap64((st.buf << sp) | (code >> rem));
            std::memcpy(st.ptr, &be, 8);
            st.ptr += 8;
            st.buf = rem ? (code & ((1ULL << rem) - 1ULL)) : 0ULL;
            st.bits = rem;
        }
    }

    const std::vector<uint8_t>& data() const { return data_; }
    const uint8_t* bytes() const { return data_.data(); }
    size_t byte_size() const { return byte_len_; }
    size_t size() const { return byte_len_ * 8 + bit_count_; }
};

template <int K>
static inline void rice_encode_signed_k(BitWriterMSB& writer, const int32_t* __restrict data, size_t n) {
    constexpr uint32_t RMASK = (K > 0) ? ((1u << K) - 1u) : 0u;
    constexpr int KP1 = K + 1;
    auto st = writer.begin_fast(n * 8);
    size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        const uint32_t x0 = zigzag_encode(data[i]);
        const uint32_t x1 = zigzag_encode(data[i + 1]);
        const uint32_t q0 = (K > 0) ? (x0 >> K) : x0;
        const uint32_t q1 = (K > 0) ? (x1 >> K) : x1;
        const int l0 = static_cast<int>(q0) + KP1;
        const int l1 = static_cast<int>(q1) + KP1;
        if (__builtin_expect(l0 + l1 <= 56, 1)) {
            const uint64_t c0 = (((1ULL << q0) - 1ULL) << KP1) | (K > 0 ? (x0 & RMASK) : 0ULL);
            const uint64_t c1 = (((1ULL << q1) - 1ULL) << KP1) | (K > 0 ? (x1 & RMASK) : 0ULL);
            BitWriterMSB::fast_put(st, (c0 << l1) | c1, l0 + l1);
        } else {
            writer.end_fast(st);
            writer.write_rice_sym(x0, K);
            writer.write_rice_sym(x1, K);
            st = writer.begin_fast((n - i) * 8);
        }
    }
    if (i < n) {
        const uint32_t x = zigzag_encode(data[i]);
        const uint32_t q = (K > 0) ? (x >> K) : x;
        const int len = static_cast<int>(q) + KP1;
        if (__builtin_expect(len <= 56, 1)) {
            const uint64_t code = (((1ULL << q) - 1ULL) << KP1) | (K > 0 ? (x & RMASK) : 0ULL);
            BitWriterMSB::fast_put(st, code, len);
        } else {
            writer.end_fast(st);
            writer.write_rice_sym(x, K);
            return;
        }
    }
    writer.end_fast(st);
}

inline void rice_encode_signed(BitWriterMSB& writer, const int32_t* __restrict data, size_t n, int k) {
    if (n == 0) return;
    switch (k) {
        case 0: rice_encode_signed_k<0>(writer, data, n); return;
        case 1: rice_encode_signed_k<1>(writer, data, n); return;
        case 2: rice_encode_signed_k<2>(writer, data, n); return;
        case 3: rice_encode_signed_k<3>(writer, data, n); return;
        case 4: rice_encode_signed_k<4>(writer, data, n); return;
        default: break;
    }
    const uint32_t rmask = (1u << k) - 1u;
    const int kp1 = k + 1;
    auto st = writer.begin_fast(n * 8);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t x = zigzag_encode(data[i]);
        const uint32_t q = x >> k;
        const int len = static_cast<int>(q) + kp1;
        if (__builtin_expect(len <= 56, 1)) {
            const uint64_t code = (((1ULL << q) - 1ULL) << kp1) | (x & rmask);
            BitWriterMSB::fast_put(st, code, len);
        } else {
            writer.end_fast(st);
            writer.write_rice_sym(x, k);
            st = writer.begin_fast((n - i) * 8);
        }
    }
    writer.end_fast(st);
}

inline void rice_encode(BitWriterMSB& writer, const std::vector<uint32_t>& data, int k) {
    const size_t n = data.size();
    if (n == 0) return;
    if (k == 0) {
        auto st = writer.begin_fast(n * 8);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t x = data[i];
            if (__builtin_expect(x <= 55u && st.ptr < st.end, 1)) {
                const uint64_t code = ((1ULL << x) - 1ULL) << 1;
                BitWriterMSB::fast_put(st, code, static_cast<int>(x) + 1);
            } else {
                writer.end_fast(st);
                writer.write_rice_sym(x, 0);
                st = writer.begin_fast((n - i) * 8);
            }
        }
        writer.end_fast(st);
    } else {
        const uint32_t rmask = (1u << k) - 1u;
        const int kp1 = k + 1;
        auto st = writer.begin_fast(n * 8);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t x = data[i];
            const uint32_t q = x >> k;
            const int len = static_cast<int>(q) + kp1;
            if (__builtin_expect(len <= 56 && st.ptr < st.end, 1)) {
                const uint64_t code = (((1ULL << q) - 1ULL) << kp1) | (x & rmask);
                BitWriterMSB::fast_put(st, code, len);
            } else {
                writer.end_fast(st);
                writer.write_rice_sym(x, k);
                st = writer.begin_fast((n - i) * 8);
            }
        }
        writer.end_fast(st);
    }
}

inline int select_best_order(const std::vector<int32_t>& data) {
    return select_best_order(data, 0);
}

inline int rice_optimal_k(const std::vector<uint32_t>& data) {
    return rice_optimal_k_and_cost(data).first;
}

#endif // ENTROPY_ENCODER_H
