#ifndef WAVELET_H
#define WAVELET_H

#include <vector>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <cstdint>

class DD64out {
protected:
    mutable std::vector<float> scratch_ext;
    mutable std::vector<float> scratch_even;
    mutable std::vector<float> tmp;

    void reconstruct_block(const float* __restrict source,
                           float* __restrict destination,
                           size_t N) const {
        if (N < 2) return;

        const size_t even_len = (N + 1) >> 1;
        const size_t odd_len  = N >> 1;

        const size_t scratch_size = even_len + 16;
        if (scratch_ext.size() < scratch_size)
            scratch_ext.resize(scratch_size);
        if (scratch_even.size() < scratch_size)
            scratch_even.resize(scratch_size);

        float* __restrict pd = scratch_ext.data() + 3;
        float* __restrict even = scratch_even.data() + 8;
        const float* __restrict odd = source + even_len;

        std::memcpy(pd, odd, odd_len * sizeof(float));

        if (odd_len >= 3) {
            pd[-1] = odd[0];
            pd[-2] = odd[1];
            pd[-3] = odd[2];
            pd[odd_len]     = odd[odd_len - 1];
            pd[odd_len + 1] = odd[odd_len - 2];
            pd[odd_len + 2] = odd[odd_len - 3];
        } else {
            for (size_t i = 1; i <= 3; ++i) {
                const size_t source = std::min(i - 1, odd_len - 1);
                pd[-static_cast<ptrdiff_t>(i)] = odd[source];
                pd[odd_len + i - 1] = odd[odd_len - 1 - source];
            }
        }

        constexpr float INV64 = 1.0f / 64.0f;

        for (size_t i = 0; i < even_len; ++i) {
            float* __restrict p = pd + i;

            float upd =
                ((p[-3] + p[2])
                 - 6.0f  * (p[-2] + p[1])
                 + 21.0f * (p[-1] + p[0])) * INV64;

            even[i] = source[i] - upd;
        }

        float* __restrict pe = even;
        if (even_len >= 8) {
            pe[-1] = pe[0];
            pe[-2] = pe[1];
            pe[-3] = pe[2];
            pe[-4] = pe[3];
            pe[-5] = pe[4];
            pe[-6] = pe[5];
            pe[-7] = pe[6];
            pe[-8] = pe[7];
            pe[even_len]     = pe[even_len - 1];
            pe[even_len + 1] = pe[even_len - 2];
            pe[even_len + 2] = pe[even_len - 3];
            pe[even_len + 3] = pe[even_len - 4];
            pe[even_len + 4] = pe[even_len - 5];
            pe[even_len + 5] = pe[even_len - 6];
            pe[even_len + 6] = pe[even_len - 7];
            pe[even_len + 7] = pe[even_len - 8];
        } else {
            for (size_t i = 1; i <= 8; ++i) {
                const size_t source = std::min(i - 1, even_len - 1);
                pe[-static_cast<ptrdiff_t>(i)] = pe[source];
                pe[even_len + i - 1] = pe[even_len - 1 - source];
            }
        }

        constexpr float C0 = -0.0000063926f;
        constexpr float C1 =  0.0001106411f;
        constexpr float C2 = -0.0009153038f;
        constexpr float C3 =  0.0048477203f;
        constexpr float C4 = -0.0186983496f;
        constexpr float C5 =  0.0575909168f;
        constexpr float C6 = -0.1599747688f;
        constexpr float C7 =  0.6170455217f;

        for (size_t i = 0; i < odd_len; ++i) {
            float* __restrict p = pe + i;

            float pred =
                C0 * (p[-7] + p[8]) +
                C1 * (p[-6] + p[7]) +
                C2 * (p[-5] + p[6]) +
                C3 * (p[-4] + p[5]) +
                C4 * (p[-3] + p[4]) +
                C5 * (p[-2] + p[3]) +
                C6 * (p[-1] + p[2]) +
                C7 * (p[0]  + p[1]);

            destination[(i << 1) + 1] = odd[i] + pred;
        }

        for (size_t i = 0; i < even_len; ++i)
            destination[i << 1] = pe[i];
    }

    void reconstruct_tree(float* __restrict data,
                          size_t N,
                          std::vector<size_t> band_sizes,
                          int level) const {
        if (N == 0 || level == 0)
            return;

        if (tmp.size() < N)
            tmp.resize(N);

        float* source = data;
        float* destination = tmp.data();
        std::vector<size_t> parent_sizes;
        parent_sizes.reserve(band_sizes.size() / 2);

        for (int L = level; L > 0; --L) {
            size_t source_offset = 0;
            size_t destination_offset = 0;
            parent_sizes.clear();

            for (size_t i = 0; i < band_sizes.size(); i += 2) {
                const size_t even_len = band_sizes[i];
                const size_t odd_len = band_sizes[i + 1];
                const size_t block_size = even_len + odd_len;
                if (even_len != ((block_size + 1) >> 1) ||
                    odd_len != (block_size >> 1))
                    throw std::invalid_argument("Invalid WPT band shapes");

                if (block_size == 1) {
                    destination[destination_offset] = source[source_offset];
                } else if (block_size > 1) {
                    reconstruct_block(
                        source + source_offset,
                        destination + destination_offset,
                        block_size);
                }

                source_offset += block_size;
                destination_offset += block_size;
                parent_sizes.push_back(block_size);
            }

            band_sizes.swap(parent_sizes);
            std::swap(source, destination);
        }

        if (band_sizes.size() != 1 || band_sizes[0] != N)
            throw std::invalid_argument("Invalid WPT band shapes");
        if (source != data)
            std::memcpy(data, source, N * sizeof(float));
    }

public:

    std::vector<float> wpt_reconstruct_flat(
        std::vector<float>& data,
        int level)
    {
        if (level < 0 || level >= 31)
            throw std::invalid_argument("Invalid WPT level");

        std::vector<size_t> band_sizes{data.size()};
        for (int L = 0; L < level; ++L) {
            std::vector<size_t> next_sizes;
            next_sizes.reserve(band_sizes.size() * 2);
            for (size_t size : band_sizes) {
                next_sizes.push_back((size + 1) >> 1);
                next_sizes.push_back(size >> 1);
            }
            band_sizes.swap(next_sizes);
        }
        reconstruct_tree(data.data(), data.size(), std::move(band_sizes), level);
        return std::move(data);
    }
};


class PWPT : public DD64out {
private:

    static inline int gray_code(int i) {
        return i ^ (i >> 1);
    }

    static std::vector<size_t> natural_band_shapes(
        const std::vector<std::vector<float>>& subbands,
        int levels)
    {
        std::vector<size_t> shapes(subbands.size());
        for (size_t i = 0; i < subbands.size(); ++i)
            shapes[i] = subbands[i].size();

        if (levels > 1) {
            std::vector<size_t> natural(shapes.size());
            for (size_t i = 0; i < shapes.size(); ++i)
                natural[static_cast<size_t>(gray_code(static_cast<int>(i)))] =
                    shapes[i];
            shapes.swap(natural);
        }
        return shapes;
    }

public:

    std::vector<float> iwpt(
        std::vector<std::vector<float>>& subbands,
        float sr,
        int levels,
        float target_kbps,
        float channels)
    {
        std::vector<float> data;
        iwpt_into(subbands, sr, levels, target_kbps, channels, data);
        return data;
    }

    void iwpt_into(
        std::vector<std::vector<float>>& subbands,
        float sr,
        int levels,
        float target_kbps,
        float channels,
        std::vector<float>& data)
    {
        if (levels < 0 || levels >= 31)
            throw std::invalid_argument("Invalid WPT level");
        const int total_bands = 1 << levels;

        if (subbands.empty()) {
            data.clear();
            return;
        }
        if (subbands.size() != static_cast<size_t>(total_bands))
            throw std::invalid_argument("WPT band count does not match level");

        const std::vector<size_t> band_sizes =
            natural_band_shapes(subbands, levels);
        std::vector<size_t> band_offsets(band_sizes.size() + 1, 0);
        for (size_t i = 0; i < band_sizes.size(); ++i)
            band_offsets[i + 1] = band_offsets[i] + band_sizes[i];
        const size_t N = band_offsets.back();
        if (N == 0) {
            data.clear();
            return;
        }

        float attenuation = 1.0f;

        int atten_start = total_bands;

        if (sr >= 44100.0f) {
            atten_start = total_bands * 3 / 4;

            attenuation = 8.0f;

            const float bitrate_per_channel =
                target_kbps / channels;

            if (bitrate_per_channel >= 32.0f && bitrate_per_channel < 64.0f) {
                attenuation *= 8.0f;
            }
        }

        data.resize(N);

        float* __restrict dst = data.data();

        for (int i = 0; i < total_bands; ++i) {
            const size_t natural_band =
                levels > 1 ? static_cast<size_t>(gray_code(i))
                           : static_cast<size_t>(i);
            const size_t dst_offset = band_offsets[natural_band];
            const size_t band_size = subbands[i].size();
            if (band_size == 0)
                continue;

            const float* __restrict src = subbands[i].data();
            float* __restrict out = dst + dst_offset;
            if (i >= atten_start && attenuation != 1.0f) {
                for (size_t j = 0; j < band_size; ++j)
                    out[j] = src[j] * attenuation;
            } else {
                std::memcpy(out, src, band_size * sizeof(float));
            }
        }

        reconstruct_tree(dst, N, band_sizes, levels);
    }
};

#endif // WAVELET_H