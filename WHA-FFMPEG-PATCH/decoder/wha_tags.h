#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace wha_tags {

static constexpr char MAGIC[8] = { 'W', 'H', 'A', 'T', 'a', 'g', 's', '\0' };
static constexpr uint8_t FLAG_HAS_METADATA = 0x40;
static constexpr uint32_t MAX_TAGS_SIZE = 64u * 1024u * 1024u;

struct Picture {
    uint32_t type = 0;
    std::string mime;
    std::string description;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 0;
    uint32_t colors = 0;
    std::vector<uint8_t> data;
};

struct Metadata {
    std::string vendor;
    std::vector<std::pair<std::string, std::string>> tags;
    std::vector<Picture> pictures;
};

inline uint32_t rd_le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

inline uint32_t rd_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24)
         | (static_cast<uint32_t>(p[1]) << 16)
         | (static_cast<uint32_t>(p[2]) << 8)
         |  static_cast<uint32_t>(p[3]);
}

inline bool iequals_ascii(const std::string& a, const char* b) {
    size_t n = std::strlen(b);
    if (a.size() != n) return false;
    for (size_t i = 0; i < n; ++i) {
        unsigned char ca = static_cast<unsigned char>(a[i]);
        unsigned char cb = static_cast<unsigned char>(b[i]);
        if (ca >= 'a' && ca <= 'z') ca = static_cast<unsigned char>(ca - 'a' + 'A');
        if (cb >= 'a' && cb <= 'z') cb = static_cast<unsigned char>(cb - 'a' + 'A');
        if (ca != cb) return false;
    }
    return true;
}

inline std::vector<uint8_t> base64_decode(const char* src, size_t len) {
    static const int8_t DEC[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::vector<uint8_t> out;
    out.reserve((len * 3) / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < len; ++i) {
        int8_t d = DEC[static_cast<unsigned char>(src[i])];
        if (d == -2) break;
        if (d < 0) continue;
        acc = (acc << 6) | static_cast<uint32_t>(d);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFF));
        }
    }
    return out;
}

inline bool parse_flac_picture(const std::vector<uint8_t>& raw, Picture& pic) {
    size_t pos = 0;
    const size_t n = raw.size();
    if (n < 32) return false;
    pic.type = rd_be32(raw.data() + pos); pos += 4;
    uint32_t mime_len = rd_be32(raw.data() + pos); pos += 4;
    if (mime_len > n - pos || n - pos - mime_len < 24) return false;
    pic.mime.assign(reinterpret_cast<const char*>(raw.data() + pos), mime_len);
    pos += mime_len;
    uint32_t desc_len = rd_be32(raw.data() + pos); pos += 4;
    if (desc_len > n - pos || n - pos - desc_len < 20) return false;
    pic.description.assign(reinterpret_cast<const char*>(raw.data() + pos), desc_len);
    pos += desc_len;
    pic.width  = rd_be32(raw.data() + pos); pos += 4;
    pic.height = rd_be32(raw.data() + pos); pos += 4;
    pic.depth  = rd_be32(raw.data() + pos); pos += 4;
    pic.colors = rd_be32(raw.data() + pos); pos += 4;
    uint32_t data_len = rd_be32(raw.data() + pos); pos += 4;
    if (data_len > n - pos) return false;
    pic.data.assign(raw.begin() + static_cast<ptrdiff_t>(pos),
                    raw.begin() + static_cast<ptrdiff_t>(pos + data_len));
    return true;
}

inline Metadata read_whatags_chunk(std::ifstream& f) {
    uint8_t hdr[12];
    f.read(reinterpret_cast<char*>(hdr), 12);
    if (!f || std::memcmp(hdr, MAGIC, 8) != 0)
        throw std::runtime_error("Invalid WHATags metadata chunk magic");
    const uint32_t payload_size = rd_le32(hdr + 8);
    if (payload_size > MAX_TAGS_SIZE)
        throw std::runtime_error("WHATags metadata chunk too large");

    std::vector<uint8_t> buf(payload_size);
    if (payload_size > 0) {
        f.read(reinterpret_cast<char*>(buf.data()), payload_size);
        if (!f) throw std::runtime_error("Truncated WHATags metadata chunk");
    }

    Metadata meta;
    size_t pos = 0;
    if (payload_size < 8) return meta;
    const uint32_t vendor_len = rd_le32(buf.data() + pos); pos += 4;
    if (vendor_len > payload_size - pos || payload_size - pos - vendor_len < 4)
        return meta;
    meta.vendor.assign(reinterpret_cast<const char*>(buf.data() + pos), vendor_len);
    pos += vendor_len;

    const uint32_t count = rd_le32(buf.data() + pos); pos += 4;
    for (uint32_t i = 0; i < count && pos + 4 <= payload_size; ++i) {
        const uint32_t entry_len = rd_le32(buf.data() + pos); pos += 4;
        if (entry_len > payload_size - pos) break;
        const char* s = reinterpret_cast<const char*>(buf.data() + pos);
        const char* eq = static_cast<const char*>(std::memchr(s, '=', entry_len));
        if (eq && eq > s) {
            std::string key(s, static_cast<size_t>(eq - s));
            const char* val = eq + 1;
            size_t val_len = entry_len - static_cast<size_t>(val - s);
            if (iequals_ascii(key, "METADATA_BLOCK_PICTURE")) {
                auto raw = base64_decode(val, val_len);
                Picture pic;
                if (parse_flac_picture(raw, pic))
                    meta.pictures.push_back(std::move(pic));
            } else {
                meta.tags.emplace_back(std::move(key), std::string(val, val_len));
            }
        }
        pos += entry_len;
    }
    return meta;
}

} // namespace wha_tags
