#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace wha_tags {

static constexpr char MAGIC[8] = { 'W', 'H', 'A', 'T', 'a', 'g', 's', '\0' };
static constexpr uint8_t FLAG_HAS_METADATA = 0x40;

inline void append_le32(std::vector<uint8_t>& dst, uint32_t v) {
    dst.push_back(static_cast<uint8_t>(v & 0xFF));
    dst.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    dst.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    dst.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
}

inline void append_be32(std::vector<uint8_t>& dst, uint32_t v) {
    dst.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
    dst.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    dst.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    dst.push_back(static_cast<uint8_t>(v & 0xFF));
}

inline std::string base64_encode(const uint8_t* data, size_t len) {
    static constexpr char TBL[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    size_t i = 0;
    while (i + 3 <= len) {
        uint32_t v = (static_cast<uint32_t>(data[i]) << 16)
                   | (static_cast<uint32_t>(data[i + 1]) << 8)
                   |  static_cast<uint32_t>(data[i + 2]);
        out.push_back(TBL[(v >> 18) & 0x3F]);
        out.push_back(TBL[(v >> 12) & 0x3F]);
        out.push_back(TBL[(v >> 6) & 0x3F]);
        out.push_back(TBL[v & 0x3F]);
        i += 3;
    }
    if (i < len) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < len) v |= static_cast<uint32_t>(data[i + 1]) << 8;
        out.push_back(TBL[(v >> 18) & 0x3F]);
        out.push_back(TBL[(v >> 12) & 0x3F]);
        out.push_back((i + 1 < len) ? TBL[(v >> 6) & 0x3F] : '=');
        out.push_back('=');
    }
    return out;
}

inline std::string detect_image_mime(const std::vector<uint8_t>& img,
                                     uint32_t& width, uint32_t& height) {
    width = 0;
    height = 0;
    if (img.size() >= 8 &&
        img[0] == 0x89 && img[1] == 'P' && img[2] == 'N' && img[3] == 'G' &&
        img[4] == 0x0D && img[5] == 0x0A && img[6] == 0x1A && img[7] == 0x0A) {
        if (img.size() >= 24 && std::memcmp(img.data() + 12, "IHDR", 4) == 0) {
            width  = (uint32_t(img[16]) << 24) | (uint32_t(img[17]) << 16)
                   | (uint32_t(img[18]) << 8)  |  uint32_t(img[19]);
            height = (uint32_t(img[20]) << 24) | (uint32_t(img[21]) << 16)
                   | (uint32_t(img[22]) << 8)  |  uint32_t(img[23]);
        }
        return "image/png";
    }
    if (img.size() >= 3 && img[0] == 0xFF && img[1] == 0xD8 && img[2] == 0xFF) {
        size_t pos = 2;
        while (pos + 4 <= img.size()) {
            if (img[pos] != 0xFF) break;
            while (pos < img.size() && img[pos] == 0xFF) ++pos;
            if (pos >= img.size()) break;
            uint8_t marker = img[pos++];
            if (marker == 0xD9 || marker == 0xDA) break;
            if (pos + 2 > img.size()) break;
            uint16_t seg_len = (uint16_t(img[pos]) << 8) | img[pos + 1];
            if (seg_len < 2 || pos + seg_len > img.size()) break;
            if ((marker >= 0xC0 && marker <= 0xC3) ||
                (marker >= 0xC5 && marker <= 0xC7) ||
                (marker >= 0xC9 && marker <= 0xCB) ||
                (marker >= 0xCD && marker <= 0xCF)) {
                if (seg_len >= 7) {
                    height = (uint32_t(img[pos + 3]) << 8) | img[pos + 4];
                    width  = (uint32_t(img[pos + 5]) << 8) | img[pos + 6];
                }
                break;
            }
            pos += seg_len;
        }
        return "image/jpeg";
    }
    if (img.size() >= 12 &&
        std::memcmp(img.data(), "RIFF", 4) == 0 &&
        std::memcmp(img.data() + 8, "WEBP", 4) == 0) {
        return "image/webp";
    }
    if (img.size() >= 6 &&
        (std::memcmp(img.data(), "GIF87a", 6) == 0 ||
         std::memcmp(img.data(), "GIF89a", 6) == 0)) {
        if (img.size() >= 10) {
            width  = uint32_t(img[6]) | (uint32_t(img[7]) << 8);
            height = uint32_t(img[8]) | (uint32_t(img[9]) << 8);
        }
        return "image/gif";
    }
    if (img.size() >= 2 && img[0] == 'B' && img[1] == 'M') {
        return "image/bmp";
    }
    return "application/octet-stream";
}

/* Encode an image file into a standard RFC 7845 / FLAC METADATA_BLOCK_PICTURE
   base64 string ready to store under the VorbisComment key METADATA_BLOCK_PICTURE. */
inline std::string encode_picture_file_base64(const std::string& path,
                                              uint32_t picture_type = 3,
                                              const std::string& description = "") {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open cover image: " + path);
    const std::streamsize sz = f.tellg();
    if (sz <= 0 || sz > 32 * 1024 * 1024)
        throw std::runtime_error("Invalid cover image size: " + path);
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> img(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(img.data()), sz))
        throw std::runtime_error("Failed to read cover image: " + path);

    uint32_t width = 0, height = 0;
    const std::string mime = detect_image_mime(img, width, height);

    std::vector<uint8_t> block;
    block.reserve(32 + mime.size() + description.size() + img.size());
    append_be32(block, picture_type);
    append_be32(block, static_cast<uint32_t>(mime.size()));
    block.insert(block.end(), mime.begin(), mime.end());
    append_be32(block, static_cast<uint32_t>(description.size()));
    block.insert(block.end(), description.begin(), description.end());
    append_be32(block, width);
    append_be32(block, height);
    append_be32(block, 0); /* color depth */
    append_be32(block, 0); /* indexed colors */
    append_be32(block, static_cast<uint32_t>(img.size()));
    block.insert(block.end(), img.begin(), img.end());

    return base64_encode(block.data(), block.size());
}

/* Build complete WHATags chunk: [8B "WHATags\0"][4B LE payload_size][VorbisComment body] */
inline std::vector<uint8_t> build_whatags_chunk(
    const std::vector<std::pair<std::string, std::string>>& tags,
    const std::string& vendor = "WHA 4.0") {

    std::vector<uint8_t> body;
    append_le32(body, static_cast<uint32_t>(vendor.size()));
    body.insert(body.end(), vendor.begin(), vendor.end());
    append_le32(body, static_cast<uint32_t>(tags.size()));
    for (const auto& [k, v] : tags) {
        std::string key;
        key.reserve(k.size());
        for (unsigned char c : k) {
            if (c >= 'a' && c <= 'z') key.push_back(static_cast<char>(c - 'a' + 'A'));
            else if (c >= 0x20 && c <= 0x7D && c != '=') key.push_back(static_cast<char>(c));
        }
        const uint32_t entry_len = static_cast<uint32_t>(key.size() + 1 + v.size());
        append_le32(body, entry_len);
        body.insert(body.end(), key.begin(), key.end());
        body.push_back('=');
        body.insert(body.end(), v.begin(), v.end());
    }

    std::vector<uint8_t> chunk;
    chunk.reserve(12 + body.size());
    chunk.insert(chunk.end(), MAGIC, MAGIC + 8);
    append_le32(chunk, static_cast<uint32_t>(body.size()));
    chunk.insert(chunk.end(), body.begin(), body.end());
    return chunk;
}

} // namespace wha_tags
