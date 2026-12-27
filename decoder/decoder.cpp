#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <array>
#include <memory>
#include <sys/resource.h>
#define DR_WAV_IMPLEMENTATION
#include "dr_wav.h"
#include "wavelet.h"
#include "entropy_decoder.h"
#include "dequantize.h"
#include "joint_stereo.h"
#include "postfilter.h"
#include "pred_state.h"
#include "codec_utils.h"
#include "container_io.h"
#include "sbr_decode.h"
#include "overlap_add.h"
#include "pow_filter.h"
#include "table.h"
#include "kidx_huff.h"
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

float SBR_W0 = 1.0f;
float SBR_W1 = 9.0f;

struct IsHuffSym {
    uint16_t code;
    int8_t   sym;
    uint8_t  len;
};

static constexpr int IS_TBL_LO = -7;
static constexpr int IS_TBL_HI =  7;
static constexpr int IS_TBL_N  = 15;
static constexpr int IS_TBL_SLOTS = 8;

static constexpr uint8_t IS_TBL_OFF[IS_TBL_SLOTS + 1] = {
    0, 15, 22, 31, 39, 45, 53, 60, 67
};

static constexpr IsHuffSym IS_TBL_SYMS[67] = {
    {0x681, -7, 11}, {0x683, -6, 11}, {0x0D1, -5,  8}, {0x035, -4,  6}, {0x00C, -3,  4},
    {0x003, -2,  3}, {0x000, -1,  2}, {0x002,  0,  2}, {0x007,  1,  3}, {0x002,  2,  3},
    {0x01B,  3,  5}, {0x069,  4,  7}, {0x1A1,  5,  9}, {0x680,  6, 11}, {0x682,  7, 11},
    {0x034, -3,  6}, {0x01B, -2,  5}, {0x007, -1,  3}, {0x000,  0,  1}, {0x002,  1,  2},
    {0x00C,  2,  4}, {0x035,  3,  6},
    {0x013, -4,  5}, {0x001, -3,  3}, {0x005, -2,  3}, {0x007, -1,  3}, {0x001,  0,  2},
    {0x006,  1,  3}, {0x000,  2,  3}, {0x008,  3,  4}, {0x012,  4,  5},
    {0x004, -3,  5}, {0x003, -2,  4}, {0x006, -1,  3}, {0x002,  0,  2}, {0x001,  1,  2},
    {0x007,  2,  3}, {0x000,  3,  3}, {0x005,  4,  5},
    {0x00D, -1,  4}, {0x000,  0,  2}, {0x001,  1,  2}, {0x002,  2,  2}, {0x007,  3,  3},
    {0x00C,  4,  4},
    {0x009, -5,  5}, {0x003, -4,  3}, {0x002, -3,  2}, {0x000, -2,  2}, {0x006, -1,  3},
    {0x007,  0,  3}, {0x005,  1,  4}, {0x008,  4,  5},
    {0x01C, -4,  5}, {0x006, -3,  3}, {0x000, -2,  2}, {0x001, -1,  2}, {0x002,  0,  2},
    {0x00F,  1,  4}, {0x01D,  2,  5},
    {0x000, -3,  4}, {0x001, -2,  3}, {0x005, -1,  3}, {0x003,  0,  2}, {0x001,  1,  2},
    {0x004,  2,  3}, {0x001,  3,  4},
};

static constexpr uint8_t ACTIVE_HUFF_CODE[16] =
    { 0x01, 0x05, 0x1A, 0x1B, 0x08, 0x26, 0x27, 0x19, 0x07, 0x12, 0x18, 0x00, 0x05, 0x03, 0x04, 0x01 };

static constexpr uint8_t ACTIVE_HUFF_LEN[16] =
    { 1, 6, 7, 7, 7, 9, 9, 7, 5, 8, 7, 4, 5, 5, 5, 2 };

static constexpr uint8_t MODE_MS_HUFF_CODE[16] =
    { 0x01, 0x05, 0x00, 0x08, 0x01, 0x1D, 0x1C, 0x3E, 0x06, 0x4F, 0x12, 0x26, 0x1E, 0x4E, 0x7E, 0x7F };

static constexpr uint8_t MODE_MS_HUFF_LEN[16] =
    { 1, 4, 3, 5, 3, 6, 6, 7, 4, 8, 6, 7, 6, 8, 8, 8 };

static constexpr uint8_t WPT_HUFF_SLOT_MAP[8] = { 0, 1, 2, 4, 5, 6, 7, 8 };

static HuffLutEntry8 g_active_lut[1 << 7];
static HuffLutEntry8 g_active_sub[1 << 2];
static HuffLutEntry8 g_mode_ms_lut[1 << 6];
static HuffLutEntry8 g_mode_ms_sub[2 * (1 << 2)];
static HuffLutEntry8 g_huff_small_lut[1 << 4];
static HuffLutEntry8 g_huff_large_lut[1 << 5];

static constexpr uint16_t IS_LUT_OFF[IS_TBL_SLOTS] = { 0, 96, 160, 192, 224, 240, 272, 304 };
static constexpr uint8_t  IS_LUT_BITS[IS_TBL_SLOTS] = { 6, 6, 5, 5, 4, 5, 5, 4 };
static HuffLutEntry8 g_is_coeff_lut[320];

static constexpr uint16_t KIDX_LUT_OFF[8]  = { 0, 72, 136, 168, 200, 264, 296, 360 };
static constexpr uint8_t  KIDX_LUT_BITS[8] = { 6, 6, 5, 5, 6, 5, 6, 4 };
static HuffLutEntry8 g_kidx_lut[376];

static constexpr uint16_t WPT_LUT_OFF[WPT_COEFF_HUFF_SLOTS] = { 0, 16, 80, 88, 104, 360, 368, 384 };
static HuffLutEntry8 g_wpt_lut[416];

static inline void fill_prefix_lut_dyn(HuffLutEntry8* lut, int bits, int sym, int code, int len) {
    const int prefix = code << (bits - len);
    const int cnt = 1 << (bits - len);
    for (int s = 0; s < cnt; ++s) {
        lut[prefix + s].symbol = static_cast<int8_t>(sym);
        lut[prefix + s].length = static_cast<uint8_t>(len);
    }
}

static void build_huffman_luts()
{
    static bool built = false;
    if (built) return;
    built = true;

    std::memset(g_active_lut, 0, sizeof(g_active_lut));
    std::memset(g_active_sub, 0, sizeof(g_active_sub));
    for (int sym = 0; sym < 16; ++sym) {
        const int len = ACTIVE_HUFF_LEN[sym];
        const int code = ACTIVE_HUFF_CODE[sym];
        if (len <= 7) {
            fill_prefix_lut_dyn(g_active_lut, 7, sym, code, len);
        } else {
            const int rem = len - 7;
            fill_prefix_lut_dyn(g_active_sub, 2, sym, code & ((1 << rem) - 1), rem);
        }
    }

    std::memset(g_mode_ms_lut, 0, sizeof(g_mode_ms_lut));
    std::memset(g_mode_ms_sub, 0, sizeof(g_mode_ms_sub));
    g_mode_ms_lut[19].symbol = 0;
    g_mode_ms_lut[31].symbol = 4;
    for (int sym = 0; sym < 16; ++sym) {
        const int len = MODE_MS_HUFF_LEN[sym];
        const int code = MODE_MS_HUFF_CODE[sym];
        if (len <= 6) {
            fill_prefix_lut_dyn(g_mode_ms_lut, 6, sym, code, len);
        } else {
            const int rem = len - 6;
            const int pfx = code >> rem;
            const int sub_off = (pfx == 19) ? 0 : 4;
            fill_prefix_lut_dyn(g_mode_ms_sub + sub_off, 2, sym, code & ((1 << rem) - 1), rem);
        }
    }

    (void)get_is_inv_huff_lut();

    std::memset(g_is_coeff_lut, 0, sizeof(g_is_coeff_lut));
    for (int t = 0; t < IS_TBL_SLOTS; ++t) {
        HuffLutEntry8* base = g_is_coeff_lut + IS_LUT_OFF[t];
        const int bits = IS_LUT_BITS[t];
        for (int i = IS_TBL_OFF[t]; i < IS_TBL_OFF[t + 1]; ++i) {
            const int len = IS_TBL_SYMS[i].len;
            const int code = IS_TBL_SYMS[i].code;
            const int sym = IS_TBL_SYMS[i].sym;
            if (len <= bits) {
                fill_prefix_lut_dyn(base, bits, sym, code, len);
            } else {
                const int rem = len - 6;
                fill_prefix_lut_dyn(base + 64, 5, sym, code & ((1 << rem) - 1), rem);
            }
        }
    }

    std::memset(g_kidx_lut, 0, sizeof(g_kidx_lut));
    for (int s = 0; s < 8; ++s) {
        HuffLutEntry8* base = g_kidx_lut + KIDX_LUT_OFF[s];
        const int bits = KIDX_LUT_BITS[s];
        for (int i = KIDX_HUFF_SLOT_OFF[s]; i < KIDX_HUFF_SLOT_OFF[s + 1]; ++i) {
            const int len = KIDX_COEFF_HUFF_SYMS[i].len;
            const int code = KIDX_COEFF_HUFF_SYMS[i].code;
            const int sym = KIDX_COEFF_HUFF_SYMS[i].sym;
            if (len <= bits) {
                fill_prefix_lut_dyn(base, bits, sym, code, len);
            } else {
                const int rem = len - 6;
                fill_prefix_lut_dyn(base + 64, 3, sym, code & ((1 << rem) - 1), rem);
            }
        }
    }

    std::memset(g_wpt_lut, 0, sizeof(g_wpt_lut));
    for (int slot = 0; slot < WPT_COEFF_HUFF_SLOTS; ++slot) {
        const WptHuffSlotDesc& d = WPT_COEFF_HUFF_SLOT[slot];
        HuffLutEntry8* base = g_wpt_lut + WPT_LUT_OFF[slot];
        for (int sym = d.lo; sym <= d.hi; ++sym) {
            const int idx = d.offset + (sym - d.lo);
            const int len = WPT_COEFF_HUFF_LEN[idx];
            if (len > 0)
                fill_prefix_lut_dyn(base, d.max_len, sym, WPT_COEFF_HUFF_CODE[idx], len);
        }
    }

    static constexpr int8_t  sm_sym[5]  = { -2, -1, 0, 1, 2 };
    static constexpr uint8_t sm_code[5] = { 0x5, 0x3, 0x1, 0x0, 0x4 };
    static constexpr uint8_t sm_len[5]  = { 4, 3, 1, 2, 4 };
    std::memset(g_huff_small_lut, 0, sizeof(g_huff_small_lut));
    for (int i = 0; i < 5; ++i)
        fill_prefix_lut_dyn(g_huff_small_lut, 4, sm_sym[i], sm_code[i], sm_len[i]);

    static constexpr int8_t  lg_sym[7]  = { -3, -2, -1, 0, 1, 2, 3 };
    static constexpr uint8_t lg_code[7] = { 0x15, 0x04, 0x07, 0x00, 0x06, 0x0B, 0x14 };
    static constexpr uint8_t lg_len[7]  = { 5, 3, 3, 1, 3, 4, 5 };
    std::memset(g_huff_large_lut, 0, sizeof(g_huff_large_lut));
    for (int i = 0; i < 7; ++i)
        fill_prefix_lut_dyn(g_huff_large_lut, 5, lg_sym[i], lg_code[i], lg_len[i]);
}

static inline int decode_is_coeff_with_table(BitReaderMSB& r, int table_idx)
{
    const HuffLutEntry8* base = g_is_coeff_lut + IS_LUT_OFF[table_idx];
    const int bits = IS_LUT_BITS[table_idx];
    const uint32_t pfx = r.peek_bits(bits);
    const HuffLutEntry8 e = base[pfx];
    if (__builtin_expect(e.length != 0, 1)) {
        r.skip_bits(e.length);
        return e.symbol;
    }
    if (table_idx == 0 && pfx == 52u) {
        r.skip_bits(6);
        const HuffLutEntry8 e2 = base[64 + r.peek_bits(5)];
        if (__builtin_expect(e2.length != 0, 1)) {
            r.skip_bits(e2.length);
            return e2.symbol;
        }
    }
    throw std::runtime_error("Invalid Huffman code for IS coeff");
}

static inline int huffman_decode_is_inv(BitReaderMSB& r) {
    const HuffLutEntry8 e = get_is_inv_huff_lut()[r.peek_bits(7)];
    if (__builtin_expect(e.length == 0, 0))
        throw std::runtime_error("Invalid Huffman code for IS inversion");
    r.skip_bits(e.length);
    return e.symbol;
}

static inline int huffman_decode_active(BitReaderMSB& r) {
    const uint32_t pfx = r.peek_bits(7);
    const HuffLutEntry8 e = g_active_lut[pfx];
    if (__builtin_expect(e.length != 0, 1)) {
        r.skip_bits(e.length);
        return e.symbol;
    }
    if (__builtin_expect(pfx == 9u, 1)) {
        r.skip_bits(7);
        const HuffLutEntry8 e2 = g_active_sub[r.peek_bits(2)];
        if (__builtin_expect(e2.length != 0, 1)) {
            r.skip_bits(e2.length);
            return e2.symbol;
        }
    }
    throw std::runtime_error("Invalid Huffman code for active mask");
}

static inline int huffman_decode_mode_ms(BitReaderMSB& r) {
    const uint32_t pfx = r.peek_bits(6);
    const HuffLutEntry8 e = g_mode_ms_lut[pfx];
    if (__builtin_expect(e.length != 0, 1)) {
        r.skip_bits(e.length);
        return e.symbol;
    }
    if (__builtin_expect(pfx == 19u || pfx == 31u, 1)) {
        r.skip_bits(6);
        const HuffLutEntry8 e2 = g_mode_ms_sub[static_cast<int>(e.symbol) + r.peek_bits(2)];
        if (__builtin_expect(e2.length != 0, 1)) {
            r.skip_bits(e2.length);
            return e2.symbol;
        }
    }
    throw std::runtime_error("Invalid Huffman code for mode_ms");
}

static inline void decode_huffman_small_vec(BitReaderMSB& r, int32_t* out, int n) {
    r.decode_huff_lut_vec<4>(g_huff_small_lut, out, n);
}

static inline void decode_huffman_large_vec(BitReaderMSB& r, int32_t* out, int n) {
    r.decode_huff_lut_vec<5>(g_huff_large_lut, out, n);
}

static inline int decode_kidx_huff(BitReaderMSB& r, int slot) {
    const HuffLutEntry8* base = g_kidx_lut + KIDX_LUT_OFF[slot];
    const int bits = KIDX_LUT_BITS[slot];
    const uint32_t pfx = r.peek_bits(bits);
    const HuffLutEntry8 e = base[pfx];
    if (__builtin_expect(e.length != 0, 1)) {
        r.skip_bits(e.length);
        return e.symbol;
    }
    if (slot == 0 && pfx == 58u) {
        r.skip_bits(6);
        const HuffLutEntry8 e2 = base[64 + r.peek_bits(3)];
        if (__builtin_expect(e2.length != 0, 1)) {
            r.skip_bits(e2.length);
            return e2.symbol;
        }
    }
    throw std::runtime_error("Invalid kidx Huffman code");
}

static inline void decode_kidx_huff_vec(BitReaderMSB& r, size_t n, int slot,
                                        std::vector<uint32_t>& out) {
    out.resize(n);
    const HuffLutEntry8* base = g_kidx_lut + KIDX_LUT_OFF[slot];
    const int bits = KIDX_LUT_BITS[slot];
    for (size_t i = 0; i < n; ++i) {
        const uint32_t pfx = r.peek_bits(bits);
        const HuffLutEntry8 e = base[pfx];
        if (__builtin_expect(e.length != 0, 1)) {
            r.skip_bits(e.length);
            out[i] = static_cast<uint32_t>(e.symbol);
        } else if (slot == 0 && pfx == 58u) {
            r.skip_bits(6);
            const HuffLutEntry8 e2 = base[64 + r.peek_bits(3)];
            if (__builtin_expect(e2.length == 0, 0))
                throw std::runtime_error("Invalid kidx Huffman code");
            r.skip_bits(e2.length);
            out[i] = static_cast<uint32_t>(e2.symbol);
        } else {
            throw std::runtime_error("Invalid kidx Huffman code");
        }
    }
}

static inline void decode_wpt_huff_vec(BitReaderMSB& r, int slot,
                                       int32_t* out, int n) {
    const HuffLutEntry8* lut = g_wpt_lut + WPT_LUT_OFF[slot];
    switch (WPT_COEFF_HUFF_SLOT[slot].max_len) {
        case 3: r.decode_huff_lut_vec<3>(lut, out, n); break;
        case 4: r.decode_huff_lut_vec<4>(lut, out, n); break;
        case 5: r.decode_huff_lut_vec<5>(lut, out, n); break;
        case 6: r.decode_huff_lut_vec<6>(lut, out, n); break;
        default: r.decode_huff_lut_vec<8>(lut, out, n); break;
    }
}

struct DecoderOptions {
    std::string input_wha;
    std::string output_wav;
    size_t buffer = 16384;
    bool sbr_override = false;
    float sbr_w0 = 1.0f, sbr_w1 = 9.0f;
};

static void print_help_decoder()
{
    std::cout <<
R"(Usage: decoder <input.wha> [options]
Arguments:
<input.wha>                  Path to compressed file
Options:
--output <path>              Output WAV (default: <input>.wav)
--buffer <samples>           Write batch size (default 16384, max 65536)
--sbr-weights <w0> <w1>      Override SBR weights
--help, -h                   Show this help
)";
}

static bool parse_decoder_args(int argc, char** argv, DecoderOptions& o)
{
    if (argc < 2) return false;
    o.input_wha = argv[1];
    if (o.input_wha == "--help" || o.input_wha == "-h") { print_help_decoder(); return false; }
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* what) -> bool {
            if (i + 1 >= argc) { std::cerr << "Option " << what << " requires a value\n"; return false; }
            return true;
        };
        if      (a == "--help" || a == "-h") { print_help_decoder(); return false; }
        else if (a == "--output")      { if(!need("--output")) return false; o.output_wav = argv[++i]; }
        else if (a == "--buffer")      { if(!need("--buffer")) return false; o.buffer = std::stoul(argv[++i]); if (o.buffer == 0) o.buffer = 16384; if (o.buffer > 65536) o.buffer = 65536; }
        else if (a == "--sbr-weights") {
            if (i + 2 >= argc) { std::cerr << "--sbr-weights needs 2 values\n"; return false; }
            o.sbr_w0 = std::stof(argv[++i]);
            o.sbr_w1 = std::stof(argv[++i]);
            o.sbr_override = true;
        }
        else { std::cerr << "Unknown option: " << a << "\n"; return false; }
    }
    if (o.output_wav.empty()) {
        o.output_wav = o.input_wha;
        if (o.output_wav.size() > 4) o.output_wav.resize(o.output_wav.size() - 4);
        o.output_wav += ".wav";
    }
    return true;
}

void decompress_wha_to_wav(const DecoderOptions& opts)
{
    build_huffman_luts();

    std::ifstream f(opts.input_wha, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + opts.input_wha);

    auto magic = read_n(f, 4);
    if (magic.size() != 4 || std::string((char*)magic.data(), 4) != "WHA1")
        throw std::runtime_error("Not a WHA container");

    uint8_t version = read_u8(f);
    if (version != 30)
        throw std::runtime_error("Unsupported container version (only v30 supported)");

    uint8_t coding_flags    = read_u8(f);
    float   container_sbr_w0 = read_f32(f);
    float   container_sbr_w1 = read_f32(f);

    uint32_t sr = read_u32(f);
    uint8_t  num_channels = read_u8(f);
    uint32_t block_count = read_u32(f);
    float    target_kbps = read_f32(f);
    uint8_t  block_format_version = read_u8(f);
    if (block_format_version != 42)
        throw std::runtime_error("Unsupported block format version (only v42 supported)");

    uint32_t total_frames = read_u32(f);

    bool speed_mode        = (coding_flags & 0x01) != 0;
    bool decoder_enable_ms  = (coding_flags & 0x02) == 0;
    bool decoder_enable_is  = (coding_flags & 0x04) == 0;
    bool decoder_enable_sbr = (coding_flags & 0x08) == 0;
    int  decoder_block_mode = (coding_flags >> 4) & 0x03;

    if (speed_mode)
        std::cout << ">>> Container indicates SPEED MODE: post-processing will be skipped <<<\n";
    if (!decoder_enable_ms)  std::cout << ">>> Container: MS disabled at encode time <<<\n";
    if (!decoder_enable_is)  std::cout << ">>> Container: IS disabled at encode time <<<\n";
    if (!decoder_enable_sbr) std::cout << ">>> Container: SBR disabled at encode time <<<\n";
    if (decoder_block_mode == 1) std::cout << ">>> Container: long blocks only <<<\n";
    if (decoder_block_mode == 2) std::cout << ">>> Container: short blocks only <<<\n";

    if (opts.sbr_override) {
        SBR_W0 = opts.sbr_w0;
        SBR_W1 = opts.sbr_w1;
    } else {
        SBR_W0 = container_sbr_w0;
        SBR_W1 = container_sbr_w1;
    }
    std::cout << "SBR Shape Weights: W0=" << SBR_W0
              << ", W1=" << SBR_W1
              << " (Contrast: " << (20.0f * std::log10(SBR_W1 / SBR_W0)) << " dB)\n";

    float per_channel_kbps = target_kbps / num_channels;
    float overlap_factor = (per_channel_kbps <= 0.0f) ? 2.0f/3.0f : 1.0f;

    float step_multiplier = (per_channel_kbps < 96.0f) ? 16.0f : 1.0f;

    drwav_data_format fmt;
    fmt.container     = drwav_container_riff;
    fmt.format        = DR_WAVE_FORMAT_IEEE_FLOAT;
    fmt.channels      = num_channels;
    fmt.sampleRate    = sr;
    fmt.bitsPerSample = 32;
    drwav wav;
    if (!drwav_init_file_write(&wav, opts.output_wav.c_str(), &fmt, nullptr))
        throw std::runtime_error("dr_wav failed to init");

    PWPT wpt;
    ModeState long_state, short_state;
    bool stereo = (num_channels == 2);

    std::unique_ptr<PowCodec> pow_dec;
    if (!speed_mode)
        pow_dec = std::make_unique<PowCodec>((int)num_channels, 0.85f, false,
                                             target_kbps / float(num_channels));

    OverlapAddState ola;
    ola.init(num_channels, opts.buffer);

    std::vector<float> write_buf, decoded;
    write_buf.reserve(opts.buffer * num_channels);
    if (!speed_mode && pow_dec)
        decoded.reserve(opts.buffer * num_channels);

    std::unique_ptr<SpectralFloorPostProcessor> postproc;
    if (!speed_mode && shouldApplySpectralFloor((int)num_channels, target_kbps)) {
        SpectralFloorPostFX::Config pp_cfg;
        postproc = std::make_unique<SpectralFloorPostProcessor>((int)num_channels, pp_cfg);
    }

    std::vector<int> band_shapes_long  = compute_band_shapes(2048, 5);
    std::vector<int> band_shapes_short = compute_band_shapes(1024, 4);

    struct WindowCache { std::vector<float> window, window_sq; int bs = 0, lo = -1, ro = -1; };
    WindowCache win_long, win_short;

    std::vector<uint8_t> blk, mode_ms, active0, active1;
    std::vector<std::array<float,4>> is_r;
    std::vector<std::array<bool,4>>  is_inv;
    std::vector<uint8_t> is_use_segmented;
    std::vector<float> steps0, steps1;
    std::vector<std::vector<int32_t>> quant0, quant1;
    std::vector<std::vector<float>>   ch0_bands, ch1_bands;
    quant0.reserve(32); quant1.reserve(32);
    ch0_bands.reserve(32); ch1_bands.reserve(32);
    blk.reserve(4096);
    is_r.reserve(32);
    is_inv.reserve(32);
    is_use_segmented.reserve(32);
    steps0.reserve(32);
    steps1.reserve(32);

    std::vector<std::vector<float>> recon_chs(num_channels);
    uint64_t frames_written = 0;
    SBRDecodeResult sbr;
    std::vector<std::vector<float>> sbr_carrier;
    std::vector<uint8_t> sbr_mode;
    std::vector<int> idx_list_scratch;
    std::vector<uint32_t> k_sub_vals0, k_sub_vals1, kidx_changed_scratch;
    std::vector<uint8_t> kidx_reuse_scratch;
    std::vector<int> is_coeff_scratch;
    k_sub_vals0.reserve(32);
    k_sub_vals1.reserve(32);
    kidx_changed_scratch.reserve(32);
    kidx_reuse_scratch.reserve(32);
    is_coeff_scratch.reserve(128);

    auto write_samples = [&](const std::vector<float>& samples) {
        if (samples.empty()) return;
        size_t frames = samples.size() / num_channels;
        if (frames == 0) return;
        if (total_frames > 0 && frames_written + frames > total_frames) {
            frames = total_frames - frames_written;
            if (frames == 0) return;
        }
        const float* data_to_write = samples.data();
        size_t frames_to_write = frames;
        if (postproc) {
            int n_out = postproc->process(samples.data(), (int)frames);
            if (n_out > 0) { data_to_write = postproc->out_data(); frames_to_write = n_out; }
            else return;
        }
        if (total_frames > 0 && frames_written + frames_to_write > total_frames) {
            frames_to_write = total_frames - frames_written;
            if (frames_to_write == 0) return;
        }
        drwav_write_pcm_frames(&wav, (uint64_t)frames_to_write, data_to_write);
        frames_written += frames_to_write;
    };

    auto flush_write_buffer = [&]() {
        if (write_buf.empty()) return;
        if (!speed_mode && pow_dec) {
            decoded.clear();
            pow_dec->process(write_buf.data(), write_buf.size() / num_channels, decoded);
            write_samples(decoded);
        } else {
            write_samples(write_buf);
        }
        write_buf.clear();
    };

    int prev_block_size = 1024;
    for (uint32_t bi = 0; bi < block_count; ++bi) {
        uint16_t len16;
        f.read((char*)&len16, 2);
        if (!f) throw std::runtime_error("Block header truncated");

        bool   use_long_block = (len16 & 0x8000) == 0;
        bool   block_is_full  = (len16 & 0x4000) != 0;
        size_t block_len      = (size_t)(len16 & 0x3FFF);

        if (block_len == 0 || block_len >= 0x4000)
            throw std::runtime_error("Invalid block length");

        blk.resize(block_len);
        f.read((char*)blk.data(), block_len);
        if ((size_t)f.gcount() < block_len)
            throw std::runtime_error("Block truncated");

        int level       = use_long_block ? 5 : 4;
        int block_size  = use_long_block ? 2048 : 1024;
        int right_overlap = use_long_block ? (int)(96*overlap_factor) : (int)(48*overlap_factor);
        int left_overlap  = (prev_block_size == 2048) ? (int)(96*overlap_factor) : (int)(48*overlap_factor);
        if (bi == 0) left_overlap = 0;
        int hop = block_size - right_overlap;
        int total_bands = 1 << level;
        const std::vector<int>& band_shapes = use_long_block ? band_shapes_long : band_shapes_short;
        int expected_band_count = total_bands;

        ModeState& pred_state = use_long_block ? long_state : short_state;
        pred_state.ensure(expected_band_count);
        pred_state.begin_block(bi);
        bool can_state_pred = false;
        if (pred_state.ready && bi > pred_state.last_bi) {
            uint32_t age = bi - pred_state.last_bi;
            if (age <= SAME_MODE_PRED_MAX_AGE) can_state_pred = true;
        }
        const bool can_cell_pred = pred_state.ready && bi > pred_state.last_bi;

        WindowCache& wc = use_long_block ? win_long : win_short;
        if (wc.bs != block_size || wc.lo != left_overlap || wc.ro != right_overlap) {
            make_window(wc.window, wc.window_sq, block_size, left_overlap, right_overlap);
            wc.bs = block_size; wc.lo = left_overlap; wc.ro = right_overlap;
        }
        const std::vector<float>& window    = wc.window;
        const std::vector<float>& window_sq = wc.window_sq;

        BitReaderMSB payload_reader(blk.data(), block_len);

        int sbr_end = (decoder_enable_sbr && block_is_full)
                      ? (16 * expected_band_count / 16) : 0;

        mode_ms.resize(expected_band_count);
        active0.resize(expected_band_count);
        if (stereo) active1.resize(expected_band_count);

        auto decode_full_mask = [&](std::vector<uint8_t>& out,
                                    const std::vector<uint8_t>& prev,
                                    auto decode_nibble) {
            if (can_state_pred) {
                if (payload_reader.read_bits(1) != 0) {
                    for (int i = 0; i < expected_band_count; ++i)
                        out[i] = (i < (int)prev.size() && prev[i]) ? 1 : 0;
                    return;
                }
                const bool use_xor = payload_reader.read_bits(1) != 0;
                for (int i = 0; i < expected_band_count; i += 4) {
                    const int nibble = decode_nibble(payload_reader);
                    for (int s = 0; s < 4; ++s) {
                        const int idx = i + s;
                        if (idx < expected_band_count) {
                            uint8_t bit = static_cast<uint8_t>((nibble >> (3 - s)) & 1);
                            if (use_xor && idx < (int)prev.size())
                                bit ^= prev[idx];
                            out[idx] = bit;
                        }
                    }
                }
            } else {
                if (payload_reader.read_bits(1) != 0) {
                    std::fill_n(out.begin(), expected_band_count, (uint8_t)0);
                    return;
                }
                for (int i = 0; i < expected_band_count; i += 4) {
                    const int nibble = decode_nibble(payload_reader);
                    for (int s = 0; s < 4; ++s) {
                        const int idx = i + s;
                        if (idx < expected_band_count)
                            out[idx] = static_cast<uint8_t>((nibble >> (3 - s)) & 1);
                    }
                }
            }
        };

        decode_full_mask(mode_ms, pred_state.prev_mode_ms, huffman_decode_mode_ms);
        decode_full_mask(active0, pred_state.prev_active0, huffman_decode_active);

        if (stereo) {
            int is_start = get_is_start_band(target_kbps, total_bands);
            auto& idx_list = idx_list_scratch;
            idx_list.clear();
            for (int i = 0; i < expected_band_count; ++i) {
                bool is_is_band = decoder_enable_is && (i >= is_start) && !mode_ms[i];
                if (!is_is_band) idx_list.push_back(i);
            }
            const int non_is_count = (int)idx_list.size();
            std::fill_n(active1.begin(), expected_band_count, (uint8_t)0);
            if (non_is_count > 0) {
                if (can_state_pred) {
                    if (payload_reader.read_bits(1) != 0) {
                        for (int j = 0; j < non_is_count; ++j) {
                            const int band = idx_list[j];
                            active1[band] = (band < (int)pred_state.prev_active1.size() &&
                                             pred_state.prev_active1[band]) ? 1 : 0;
                        }
                    } else {
                        const bool use_xor = payload_reader.read_bits(1) != 0;
                        int bit_idx = 0;
                        const int n_nibbles = (non_is_count + 3) / 4;
                        for (int j = 0; j < n_nibbles; ++j) {
                            const int nibble = huffman_decode_active(payload_reader);
                            for (int s = 0; s < 4 && bit_idx < non_is_count; ++s, ++bit_idx) {
                                const int band = idx_list[bit_idx];
                                uint8_t bit = static_cast<uint8_t>((nibble >> (3 - s)) & 1);
                                if (use_xor && band < (int)pred_state.prev_active1.size())
                                    bit ^= pred_state.prev_active1[band];
                                active1[band] = bit;
                            }
                        }
                    }
                } else {
                    if (payload_reader.read_bits(1) == 0) {
                        int bit_idx = 0;
                        const int n_nibbles = (non_is_count + 3) / 4;
                        for (int j = 0; j < n_nibbles; ++j) {
                            const int nibble = huffman_decode_active(payload_reader);
                            for (int s = 0; s < 4 && bit_idx < non_is_count; ++s, ++bit_idx) {
                                const int band = idx_list[bit_idx];
                                active1[band] = static_cast<uint8_t>((nibble >> (3 - s)) & 1);
                            }
                        }
                    }
                }
            }
        }

        int active_count0 = 0, active_count1 = 0;
        for (int i = 0; i < expected_band_count; ++i) {
            if (active0[i]) active_count0++;
            if (stereo && active1[i]) active_count1++;
        }

        steps0.assign(expected_band_count, 0.0f);
        steps1.assign(expected_band_count, 0.0f);

        int k_scale0 = pred_state.prev_scale_k0;
        int k_scale1 = pred_state.prev_scale_k1;
        bool k_scale0_coded = false, k_scale1_coded = false;

        auto decode_scales_batch = [&](
            std::vector<float>& steps,
            const std::vector<uint8_t>& active,
            int active_count,
            const int ch,
            int& k_out,
            bool& k_coded_out)
        {
            if (active_count == 0) return;

            std::vector<uint32_t>& prev_scale = ch ? pred_state.prev_scale1 : pred_state.prev_scale0;
            const bool all_zero = payload_reader.read_bits(1) != 0;
            int sc_mode = 0;
            int k_scale = 0;
            if (!all_zero) {
                if (active_count > 1 && payload_reader.read_bits(1) != 0)
                    sc_mode = payload_reader.read_bits(1) != 0 ? 2 : 1;
                const bool has_prev_k = ch ? pred_state.prev_scale_k1_valid : pred_state.prev_scale_k0_valid;
                const int prev_k = ch ? pred_state.prev_scale_k1 : pred_state.prev_scale_k0;
                if (has_prev_k) {
                    if (payload_reader.read_bits(1) != 0)
                        k_scale = prev_k;
                    else
                        k_scale = static_cast<int>(payload_reader.read_bits(3));
                } else {
                    k_scale = static_cast<int>(payload_reader.read_bits(3));
                }
                k_out = k_scale;
                k_coded_out = true;
            }

            int pos = 0;
            uint32_t prev_f = 0;
            int32_t prev_dt = 0;
            for (int i = 0; i < expected_band_count; ++i) {
                if (!active[i]) continue;
                const uint32_t val = all_zero ? 0u : payload_reader.read_rice_sym(k_scale);
                const int sb = get_scale_bits(i);
                const int max_idx = (1 << sb) - 1;
                const bool hp = pred_state.has_scale(ch, i);
                int32_t v = 0;

                if (sc_mode == 0) {
                    if (hp) {
                        v = static_cast<int32_t>(prev_scale[i]) + zigzag_decode(val);
                    } else if (pos > 0) {
                        v = static_cast<int32_t>(prev_f) + zigzag_decode(val);
                    } else {
                        v = static_cast<int32_t>(val);
                    }
                } else if (sc_mode == 1) {
                    if (pos == 0) {
                        v = hp ? (static_cast<int32_t>(prev_scale[i]) + zigzag_decode(val))
                               : static_cast<int32_t>(val);
                    } else {
                        v = static_cast<int32_t>(prev_f) + zigzag_decode(val);
                    }
                } else {
                    if (pos == 0) {
                        if (hp) {
                            const int32_t dt = zigzag_decode(val);
                            v = static_cast<int32_t>(prev_scale[i]) + dt;
                            prev_dt = dt;
                        } else {
                            v = static_cast<int32_t>(val);
                            prev_dt = 0;
                        }
                    } else {
                        if (hp) {
                            const int32_t dt = prev_dt + zigzag_decode(val);
                            v = static_cast<int32_t>(prev_scale[i]) + dt;
                            prev_dt = dt;
                        } else {
                            v = static_cast<int32_t>(prev_f) + zigzag_decode(val);
                        }
                    }
                }

                if (v < 0) v = 0;
                if (v > max_idx) v = max_idx;
                const uint32_t idx = static_cast<uint32_t>(v);
                steps[i] = idx_to_step(idx, sb);
                if (i < (int)prev_scale.size()) pred_state.set_scale(ch, i, idx, bi);
                prev_f = idx;
                ++pos;
            }
        };

        decode_scales_batch(steps0, active0, active_count0, 0, k_scale0, k_scale0_coded);
        if (stereo)
            decode_scales_batch(steps1, active1, active_count1, 1, k_scale1, k_scale1_coded);

        if (step_multiplier != 1.0f) {
            for (float& s : steps0) s *= step_multiplier;
            if (stereo) {
                for (float& s : steps1) s *= step_multiplier;
            }
        }

        const auto decode_kidx_list = [&](size_t n, std::vector<uint32_t>& out) {
            const int slot = static_cast<int>(payload_reader.read_bits(3));
            if (slot >= 8)
                throw std::runtime_error("Invalid kidx Huffman slot");
            if (slot == 0 && payload_reader.read_bits(1) != 0) {
                out.resize(n);
                for (size_t i = 0; i < n; ++i) {
                    const uint32_t c = static_cast<uint32_t>(payload_reader.read_bits(4));
                    out[i] = (c >= 9u) ? (c + 1u) : c;
                }
            } else {
                decode_kidx_huff_vec(payload_reader, n, slot, out);
            }
        };

        const auto decode_k_sub_modes = [&](const std::vector<uint8_t>& active,
                                            int active_count,
                                            const std::vector<uint8_t>& previous_valid,
                                            const std::vector<uint8_t>& previous_modes,
                                            std::vector<uint32_t>& values) {
            values.clear();
            if (active_count == 0) return;
            values.reserve(static_cast<size_t>(active_count));

            int valid_count = 0;
            if (can_cell_pred) {
                for (int band = 0; band < expected_band_count; ++band) {
                    if (active[band] && band < (int)previous_valid.size() &&
                        previous_valid[band] && band < (int)previous_modes.size())
                        ++valid_count;
                }
            }
            const bool use_prediction = (can_cell_pred && valid_count > 0) &&
                                        (payload_reader.read_bits(1) != 0);
            if (!use_prediction) {
                decode_kidx_list(static_cast<size_t>(active_count), values);
                return;
            }

            kidx_reuse_scratch.clear();
            kidx_reuse_scratch.reserve(static_cast<size_t>(active_count));
            int changed_count = 0;
            for (int band = 0; band < expected_band_count; ++band) {
                if (!active[band])
                    continue;
                const bool has_prev = band < (int)previous_valid.size() &&
                    previous_valid[band] && band < (int)previous_modes.size();
                const bool reuse_previous = has_prev && (payload_reader.read_bits(1) == 0);
                kidx_reuse_scratch.push_back(reuse_previous ? 1 : 0);
                if (!reuse_previous)
                    ++changed_count;
            }

            kidx_changed_scratch.clear();
            if (changed_count > 0)
                decode_kidx_list(static_cast<size_t>(changed_count), kidx_changed_scratch);

            size_t reuse_idx = 0;
            size_t changed_idx = 0;
            for (int band = 0; band < expected_band_count; ++band) {
                if (!active[band])
                    continue;
                if (kidx_reuse_scratch[reuse_idx++])
                    values.push_back(previous_modes[band]);
                else
                    values.push_back(kidx_changed_scratch[changed_idx++]);
            }
            if (values.size() != static_cast<size_t>(active_count))
                throw std::runtime_error("kidx prediction count mismatch");
        };

        decode_k_sub_modes(active0, active_count0, pred_state.k_valid0,
                           pred_state.prev_k_sub0, k_sub_vals0);
        if (stereo)
            decode_k_sub_modes(active1, active_count1, pred_state.k_valid1,
                               pred_state.prev_k_sub1, k_sub_vals1);

        quant0.resize(expected_band_count);
        quant1.resize(expected_band_count);
        ch0_bands.resize(expected_band_count);
        ch1_bands.resize(expected_band_count);

        int k_idx0 = 0;
        for (int i = 0; i < expected_band_count; ++i) {
            if (!active0[i]) continue;
            if (k_idx0 >= (int)k_sub_vals0.size())
                throw std::runtime_error("k_sub_vals0 OOB");
            uint32_t sym = k_sub_vals0[k_idx0++];

            bool is_huff_small = false, is_huff_large = false, is_wpt = false;
            int  wpt_slot = 0;
            int  k_rice = 0;
            if      (sym == 0)   is_huff_small = true;
            else if (sym == 1)   is_huff_large = true;
            else if (sym < 10) { is_wpt = true; wpt_slot = WPT_HUFF_SLOT_MAP[sym - 2]; }
            else                 k_rice = (int)sym - 10;

            if (is_huff_small) {
                quant0[i].resize(band_shapes[i]);
                decode_huffman_small_vec(payload_reader, quant0[i].data(), band_shapes[i]);
            } else if (is_huff_large) {
                quant0[i].resize(band_shapes[i]);
                decode_huffman_large_vec(payload_reader, quant0[i].data(), band_shapes[i]);
            } else if (is_wpt) {
                quant0[i].resize(band_shapes[i]);
                decode_wpt_huff_vec(payload_reader, wpt_slot,
                                    quant0[i].data(), band_shapes[i]);
            } else {
                if (k_rice < 0) throw std::runtime_error("Invalid k_rice");
                if (k_rice > 7) k_rice = 7;
                quant0[i].resize(band_shapes[i]);
                payload_reader.decode_rice_signed_vec(quant0[i].data(), band_shapes[i], k_rice);
            }
        }

        if (stereo) {
            int k_idx1 = 0;
            for (int i = 0; i < expected_band_count; ++i) {
                if (!active1[i]) continue;
                if (k_idx1 >= (int)k_sub_vals1.size())
                    throw std::runtime_error("k_sub_vals1 OOB");
                uint32_t sym = k_sub_vals1[k_idx1++];

                bool is_huff_small = false, is_huff_large = false, is_wpt = false;
                int  wpt_slot = 0;
                int  k_rice = 0;
                if      (sym == 0)   is_huff_small = true;
                else if (sym == 1)   is_huff_large = true;
                else if (sym < 10) { is_wpt = true; wpt_slot = WPT_HUFF_SLOT_MAP[sym - 2]; }
                else                 k_rice = (int)sym - 10;

                if (is_huff_small) {
                    quant1[i].resize(band_shapes[i]);
                    decode_huffman_small_vec(payload_reader, quant1[i].data(), band_shapes[i]);
                } else if (is_huff_large) {
                    quant1[i].resize(band_shapes[i]);
                    decode_huffman_large_vec(payload_reader, quant1[i].data(), band_shapes[i]);
                } else if (is_wpt) {
                    quant1[i].resize(band_shapes[i]);
                    decode_wpt_huff_vec(payload_reader, wpt_slot,
                                        quant1[i].data(), band_shapes[i]);
                } else {
                    if (k_rice < 0) throw std::runtime_error("Invalid k_rice");
                    if (k_rice > 7) k_rice = 7;
                    quant1[i].resize(band_shapes[i]);
                    payload_reader.decode_rice_signed_vec(quant1[i].data(), band_shapes[i], k_rice);
                }
            }
        }

        is_r.resize(expected_band_count);
        is_inv.resize(expected_band_count);
        is_use_segmented.assign(expected_band_count, 0);

        bool is_used = false;
        if (decoder_enable_is && stereo && target_kbps < 510.0f) {
            int is_start = get_is_start_band(target_kbps, total_bands);
            if (is_start < expected_band_count) {
                auto& is_indices = idx_list_scratch;
                is_indices.clear();
                for (int i = is_start; i < expected_band_count; ++i)
                    if (!mode_ms[i]) is_indices.push_back(i);

                if (!is_indices.empty()) {
                    is_used = true;
                    int segmented_threshold = get_is_segmented_threshold(target_kbps, total_bands);

                    size_t total_inv_bits = 0;
                    for (int idx : is_indices)
                        total_inv_bits += (idx < segmented_threshold) ? 4u : 1u;

                    uint8_t dec_inv_buf[128];
                    std::vector<uint8_t> dec_inv_h;
                    uint8_t* dec_inv = dec_inv_buf;
                    if (total_inv_bits > 128) {
                        dec_inv_h.resize(total_inv_bits);
                        dec_inv = dec_inv_h.data();
                    }

                    if (payload_reader.read_bits(1) != 0) {
                        size_t pos = 0;
                        for (int idx : is_indices) {
                            const int sc = (idx < segmented_threshold) ? 4 : 1;
                            const bool hp = can_cell_pred && idx < (int)pred_state.prev_is_valid.size() &&
                                            pred_state.prev_is_valid[idx];
                            for (int s = 0; s < sc; ++s)
                                dec_inv[pos++] = hp ? pred_state.prev_is_inv[idx][s] : 0;
                        }
                    } else {
                        const int inv_mode = static_cast<int>(payload_reader.read_bits(2));
                        if (inv_mode == 3) {
                            for (size_t k = 0; k < total_inv_bits; ++k)
                                dec_inv[k] = static_cast<uint8_t>(payload_reader.read_bits(1));
                        } else {
                            size_t pos = 0;
                            while (pos < total_inv_bits) {
                                const int nibble = huffman_decode_is_inv(payload_reader);
                                for (int s = 0; s < 4 && pos < total_inv_bits; ++s, ++pos)
                                    dec_inv[pos] = static_cast<uint8_t>((nibble >> (3 - s)) & 1);
                            }
                            if (inv_mode == 2) {
                                for (size_t k = 0; k < total_inv_bits; ++k)
                                    dec_inv[k] ^= 1;
                            } else if (inv_mode == 0) {
                                size_t k = 0;
                                for (int idx : is_indices) {
                                    const int sc = (idx < segmented_threshold) ? 4 : 1;
                                    const bool hp = can_cell_pred && idx < (int)pred_state.prev_is_valid.size() &&
                                                    pred_state.prev_is_valid[idx];
                                    for (int s = 0; s < sc; ++s, ++k) {
                                        if (hp) dec_inv[k] ^= pred_state.prev_is_inv[idx][s];
                                    }
                                }
                            }
                        }
                    }

                    {
                        size_t pos = 0;
                        for (int idx : is_indices) {
                            if (idx < segmented_threshold) {
                                for (int s = 0; s < 4; ++s)
                                    is_inv[idx][s] = (dec_inv[pos++] != 0);
                            } else {
                                is_inv[idx][0] = (dec_inv[pos++] != 0);
                            }
                        }
                    }

                    const bool use_pred = payload_reader.read_bits(1) != 0;
                    const size_t coeff_count = total_inv_bits;
                    is_coeff_scratch.clear();
                    is_coeff_scratch.reserve(coeff_count);
                    if (!use_pred) {
                        const int table_idx = static_cast<int>(payload_reader.read_bits(3));
                        if (table_idx >= IS_TBL_SLOTS)
                            throw std::runtime_error("Invalid IS table index");
                        for (size_t i = 0; i < coeff_count; ++i)
                            is_coeff_scratch.push_back(
                                decode_is_coeff_with_table(payload_reader, table_idx));
                    } else {
                        const int pred_mode = static_cast<int>(payload_reader.read_bits(2));
                        auto read_isr_k = [&]() -> int {
                            int k = 0;
                            while (k < 4 && payload_reader.read_bits(1) != 0) ++k;
                            return k;
                        };
                        int coding = 0;
                        if (payload_reader.read_bits(1) == 0) {
                            coding = 1;
                        } else {
                            coding = (payload_reader.read_bits(1) != 0) ? 3 : 2;
                        }

                        uint32_t res_buf[128];
                        std::vector<uint32_t> res_h;
                        uint32_t* res_arr = res_buf;
                        if (coeff_count > 128) {
                            res_h.resize(coeff_count);
                            res_arr = res_h.data();
                        }

                        if (coding == 3) {
                            std::memset(res_arr, 0, coeff_count * sizeof(uint32_t));
                        } else if (coding == 1) {
                            uint8_t zmask_buf[128];
                            std::vector<uint8_t> zmask_h;
                            uint8_t* zmask = zmask_buf;
                            if (coeff_count > 128) {
                                zmask_h.resize(coeff_count);
                                zmask = zmask_h.data();
                            }
                            size_t pos = 0;
                            while (pos < coeff_count) {
                                const int nibble = huffman_decode_is_inv(payload_reader);
                                for (int s = 0; s < 4 && pos < coeff_count; ++s, ++pos)
                                    zmask[pos] = static_cast<uint8_t>((nibble >> (3 - s)) & 1);
                            }
                            const int rk = read_isr_k();
                            for (size_t i = 0; i < coeff_count; ++i) {
                                if (zmask[i]) {
                                    const uint32_t nz = payload_reader.read_rice_sym(rk);
                                    if (nz > 27u)
                                        throw std::runtime_error("Invalid IS sparse Rice residual");
                                    res_arr[i] = nz + 1u;
                                } else {
                                    res_arr[i] = 0u;
                                }
                            }
                        } else {
                            const int rk = read_isr_k();
                            for (size_t i = 0; i < coeff_count; ++i) {
                                const uint32_t u = payload_reader.read_rice_sym(rk);
                                if (u > 28u)
                                    throw std::runtime_error("Invalid IS Rice coefficient residual");
                                res_arr[i] = u;
                            }
                        }

                        int previous = 0;
                        std::array<int, 4> previous_lane{};
                        size_t rpos = 0;
                        for (int idx : is_indices) {
                            const bool segmented = idx < segmented_threshold;
                            const int segment_count = segmented ? 4 : 1;
                            const bool have_prev = can_cell_pred &&
                                idx < (int)pred_state.prev_is_valid.size() &&
                                pred_state.prev_is_valid[idx];
                            for (int segment = 0; segment < segment_count; ++segment) {
                                const uint32_t residual = res_arr[rpos++];
                                int predictor = 0;
                                if (pred_mode == 1) {
                                    predictor = previous;
                                } else if (pred_mode == 2) {
                                    predictor = segmented && segment > 0
                                        ? is_coeff_scratch.back()
                                        : previous_lane[segment];
                                } else if (pred_mode == 3) {
                                    predictor = have_prev
                                        ? pred_state.prev_is_coeff[idx][segment]
                                        : previous;
                                }
                                const int sym = predictor + zigzag_decode(residual);
                                if (sym < IS_TBL_LO || sym > IS_TBL_HI)
                                    throw std::runtime_error("Invalid IS Rice coefficient");
                                is_coeff_scratch.push_back(sym);
                                previous = sym;
                                previous_lane[segment] = sym;
                            }
                        }
                    }
                    size_t coeff_idx = 0;
                    for (int idx : is_indices) {
                        int bits = get_r_bits(idx);
                        if (idx < segmented_threshold) {
                            is_use_segmented[idx] = 1;
                            for (int s = 0; s < 4; ++s) {
                                is_r[idx][s] = dequantize_r_centered(
                                    is_coeff_scratch[coeff_idx++], bits);
                            }
                        } else {
                            is_use_segmented[idx] = 0;
                            is_r[idx].fill(dequantize_r_centered(
                                is_coeff_scratch[coeff_idx++], bits));
                        }
                    }
                }
            }
        }

        sbr.indices.clear();
        if (decoder_enable_sbr) {
            sbr_decode_v23(sbr, payload_reader, active0, sbr_end, expected_band_count,
                           can_cell_pred, pred_state);
        }

        for (int i = 0; i < expected_band_count; ++i) {
            ch0_bands[i].resize(band_shapes[i]);
            if (active0[i]) {
                dequantize_band(quant0[i], steps0[i], ch0_bands[i]);
            } else {
                std::fill(ch0_bands[i].begin(), ch0_bands[i].end(), 0.0f);
            }
            
            if (stereo) {
                ch1_bands[i].resize(band_shapes[i]);
                if (active1[i]) {
                    dequantize_band(quant1[i], steps1[i], ch1_bands[i]);
                } else {
                    std::fill(ch1_bands[i].begin(), ch1_bands[i].end(), 0.0f);
                }
            }
        }

        if (stereo) {
            const int is_start = get_is_start_band(target_kbps, total_bands);
            sbr_mode.assign(expected_band_count, (uint8_t)SbrStereoMode::LR);
            for (int i = 0; i < expected_band_count; ++i) {
                if (mode_ms[i])
                    sbr_mode[i] = (uint8_t)SbrStereoMode::MS;
                else if (is_used && i >= is_start)
                    sbr_mode[i] = (uint8_t)SbrStereoMode::IS;
            }

            if (sbr.used) {
                if ((int)sbr_carrier.size() < expected_band_count)
                    sbr_carrier.resize(expected_band_count);
                for (int i = 0; i < expected_band_count; ++i) {
                    if (active0[i] && sbr_mode[i] == (uint8_t)SbrStereoMode::IS) {
                        const size_t n = ch0_bands[i].size();
                        sbr_carrier[i].resize(n);
                        if (n > 0)
                            std::memcpy(sbr_carrier[i].data(), ch0_bands[i].data(), n * sizeof(float));
                    }
                }
            }

            for (int i = 0; i < expected_band_count; ++i) {
                if (!active0[i] && !active1[i]) continue;  
                if (sbr_mode[i] == (uint8_t)SbrStereoMode::IS) {
                    if (active0[i])
                        apply_is_inplace(ch0_bands[i], ch1_bands[i], is_r[i], is_inv[i], is_use_segmented[i] != 0);
                } else if (sbr_mode[i] == (uint8_t)SbrStereoMode::MS) {
                    if (!active1[i]) {
                        if (!ch0_bands[i].empty())
                            std::memcpy(ch1_bands[i].data(), ch0_bands[i].data(), ch0_bands[i].size() * sizeof(float));
                    } else {
                        ms_to_lr_inplace(ch0_bands[i], ch1_bands[i]);
                    }
                }
            }
        }

        if (sbr.used) {
            const SbrStereoInfo sbr_stereo{sbr_carrier, active1, sbr_mode,
                                           is_r, is_inv, is_use_segmented};
            sbr_synthesize(ch0_bands, ch1_bands, stereo ? &sbr_stereo : nullptr,
                           active0, band_shapes, sbr, sbr_end, bi, SBR_W0, SBR_W1);
        }

        recon_chs.resize(num_channels);
        for (int ch = 0; ch < num_channels; ++ch) {
            auto& bands = (ch == 0) ? ch0_bands : ch1_bands;
            wpt.iwpt_into(
                bands, sr, level, target_kbps, num_channels, recon_chs[ch]);
            if (recon_chs[ch].size() < (size_t)block_size)
                recon_chs[ch].resize(block_size, 0.0f);
            else
                recon_chs[ch].resize(block_size);
        }

        int local_start = (ola.current_pos - ola.output_pos) + (int)ola.head_offset;
        overlap_add_block(ola, recon_chs, block_size, window, window_sq, local_start);
        ola.current_pos += hop;
        extract_ready_samples(ola, write_buf);
        compact_ola_buffer(ola);

        if (write_buf.size() >= opts.buffer * num_channels) flush_write_buffer();

        {
            size_t k_idx0_c = 0, k_idx1_c = 0;
            for (int i = 0; i < expected_band_count; ++i) {
                if (active0[i])
                    pred_state.set_k_sub(0, i, static_cast<uint8_t>(k_sub_vals0[k_idx0_c++]), bi);
                if (stereo && active1[i])
                    pred_state.set_k_sub(1, i, static_cast<uint8_t>(k_sub_vals1[k_idx1_c++]), bi);
            }
        }
        pred_state.prev_active0.assign(expected_band_count, 0);
        pred_state.prev_active1.assign(expected_band_count, 0);
        pred_state.prev_mode_ms.assign(expected_band_count, 0);
        for (int i = 0; i < expected_band_count; ++i) {
            if (active0[i]) pred_state.prev_active0[i] = 1;
            if (stereo && active1[i]) pred_state.prev_active1[i] = 1;
            if (mode_ms[i]) pred_state.prev_mode_ms[i] = 1;
        }
        if (k_scale0_coded) {
            pred_state.prev_scale_k0 = static_cast<uint8_t>(k_scale0);
            pred_state.prev_scale_k0_valid = true;
        }
        if (k_scale1_coded) {
            pred_state.prev_scale_k1 = static_cast<uint8_t>(k_scale1);
            pred_state.prev_scale_k1_valid = true;
        }
        pred_state.prev_scale_k_valid = pred_state.prev_scale_k0_valid;
        for (int idx : sbr.indices) {
            if (idx >= 0 && idx < expected_band_count) {
                pred_state.set_sbr(idx, sbr.rms_idx[idx], sbr.noise_flag[idx] != 0,
                                   sbr.shape_mask[idx], bi);
            }
        }
        const int is_state_start = get_is_start_band(target_kbps, total_bands);
        const int is_state_seg_thr = get_is_segmented_threshold(target_kbps, total_bands);
        for (int idx = 0; idx < expected_band_count; ++idx) {
            if (!is_used || idx < is_state_start || mode_ms[idx])
                continue;
            const int bits = get_r_bits(idx);
            std::array<int8_t, 4> coeff{};
            std::array<uint8_t, 4> inv{};
            if (idx < is_state_seg_thr) {
                for (int segment = 0; segment < 4; ++segment) {
                    coeff[segment] = static_cast<int8_t>(
                        quantize_r_centered(is_r[idx][segment], bits));
                    inv[segment] = is_inv[idx][segment] ? 1 : 0;
                }
            } else {
                coeff.fill(static_cast<int8_t>(
                    quantize_r_centered(is_r[idx][0], bits)));
                inv.fill(is_inv[idx][0] ? 1 : 0);
            }
            pred_state.set_is(idx, coeff, inv, bi);
        }
        pred_state.ready = true;
        pred_state.last_bi = bi;

        prev_block_size = block_size;
    }

    extract_remaining(ola, write_buf);
    flush_write_buffer();

    if (!speed_mode && pow_dec) {
        std::vector<float> pow_tail;
        pow_dec->flush(pow_tail);
        write_samples(pow_tail);
    }

    if (postproc) {
        int n_out = postproc->flush();
        if (n_out > 0) {
            size_t frames_to_write = n_out;
            if (total_frames > 0 && frames_written + frames_to_write > total_frames)
                frames_to_write = total_frames - frames_written;
            if (frames_to_write > 0) {
                drwav_write_pcm_frames(&wav, (uint64_t)frames_to_write, postproc->out_data());
                frames_written += frames_to_write;
            }
        }
    }

    drwav_uninit(&wav);
}

int main(int argc, char** argv)
{
    DecoderOptions opts;
    if (!parse_decoder_args(argc, argv, opts)) return 1;
    try {
        struct rusage usage_before, usage_after;
        getrusage(RUSAGE_SELF, &usage_before);
        decompress_wha_to_wav(opts);
        getrusage(RUSAGE_SELF, &usage_after);
        double user_time_sec =
            (usage_after.ru_utime.tv_sec - usage_before.ru_utime.tv_sec) +
            (usage_after.ru_utime.tv_usec - usage_before.ru_utime.tv_usec) / 1000000.0;

        drwav wav_info;
        if (drwav_init_file(&wav_info, opts.output_wav.c_str(), nullptr)) {
            double duration = (double)wav_info.totalPCMFrameCount / (double)wav_info.sampleRate;
            double speed    = (user_time_sec > 0.0) ? (duration / user_time_sec) : 0.0;
            std::cout << "Decoding speed: " << speed
                      << "x realtime (" << user_time_sec << "s user time)\n";
            drwav_uninit(&wav_info);
        }
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << std::endl;
        return 2;
    }
    return 0;
}
