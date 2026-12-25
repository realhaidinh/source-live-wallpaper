#include "slw/vfs/lzma.hpp"
#include "slw/core/binary_reader.hpp"

#ifndef LZMA_API_STATIC
#define LZMA_API_STATIC
#endif
#include <lzma.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>

namespace slw::vfs {

namespace {

constexpr uint64_t k_lzma_decoder_mem_limit = 64ull * 1024ull * 1024ull; // 64 MiB

struct LzmaStreamGuard {
    lzma_stream strm = LZMA_STREAM_INIT;
    ~LzmaStreamGuard() { lzma_end(&strm); }
};

} // namespace

Result<std::vector<std::byte>> decompress_lzma_alone(std::span<const std::byte, 5> props,
                                                     uint64_t expected_uncompressed_size,
                                                     std::span<const std::byte> compressed_stream,
                                                     size_t max_output_bytes) {

    const bool known_size = (expected_uncompressed_size != std::numeric_limits<uint64_t>::max());
    if (known_size) {
        if (expected_uncompressed_size > max_output_bytes) {
            return make_error(ErrorCode::OutOfBounds,
                              "LZMA uncompressed size ({} bytes) exceeds safety limit ({} bytes)",
                              expected_uncompressed_size, max_output_bytes);
        }
        if (expected_uncompressed_size == 0) {
            return std::vector<std::byte>{};
        }
    }

    if (compressed_stream.empty()) {
        return make_error(ErrorCode::InvalidFormat, "Empty LZMA compressed stream");
    }

    // Reconstruct standard 13-byte .lzma header: [5 bytes props][8 bytes LE uncompressed size]
    std::array<uint8_t, 13> header{};
    std::memcpy(header.data(), props.data(), 5);
    for (size_t i = 0; i < 8; ++i) {
        header[5 + i] = static_cast<uint8_t>((expected_uncompressed_size >> (i * 8u)) & 0xFFu);
    }

    LzmaStreamGuard guard{};
    lzma_ret ret = lzma_alone_decoder(&guard.strm, k_lzma_decoder_mem_limit);
    if (ret != LZMA_OK) {
        return make_error(ErrorCode::Internal, "lzma_alone_decoder init failed (code {})", static_cast<int>(ret));
    }

    std::vector<std::byte> output;
    if (known_size) {
        output.resize(static_cast<size_t>(expected_uncompressed_size));
    } else {
        output.resize(std::min<size_t>(max_output_bytes, std::max<size_t>(4096u, compressed_stream.size() * 4u)));
    }

    // Feed 13-byte header first, then the compressed payload.
    const uint8_t* chunks[2] = { header.data(), reinterpret_cast<const uint8_t*>(compressed_stream.data()) };
    const size_t chunk_sizes[2] = { header.size(), compressed_stream.size() };

    size_t out_pos = 0;
    size_t chunk_idx = 0;
    guard.strm.next_in = chunks[0];
    guard.strm.avail_in = chunk_sizes[0];

    while (true) {
        if (guard.strm.avail_in == 0 && chunk_idx == 0) {
            chunk_idx = 1;
            guard.strm.next_in = chunks[1];
            guard.strm.avail_in = chunk_sizes[1];
        }

        if (out_pos == output.size()) {
            if (known_size) {
                // Header specified exact size; pass a tiny scratch slot to let liblzma consume any trailing EOPM.
                uint8_t scratch = 0;
                guard.strm.next_out = &scratch;
                guard.strm.avail_out = 1;
                const lzma_action action = (chunk_idx == 1) ? LZMA_FINISH : LZMA_RUN;
                ret = lzma_code(&guard.strm, action);
                if (ret == LZMA_STREAM_END && guard.strm.avail_out == 1) {
                    break;
                }
                if (guard.strm.avail_out == 0) {
                    return make_error(ErrorCode::InvalidFormat, "LZMA stream produced more bytes than declared");
                }
                if (ret != LZMA_OK) {
                    return make_error(ErrorCode::InvalidFormat, "LZMA decode error (code {})", static_cast<int>(ret));
                }
                if (chunk_idx == 1 && guard.strm.avail_in == 0) {
                    return make_error(ErrorCode::InvalidFormat, "Truncated LZMA stream before end marker");
                }
                continue;
            }

            if (output.size() >= max_output_bytes) {
                return make_error(ErrorCode::OutOfBounds, "LZMA stream exceeded max output limit ({} bytes)",
                                  max_output_bytes);
            }
            const size_t next_size = std::min(max_output_bytes, output.size() * 2u);
            output.resize(next_size);
        }

        guard.strm.next_out = reinterpret_cast<uint8_t*>(output.data() + out_pos);
        guard.strm.avail_out = output.size() - out_pos;

        const lzma_action action = (chunk_idx == 1) ? LZMA_FINISH : LZMA_RUN;
        ret = lzma_code(&guard.strm, action);
        out_pos = output.size() - guard.strm.avail_out;

        if (ret == LZMA_STREAM_END) {
            break;
        }
        if (ret != LZMA_OK) {
            return make_error(ErrorCode::InvalidFormat, "LZMA decode failed (code {})", static_cast<int>(ret));
        }
        if (chunk_idx == 1 && guard.strm.avail_in == 0 && guard.strm.avail_out > 0) {
            // No more input and decoder didn't reach STREAM_END -> truncated stream.
            return make_error(ErrorCode::InvalidFormat, "Truncated LZMA compressed stream");
        }
    }

    output.resize(out_pos);
    if (known_size && output.size() != static_cast<size_t>(expected_uncompressed_size)) {
        return make_error(ErrorCode::InvalidFormat, "LZMA output size mismatch: got {}, expected {}", output.size(),
                          expected_uncompressed_size);
    }

    return output;
}

Result<std::vector<std::byte>> decompress_zip_method14(std::span<const std::byte> raw_method14_payload,
                                                       uint64_t expected_uncompressed_size, size_t max_output_bytes) {

    // ZIP Method 14 header: [u16 sdkVersion][u16 propsSize][propsSize bytes props][stream...]
    constexpr size_t k_prefix_size = 4;
    if (raw_method14_payload.size() < k_prefix_size) {
        return make_error(ErrorCode::OutOfBounds, "ZIP Method 14 payload too small ({} bytes)",
                          raw_method14_payload.size());
    }

    const uint16_t props_size = util::read_u16_le(raw_method14_payload, 2);
    if (props_size != 5) {
        return make_error(ErrorCode::InvalidFormat, "ZIP Method 14 unsupported LZMA props size {} (expected 5)",
                          props_size);
    }
    if (raw_method14_payload.size() < k_prefix_size + 5) {
        return make_error(ErrorCode::OutOfBounds, "ZIP Method 14 truncated before LZMA properties");
    }

    const std::span<const std::byte, 5> props(raw_method14_payload.data() + k_prefix_size, 5);
    const std::span<const std::byte> stream = raw_method14_payload.subspan(k_prefix_size + 5);

    return decompress_lzma_alone(props, expected_uncompressed_size, stream, max_output_bytes);
}

Result<std::vector<std::byte>> decompress_source_lzma_lump(std::span<const std::byte> lump_data,
                                                           size_t max_output_bytes) {

    // Source Engine lzma_header_t (17 bytes):
    //   char id[4] == "LZMA"
    //   uint32_t actualSize
    //   uint32_t lzmaSize
    //   uint8_t properties[5]
    constexpr size_t k_header_size = 17;
    if (lump_data.size() < k_header_size) {
        return make_error(ErrorCode::OutOfBounds, "Source LZMA lump smaller than 17-byte header");
    }
    if (std::memcmp(lump_data.data(), "LZMA", 4) != 0) {
        return make_error(ErrorCode::InvalidFormat, "Invalid Source LZMA magic (expected 'LZMA')");
    }

    const uint32_t actual_size = util::read_u32_le(lump_data, 4);
    const uint32_t lzma_size = util::read_u32_le(lump_data, 8);
    if (lzma_size > lump_data.size() - k_header_size) {
        return make_error(ErrorCode::OutOfBounds, "Source LZMA lump declared stream size {} exceeds remaining {} bytes",
                          lzma_size, lump_data.size() - k_header_size);
    }

    const std::span<const std::byte, 5> props(lump_data.data() + 12, 5);
    const std::span<const std::byte> stream = lump_data.subspan(k_header_size, lzma_size);

    return decompress_lzma_alone(props, static_cast<uint64_t>(actual_size), stream, max_output_bytes);
}

} // namespace slw::vfs
