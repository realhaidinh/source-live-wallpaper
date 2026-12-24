#include "slw/vfs/lzma.hpp"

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

constexpr uint64_t kLzmaDecoderMemLimit = 64ull * 1024ull * 1024ull; // 64 MiB

uint16_t ReadU16LE(std::span<const std::byte> s, size_t offset) noexcept {
    const auto b0 = std::to_integer<uint16_t>(s[offset]);
    const auto b1 = std::to_integer<uint16_t>(s[offset + 1]);
    return static_cast<uint16_t>(b0 | static_cast<uint16_t>(b1 << 8u));
}

uint32_t ReadU32LE(std::span<const std::byte> s, size_t offset) noexcept {
    const auto b0 = std::to_integer<uint32_t>(s[offset]);
    const auto b1 = std::to_integer<uint32_t>(s[offset + 1]);
    const auto b2 = std::to_integer<uint32_t>(s[offset + 2]);
    const auto b3 = std::to_integer<uint32_t>(s[offset + 3]);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

struct LzmaStreamGuard {
    lzma_stream strm = LZMA_STREAM_INIT;
    ~LzmaStreamGuard() { lzma_end(&strm); }
};

} // namespace

Result<std::vector<std::byte>> DecompressLzmaAlone(
    std::span<const std::byte, 5> props,
    uint64_t expectedUncompressedSize,
    std::span<const std::byte> compressedStream,
    size_t maxOutputBytes) {

    const bool knownSize = (expectedUncompressedSize != std::numeric_limits<uint64_t>::max());
    if (knownSize) {
        if (expectedUncompressedSize > maxOutputBytes) {
            return MakeError(
                ErrorCode::OutOfBounds,
                "LZMA uncompressed size ({} bytes) exceeds safety limit ({} bytes)",
                expectedUncompressedSize,
                maxOutputBytes);
        }
        if (expectedUncompressedSize == 0) {
            return std::vector<std::byte>{};
        }
    }

    if (compressedStream.empty()) {
        return MakeError(ErrorCode::InvalidFormat, "Empty LZMA compressed stream");
    }

    // Reconstruct standard 13-byte .lzma header: [5 bytes props][8 bytes LE uncompressed size]
    std::array<uint8_t, 13> header{};
    std::memcpy(header.data(), props.data(), 5);
    for (size_t i = 0; i < 8; ++i) {
        header[5 + i] = static_cast<uint8_t>((expectedUncompressedSize >> (i * 8u)) & 0xFFu);
    }

    LzmaStreamGuard guard{};
    lzma_ret ret = lzma_alone_decoder(&guard.strm, kLzmaDecoderMemLimit);
    if (ret != LZMA_OK) {
        return MakeError(ErrorCode::Internal, "lzma_alone_decoder init failed (code {})", static_cast<int>(ret));
    }

    std::vector<std::byte> output;
    if (knownSize) {
        output.resize(static_cast<size_t>(expectedUncompressedSize));
    } else {
        output.resize(std::min<size_t>(maxOutputBytes, std::max<size_t>(4096u, compressedStream.size() * 4u)));
    }

    // Feed 13-byte header first, then the compressed payload.
    const uint8_t* chunks[2] = {
        header.data(),
        reinterpret_cast<const uint8_t*>(compressedStream.data())
    };
    const size_t chunkSizes[2] = { header.size(), compressedStream.size() };

    size_t outPos = 0;
    size_t chunkIdx = 0;
    guard.strm.next_in = chunks[0];
    guard.strm.avail_in = chunkSizes[0];

    while (true) {
        if (guard.strm.avail_in == 0 && chunkIdx == 0) {
            chunkIdx = 1;
            guard.strm.next_in = chunks[1];
            guard.strm.avail_in = chunkSizes[1];
        }

        if (outPos == output.size()) {
            if (knownSize) {
                // Header specified exact size; pass a tiny scratch slot to let liblzma consume any trailing EOPM.
                uint8_t scratch = 0;
                guard.strm.next_out = &scratch;
                guard.strm.avail_out = 1;
                const lzma_action action = (chunkIdx == 1) ? LZMA_FINISH : LZMA_RUN;
                ret = lzma_code(&guard.strm, action);
                if (ret == LZMA_STREAM_END && guard.strm.avail_out == 1) {
                    break;
                }
                if (guard.strm.avail_out == 0) {
                    return MakeError(ErrorCode::InvalidFormat, "LZMA stream produced more bytes than declared");
                }
                if (ret != LZMA_OK) {
                    return MakeError(ErrorCode::InvalidFormat, "LZMA decode error (code {})", static_cast<int>(ret));
                }
                if (chunkIdx == 1 && guard.strm.avail_in == 0) {
                    return MakeError(ErrorCode::InvalidFormat, "Truncated LZMA stream before end marker");
                }
                continue;
            }

            if (output.size() >= maxOutputBytes) {
                return MakeError(ErrorCode::OutOfBounds, "LZMA stream exceeded max output limit ({} bytes)", maxOutputBytes);
            }
            const size_t nextSize = std::min(maxOutputBytes, output.size() * 2u);
            output.resize(nextSize);
        }

        guard.strm.next_out = reinterpret_cast<uint8_t*>(output.data() + outPos);
        guard.strm.avail_out = output.size() - outPos;

        const lzma_action action = (chunkIdx == 1) ? LZMA_FINISH : LZMA_RUN;
        ret = lzma_code(&guard.strm, action);
        outPos = output.size() - guard.strm.avail_out;

        if (ret == LZMA_STREAM_END) {
            break;
        }
        if (ret != LZMA_OK) {
            return MakeError(ErrorCode::InvalidFormat, "LZMA decode failed (code {})", static_cast<int>(ret));
        }
        if (chunkIdx == 1 && guard.strm.avail_in == 0 && guard.strm.avail_out > 0) {
            // No more input and decoder didn't reach STREAM_END -> truncated stream.
            return MakeError(ErrorCode::InvalidFormat, "Truncated LZMA compressed stream");
        }
    }

    output.resize(outPos);
    if (knownSize && output.size() != static_cast<size_t>(expectedUncompressedSize)) {
        return MakeError(
            ErrorCode::InvalidFormat,
            "LZMA output size mismatch: got {}, expected {}",
            output.size(),
            expectedUncompressedSize);
    }

    return output;
}

Result<std::vector<std::byte>> DecompressZipMethod14(
    std::span<const std::byte> rawMethod14Payload,
    uint64_t expectedUncompressedSize,
    size_t maxOutputBytes) {

    // ZIP Method 14 header: [u16 sdkVersion][u16 propsSize][propsSize bytes props][stream...]
    constexpr size_t kPrefixSize = 4;
    if (rawMethod14Payload.size() < kPrefixSize) {
        return MakeError(ErrorCode::OutOfBounds, "ZIP Method 14 payload too small ({} bytes)", rawMethod14Payload.size());
    }

    const uint16_t propsSize = ReadU16LE(rawMethod14Payload, 2);
    if (propsSize != 5) {
        return MakeError(ErrorCode::InvalidFormat, "ZIP Method 14 unsupported LZMA props size {} (expected 5)", propsSize);
    }
    if (rawMethod14Payload.size() < kPrefixSize + 5) {
        return MakeError(ErrorCode::OutOfBounds, "ZIP Method 14 truncated before LZMA properties");
    }

    std::span<const std::byte, 5> props(rawMethod14Payload.data() + kPrefixSize, 5);
    std::span<const std::byte> stream = rawMethod14Payload.subspan(kPrefixSize + 5);

    return DecompressLzmaAlone(props, expectedUncompressedSize, stream, maxOutputBytes);
}

Result<std::vector<std::byte>> DecompressSourceLzmaLump(
    std::span<const std::byte> lumpData,
    size_t maxOutputBytes) {

    // Source Engine lzma_header_t (17 bytes):
    //   char id[4] == "LZMA"
    //   uint32_t actualSize
    //   uint32_t lzmaSize
    //   uint8_t properties[5]
    constexpr size_t kHeaderSize = 17;
    if (lumpData.size() < kHeaderSize) {
        return MakeError(ErrorCode::OutOfBounds, "Source LZMA lump smaller than 17-byte header");
    }
    if (std::memcmp(lumpData.data(), "LZMA", 4) != 0) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid Source LZMA magic (expected 'LZMA')");
    }

    const uint32_t actualSize = ReadU32LE(lumpData, 4);
    const uint32_t lzmaSize = ReadU32LE(lumpData, 8);
    if (lzmaSize > lumpData.size() - kHeaderSize) {
        return MakeError(
            ErrorCode::OutOfBounds,
            "Source LZMA lump declared stream size {} exceeds remaining {} bytes",
            lzmaSize,
            lumpData.size() - kHeaderSize);
    }

    std::span<const std::byte, 5> props(lumpData.data() + 12, 5);
    std::span<const std::byte> stream = lumpData.subspan(kHeaderSize, lzmaSize);

    return DecompressLzmaAlone(props, static_cast<uint64_t>(actualSize), stream, maxOutputBytes);
}

} // namespace slw::vfs
