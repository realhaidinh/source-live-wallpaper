#pragma once

#include "slw/core/error.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace slw::vfs {

inline constexpr size_t kDefaultMaxDecompressedBytes = 256ull * 1024ull * 1024ull; // 256 MiB

// Decompresses a raw LZMA1 stream given its 5-byte properties and expected uncompressed size.
// Reconstructs a standard 13-byte .lzma header and decodes via lzma_alone_decoder.
// Handles both streams with and without an end-of-payload marker (EOPM).
[[nodiscard]] Result<std::vector<std::byte>> DecompressLzmaAlone(
    std::span<const std::byte, 5> props,
    uint64_t expectedUncompressedSize,
    std::span<const std::byte> compressedStream,
    size_t maxOutputBytes = kDefaultMaxDecompressedBytes);

// Decompresses a ZIP Method 14 (LZMA) raw compressed payload:
//   [u16 sdkVersion][u16 propsSize == 5][5 bytes props][raw LZMA stream]
[[nodiscard]] Result<std::vector<std::byte>> DecompressZipMethod14(
    std::span<const std::byte> rawMethod14Payload,
    uint64_t expectedUncompressedSize,
    size_t maxOutputBytes = kDefaultMaxDecompressedBytes);

// Decompresses a Source Engine BSP LZMA lump:
//   [4 bytes "LZMA"][u32 actualSize][u32 lzmaSize][5 bytes props][lzmaSize bytes stream]
[[nodiscard]] Result<std::vector<std::byte>> DecompressSourceLzmaLump(
    std::span<const std::byte> lumpData,
    size_t maxOutputBytes = kDefaultMaxDecompressedBytes);

} // namespace slw::vfs
