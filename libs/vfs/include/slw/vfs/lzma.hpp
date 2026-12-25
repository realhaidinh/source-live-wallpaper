#pragma once

#include "slw/core/error.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace slw::vfs {

inline constexpr size_t k_default_max_decompressed_bytes = 256ull * 1024ull * 1024ull; // 256 MiB

// Decompresses a raw LZMA1 stream given its 5-byte properties and expected uncompressed size.
// Reconstructs a standard 13-byte .lzma header and decodes via lzma_alone_decoder.
// Handles both streams with and without an end-of-payload marker (EOPM).
[[nodiscard]] Result<std::vector<std::byte>>
decompress_lzma_alone(std::span<const std::byte, 5> props, uint64_t expected_uncompressed_size,
                      std::span<const std::byte> compressed_stream,
                      size_t max_output_bytes = k_default_max_decompressed_bytes);

// Decompresses a ZIP Method 14 (LZMA) raw compressed payload:
//   [u16 sdkVersion][u16 propsSize == 5][5 bytes props][raw LZMA stream]
[[nodiscard]] Result<std::vector<std::byte>>
decompress_zip_method14(std::span<const std::byte> raw_method14_payload, uint64_t expected_uncompressed_size,
                        size_t max_output_bytes = k_default_max_decompressed_bytes);

// Decompresses a Source Engine BSP LZMA lump:
//   [4 bytes "LZMA"][u32 actualSize][u32 lzmaSize][5 bytes props][lzmaSize bytes stream]
[[nodiscard]] Result<std::vector<std::byte>>
decompress_source_lzma_lump(std::span<const std::byte> lump_data,
                            size_t max_output_bytes = k_default_max_decompressed_bytes);

} // namespace slw::vfs
