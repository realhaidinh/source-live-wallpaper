#include "slw/core/crc32.hpp"
#include "slw/core/binary_reader.hpp"

#include <array>

namespace slw::util {
namespace {

// Slicing by eight removes the byte-at-a-time dependency chain without CPU
// intrinsics, alignment requirements, or changing the archive's checksum.
constexpr auto k_crc_tables = [] {
    std::array<std::array<uint32_t, 256>, 8> tables{};
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t crc = i;
        for (uint32_t bit = 0; bit < 8u; ++bit)
            crc = (crc >> 1u) ^ ((crc & 1u) ? 0xEDB88320u : 0u);
        tables[0][i] = crc;
    }
    for (size_t slice = 1; slice < tables.size(); ++slice) {
        for (size_t i = 0; i < 256u; ++i) {
            const uint32_t crc = tables[slice - 1u][i];
            tables[slice][i] = (crc >> 8u) ^ tables[0][crc & 0xFFu];
        }
    }
    return tables;
}();

} // namespace

uint32_t crc32_ieee(std::span<const std::byte> data) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    size_t offset = 0;
    while (data.size() - offset >= 8u) {
        const uint32_t low = crc ^ read_u32_le(data, offset);
        const uint32_t high = read_u32_le(data, offset + 4u);
        crc = k_crc_tables[7][low & 0xFFu] ^ k_crc_tables[6][(low >> 8u) & 0xFFu] ^
              k_crc_tables[5][(low >> 16u) & 0xFFu] ^ k_crc_tables[4][low >> 24u] ^ k_crc_tables[3][high & 0xFFu] ^
              k_crc_tables[2][(high >> 8u) & 0xFFu] ^ k_crc_tables[1][(high >> 16u) & 0xFFu] ^
              k_crc_tables[0][high >> 24u];
        offset += 8u;
    }
    for (; offset < data.size(); ++offset)
        crc = (crc >> 8u) ^ k_crc_tables[0][(crc ^ std::to_integer<uint8_t>(data[offset])) & 0xFFu];
    return ~crc;
}

} // namespace slw::util
