#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace slw::util {

// IEEE CRC-32 used by ZIP/VPK payloads (initial/final XOR 0xFFFFFFFF).
[[nodiscard]] uint32_t crc32_ieee(std::span<const std::byte> data) noexcept;

} // namespace slw::util
