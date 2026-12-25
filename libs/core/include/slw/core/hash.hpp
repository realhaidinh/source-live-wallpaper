#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace slw::util {

inline constexpr uint32_t k_fnv1a_32_basis = 2166136261u;
inline constexpr uint32_t k_fnv1a_32_prime = 16777619u;
inline constexpr uint64_t k_fnv1a_64_basis = 14695981039346656037ull;
inline constexpr uint64_t k_fnv1a_64_prime = 1099511628211ull;

[[nodiscard]] constexpr uint32_t fnv1a_32_update(uint32_t hash, uint32_t word) noexcept {
    hash ^= word;
    hash *= k_fnv1a_32_prime;
    return hash;
}

[[nodiscard]] constexpr uint32_t fnv1a_32(std::span<const std::byte> bytes) noexcept {
    uint32_t h = k_fnv1a_32_basis;
    for (std::byte b : bytes) {
        h ^= static_cast<uint32_t>(std::to_integer<uint8_t>(b));
        h *= k_fnv1a_32_prime;
    }
    return h;
}

[[nodiscard]] constexpr uint64_t fnv1a_64_update(uint64_t hash, std::span<const std::byte> bytes) noexcept {
    for (std::byte b : bytes) {
        hash ^= static_cast<uint64_t>(std::to_integer<uint8_t>(b));
        hash *= k_fnv1a_64_prime;
    }
    return hash;
}

[[nodiscard]] constexpr uint64_t fnv1a_64_update(uint64_t hash, std::string_view s) noexcept {
    for (char c : s) {
        hash ^= static_cast<uint64_t>(static_cast<unsigned char>(c));
        hash *= k_fnv1a_64_prime;
    }
    return hash;
}

[[nodiscard]] constexpr uint64_t fnv1a_64_update_u64(uint64_t hash, uint64_t value) noexcept {
    for (uint32_t i = 0; i < 8u; ++i) {
        hash ^= (value >> (i * 8u)) & 0xffull;
        hash *= k_fnv1a_64_prime;
    }
    return hash;
}

[[nodiscard]] constexpr uint64_t fnv1a_64(std::span<const std::byte> bytes) noexcept {
    return fnv1a_64_update(k_fnv1a_64_basis, bytes);
}

[[nodiscard]] constexpr uint64_t fnv1a_64(std::string_view s) noexcept {
    return fnv1a_64_update(k_fnv1a_64_basis, s);
}

struct TransparentStringHash {
    using is_transparent = void;

    [[nodiscard]] size_t operator()(std::string_view sv) const noexcept { return static_cast<size_t>(fnv1a_64(sv)); }

    [[nodiscard]] size_t operator()(const std::string& s) const noexcept {
        return static_cast<size_t>(fnv1a_64(std::string_view(s)));
    }
};

} // namespace slw::util
