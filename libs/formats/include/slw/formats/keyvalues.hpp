#pragma once

#include "slw/core/error.hpp"

#include <glm/vec3.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace slw::formats {

struct KvNode {
    std::string key;
    std::string value;
    std::vector<KvNode> children;
    bool is_section = false;

    // Case-insensitive child lookup (first matching key).
    [[nodiscard]] const KvNode* find_child(std::string_view child_key) const noexcept;
    [[nodiscard]] KvNode* find_child(std::string_view child_key) noexcept;

    [[nodiscard]] std::optional<std::string_view> find_string(std::string_view child_key) const noexcept;
    [[nodiscard]] std::optional<int32_t> find_int(std::string_view child_key) const noexcept;
    [[nodiscard]] std::optional<float> find_float(std::string_view child_key) const noexcept;
    [[nodiscard]] std::optional<bool> find_bool(std::string_view child_key) const noexcept;

    // Parses Source color/vector literals: "[r g b]" (0..1 floats), "{r g b}" (0..255 bytes), or "x y z".
    [[nodiscard]] std::optional<glm::vec3> find_color_or_vec3(std::string_view child_key) const noexcept;

    // Upsert (for Patch "insert"): overwrites existing key or appends if missing; merges sections recursively.
    void merge_insert(const KvNode& src);

    // Replace-if-present (for Patch "replace"): updates keys that already exist; recurses into matching sections.
    void merge_replace(const KvNode& src);
};

// Parses a Valve KeyValues1 document (e.g. VMT).
// Preserves literal backslashes inside quoted strings (Source Engine VMT convention).
// Guards against excessive nesting depth for untrusted/fuzzed input.
[[nodiscard]] Result<KvNode> parse_key_values(std::string_view text, uint32_t max_depth = 64);

// Parses a Valve KeyValues1 document containing zero or more sibling root sections
// (e.g. soundscripts, soundscapes, manifests).
[[nodiscard]] Result<std::vector<KvNode>> parse_key_values_multi(std::string_view text, uint32_t max_depth = 64);

} // namespace slw::formats
