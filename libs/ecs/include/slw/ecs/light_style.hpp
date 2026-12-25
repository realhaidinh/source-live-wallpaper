#pragma once

#include <cstdint>
#include <string_view>

namespace slw::ecs {

// Returns the built-in Source engine lightstyle pattern for indices 0..11 (empty if out of range).
[[nodiscard]] std::string_view get_builtin_light_style_pattern(int32_t style_index) noexcept;

// Evaluates Source lightstyle modulation ('a'..'z' mapped to (ch - 'a') / 12.0f, 'm' == 1.0f) at 10 Hz.
// Returns 1.0f if pattern is empty or style_index has no valid pattern.
[[nodiscard]] float evaluate_light_style(int32_t style_index, std::string_view custom_pattern,
                                         double time_sec) noexcept;

} // namespace slw::ecs
