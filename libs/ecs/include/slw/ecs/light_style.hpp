#pragma once

#include <cstdint>
#include <string_view>

namespace slw::ecs {

// Returns the built-in Source engine lightstyle pattern for indices 0..11 (empty if out of range).
[[nodiscard]] std::string_view GetBuiltinLightStylePattern(int32_t styleIndex) noexcept;

// Evaluates Source lightstyle modulation ('a'..'z' mapped to (ch - 'a') / 12.0f, 'm' == 1.0f) at 10 Hz.
// Returns 1.0f if pattern is empty or styleIndex has no valid pattern.
[[nodiscard]] float EvaluateLightStyle(
    int32_t styleIndex,
    std::string_view customPattern,
    double timeSec) noexcept;

} // namespace slw::ecs
