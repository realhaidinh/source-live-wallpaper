#include "slw/ecs/light_style.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace slw::ecs {

namespace {

// Standard Source / Quake lightstyle tables (indices 0..11) from R_AnimateLight.
constexpr std::array<std::string_view, 12> k_builtin_patterns = {
    "m",                                                   // 0: normal
    "mmnmmommommnonmmonqnmmo",                             // 1: flicker (first variety)
    "abcdefghijklmnopqrstuvwxyzyxwvutsrqponmlkjihgfedcba", // 2: slow strong pulse
    "mmmmmaaaaammmmmaaaaaabcdefgabcdefg",                  // 3: candle (first variety)
    "mamamamamama",                                        // 4: fast strobe
    "jklmnopqrstuvwxyzyxwvutsrqponmlkj",                   // 5: gentle pulse 1
    "nmonqnmomnmomomno",                                   // 6: flicker (second variety)
    "mmmaaaabcdefgmmmmaaaammmaamm",                        // 7: candle (second variety)
    "mmmaaammmaaammmabcdefaaaammmmabcdefmmmaaaa",          // 8: candle (third variety)
    "aaaaaaaazzzzzzzz",                                    // 9: slow strobe (fourth variety)
    "mmamammmmammamamaaamammma",                           // 10: fluorescent flicker
    "abcdefghijklmnopqrrqponmlkjihgfedcba",                // 11: slow pulse not fade to black
};

} // namespace

std::string_view get_builtin_light_style_pattern(int32_t style_index) noexcept {
    if (style_index < 0 || static_cast<size_t>(style_index) >= k_builtin_patterns.size()) {
        return {};
    }
    return k_builtin_patterns[static_cast<size_t>(style_index)];
}

float evaluate_light_style(int32_t style_index, std::string_view custom_pattern, double time_sec) noexcept {

    std::string_view pattern = !custom_pattern.empty() ? custom_pattern : get_builtin_light_style_pattern(style_index);
    if (pattern.empty()) {
        return 1.0f;
    }

    const double clamped_time = (std::isfinite(time_sec) && time_sec >= 0.0) ? time_sec : 0.0;
    const uint64_t frame = static_cast<uint64_t>(std::floor(clamped_time * 10.0));
    const char ch = pattern[static_cast<size_t>(frame % static_cast<uint64_t>(pattern.size()))];
    if (ch < 'a' || ch > 'z') {
        return 1.0f;
    }
    return std::clamp(static_cast<float>(ch - 'a') / 12.0f, 0.0f, 3.0f);
}

} // namespace slw::ecs
