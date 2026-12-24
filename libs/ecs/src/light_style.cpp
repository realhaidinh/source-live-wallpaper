#include "slw/ecs/light_style.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace slw::ecs {

namespace {

// Standard Source / Quake lightstyle tables (indices 0..11) from R_AnimateLight.
constexpr std::array<std::string_view, 12> kBuiltinPatterns = {
    "m",                                                // 0: normal
    "mmnmmommommnonmmonqnmmo",                          // 1: flicker (first variety)
    "abcdefghijklmnopqrstuvwxyzyxwvutsrqponmlkjihgfedcba", // 2: slow strong pulse
    "mmmmmaaaaammmmmaaaaaabcdefgabcdefg",               // 3: candle (first variety)
    "mamamamamama",                                     // 4: fast strobe
    "jklmnopqrstuvwxyzyxwvutsrqponmlkj",                // 5: gentle pulse 1
    "nmonqnmomnmomomno",                                // 6: flicker (second variety)
    "mmmaaaabcdefgmmmmaaaammmaamm",                     // 7: candle (second variety)
    "mmmaaammmaaammmabcdefaaaammmmabcdefmmmaaaa",       // 8: candle (third variety)
    "aaaaaaaazzzzzzzz",                                 // 9: slow strobe (fourth variety)
    "mmamammmmammamamaaamammma",                        // 10: fluorescent flicker
    "abcdefghijklmnopqrrqponmlkjihgfedcba",             // 11: slow pulse not fade to black
};

} // namespace

std::string_view GetBuiltinLightStylePattern(int32_t styleIndex) noexcept {
    if (styleIndex < 0 || static_cast<size_t>(styleIndex) >= kBuiltinPatterns.size()) {
        return {};
    }
    return kBuiltinPatterns[static_cast<size_t>(styleIndex)];
}

float EvaluateLightStyle(
    int32_t styleIndex,
    std::string_view customPattern,
    double timeSec) noexcept {

    std::string_view pattern = !customPattern.empty()
                                   ? customPattern
                                   : GetBuiltinLightStylePattern(styleIndex);
    if (pattern.empty()) {
        return 1.0f;
    }

    const double clampedTime = (std::isfinite(timeSec) && timeSec >= 0.0) ? timeSec : 0.0;
    const uint64_t frame = static_cast<uint64_t>(std::floor(clampedTime * 10.0));
    const char ch = pattern[static_cast<size_t>(frame % static_cast<uint64_t>(pattern.size()))];
    if (ch < 'a' || ch > 'z') {
        return 1.0f;
    }
    return std::clamp(static_cast<float>(ch - 'a') / 12.0f, 0.0f, 3.0f);
}

} // namespace slw::ecs
