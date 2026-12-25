#pragma once

#include "slw/core/error.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

namespace slw::util {

[[nodiscard]] constexpr char to_lower_ascii_char(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c;
}

[[nodiscard]] inline std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        c = to_lower_ascii_char(c);
    }
    return out;
}

[[nodiscard]] constexpr bool equals_ignore_case(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (to_lower_ascii_char(a[i]) != to_lower_ascii_char(b[i])) return false;
    }
    return true;
}

[[nodiscard]] constexpr bool starts_with_ignore_case(std::string_view s, std::string_view prefix) noexcept {
    if (s.size() < prefix.size()) return false;
    return equals_ignore_case(s.substr(0, prefix.size()), prefix);
}

[[nodiscard]] constexpr bool ends_with_ignore_case(std::string_view s, std::string_view suffix) noexcept {
    if (s.size() < suffix.size()) return false;
    return equals_ignore_case(s.substr(s.size() - suffix.size()), suffix);
}

[[nodiscard]] constexpr std::string_view trim_ascii(std::string_view s) noexcept {
    auto is_ws = [](char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (!s.empty() && is_ws(s.front()))
        s.remove_prefix(1);
    while (!s.empty() && is_ws(s.back()))
        s.remove_suffix(1);
    return s;
}

[[nodiscard]] constexpr bool is_all_digits(std::string_view s) noexcept {
    if (s.empty()) return false;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
    }
    return true;
}

[[nodiscard]] inline std::optional<int32_t> parse_int(std::string_view s) noexcept {
    s = trim_ascii(s);
    if (s.empty()) return std::nullopt;
    int32_t val = 0;
    const char* begin = s.data();
    const char* end = s.data() + s.size();
    const auto [ptr, ec] = std::from_chars(begin, end, val);
    if (ec != std::errc{} || ptr != end) return std::nullopt;
    return val;
}

[[nodiscard]] inline std::optional<uint32_t> parse_uint32(std::string_view s) noexcept {
    s = trim_ascii(s);
    if (s.empty() || s.front() == '-') return std::nullopt;
    uint32_t val = 0;
    const char* begin = s.data();
    const char* end = s.data() + s.size();
    const auto [ptr, ec] = std::from_chars(begin, end, val);
    if (ec != std::errc{} || ptr != end) return std::nullopt;
    return val;
}

// Locale-independent strict float parser requiring full consumption and finite result.
[[nodiscard]] inline std::optional<float> parse_float(std::string_view s) noexcept {
    s = trim_ascii(s);
    if (s.empty()) return std::nullopt;
    if (s.front() == '+') {
        s.remove_prefix(1);
        if (s.empty()) return std::nullopt;
    }
    float val = 0.0f;
    const char* begin = s.data();
    const char* end = s.data() + s.size();
    const auto [ptr, ec] = std::from_chars(begin, end, val);
    if (ec != std::errc{} || ptr != end || !std::isfinite(val)) return std::nullopt;
    return val;
}

inline void normalize_slashes_in_place(std::string& s) noexcept {
    for (char& c : s) {
        if (c == '\\') c = '/';
    }
}

// Normalizes a map name or path to "maps/<name>.bsp" (or preserves case when lowercase=false).
[[nodiscard]] inline std::string normalize_map_virtual_path(std::string_view map_name_or_path, bool lowercase = true) {
    std::string s = lowercase ? to_lower_ascii(map_name_or_path) : std::string(map_name_or_path);
    normalize_slashes_in_place(s);
    if (!ends_with_ignore_case(s, ".bsp")) {
        s += ".bsp";
    }
    if (!starts_with_ignore_case(s, "maps/")) {
        s.insert(0, "maps/");
    }
    return s;
}

[[nodiscard]] inline std::string_view strip_map_path_to_stem(std::string_view path) noexcept {
    if (starts_with_ignore_case(path, "maps/")) {
        path.remove_prefix(5);
    }
    if (ends_with_ignore_case(path, ".bsp")) {
        path.remove_suffix(4);
    }
    return path;
}

[[nodiscard]] inline bool file_exists_nothrow(const std::filesystem::path& path) noexcept {
    std::error_code ec;
    return std::filesystem::exists(path, ec) && !ec;
}

[[nodiscard]] inline Result<std::string> read_text_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    if (!ifs.is_open()) {
        return make_error(ErrorCode::IoError, "Unable to open file: {}", path.string());
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

} // namespace slw::util
