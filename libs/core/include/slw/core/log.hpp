#pragma once

#include <filesystem>
#include <format>
#include <string_view>

namespace slw::log {

enum class Level {
    Debug,
    Info,
    Warn,
    Error,
};

void set_level(Level level) noexcept;
void set_log_file(const std::filesystem::path& path);
void write(Level level, std::string_view message);

template <typename... Args>
inline void debug(std::format_string<Args...> fmt, Args&&... args) {
    write(Level::Debug, std::format(fmt, std::forward<Args>(args)...));
}

template <typename... Args>
inline void info(std::format_string<Args...> fmt, Args&&... args) {
    write(Level::Info, std::format(fmt, std::forward<Args>(args)...));
}

template <typename... Args>
inline void warn(std::format_string<Args...> fmt, Args&&... args) {
    write(Level::Warn, std::format(fmt, std::forward<Args>(args)...));
}

template <typename... Args>
inline void error(std::format_string<Args...> fmt, Args&&... args) {
    write(Level::Error, std::format(fmt, std::forward<Args>(args)...));
}

} // namespace slw::log
