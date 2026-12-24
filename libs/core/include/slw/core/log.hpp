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

void SetLevel(Level level) noexcept;
void SetLogFile(const std::filesystem::path& path);
void Write(Level level, std::string_view message);

template <typename... Args>
inline void Debug(std::format_string<Args...> fmt, Args&&... args) {
    Write(Level::Debug, std::format(fmt, std::forward<Args>(args)...));
}

template <typename... Args>
inline void Info(std::format_string<Args...> fmt, Args&&... args) {
    Write(Level::Info, std::format(fmt, std::forward<Args>(args)...));
}

template <typename... Args>
inline void Warn(std::format_string<Args...> fmt, Args&&... args) {
    Write(Level::Warn, std::format(fmt, std::forward<Args>(args)...));
}

template <typename... Args>
inline void Error(std::format_string<Args...> fmt, Args&&... args) {
    Write(Level::Error, std::format(fmt, std::forward<Args>(args)...));
}

} // namespace slw::log
