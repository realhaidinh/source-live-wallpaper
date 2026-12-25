#include "slw/core/log.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <mutex>

#ifdef _WIN32
#include <windows.h>
#endif

namespace slw::log {

namespace {

std::atomic<Level> g_min_level{ Level::Info };
std::mutex g_log_mutex;
std::ofstream g_log_file;

constexpr const char* level_tag(Level lvl) noexcept {
    switch (lvl) {
    case Level::Debug:
        return "DBG";
    case Level::Info:
        return "INF";
    case Level::Warn:
        return "WRN";
    case Level::Error:
        return "ERR";
    }
    return "???";
}

} // namespace

void set_level(Level level) noexcept {
    g_min_level.store(level, std::memory_order_relaxed);
}

void set_log_file(const std::filesystem::path& path) {
    std::scoped_lock lock(g_log_mutex);
    g_log_file.close();
    if (!path.empty()) {
        g_log_file.open(path, std::ios::out | std::ios::app);
    }
}

void write(Level level, std::string_view message) {
    if (static_cast<int>(level) < static_cast<int>(g_min_level.load(std::memory_order_relaxed))) {
        return;
    }

    const auto now = std::chrono::system_clock::now();
    const auto secs = std::chrono::floor<std::chrono::seconds>(now);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - secs).count();

    std::string line = std::format("[{:%H:%M:%S}.{:03d}] [{}] {}\n", secs, ms, level_tag(level), message);

    std::scoped_lock lock(g_log_mutex);
    std::fwrite(line.data(), 1, line.size(), stderr);
    std::fflush(stderr);

    if (g_log_file.is_open()) {
        g_log_file.write(line.data(), static_cast<std::streamsize>(line.size()));
        g_log_file.flush();
    }

#ifdef _WIN32
    OutputDebugStringA(line.c_str());
#endif
}

} // namespace slw::log
