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

std::atomic<Level> g_minLevel{ Level::Info };
std::mutex g_logMutex;
std::ofstream g_logFile;

constexpr const char* LevelTag(Level lvl) noexcept {
    switch (lvl) {
    case Level::Debug: return "DBG";
    case Level::Info:  return "INF";
    case Level::Warn:  return "WRN";
    case Level::Error: return "ERR";
    }
    return "???";
}

} // namespace

void SetLevel(Level level) noexcept {
    g_minLevel.store(level, std::memory_order_relaxed);
}

void SetLogFile(const std::filesystem::path& path) {
    std::scoped_lock lock(g_logMutex);
    g_logFile.close();
    if (!path.empty()) {
        g_logFile.open(path, std::ios::out | std::ios::app);
    }
}

void Write(Level level, std::string_view message) {
    if (static_cast<int>(level) < static_cast<int>(g_minLevel.load(std::memory_order_relaxed))) {
        return;
    }

    const auto now = std::chrono::system_clock::now();
    const auto secs = std::chrono::floor<std::chrono::seconds>(now);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - secs).count();

    std::string line = std::format("[{:%H:%M:%S}.{:03d}] [{}] {}\n", secs, ms, LevelTag(level), message);

    std::scoped_lock lock(g_logMutex);
    std::fwrite(line.data(), 1, line.size(), stderr);
    std::fflush(stderr);

    if (g_logFile.is_open()) {
        g_logFile.write(line.data(), static_cast<std::streamsize>(line.size()));
        g_logFile.flush();
    }

#ifdef _WIN32
    OutputDebugStringA(line.c_str());
#endif
}

} // namespace slw::log
