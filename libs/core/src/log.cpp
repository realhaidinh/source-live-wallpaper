#include "slw/core/log.hpp"
#include "slw/core/log_file.hpp"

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

constexpr uint64_t k_max_log_file_bytes = 5ull * 1024ull * 1024ull; // 5 MiB rotation cap

std::atomic<Level> g_min_level{ Level::Info };
std::mutex g_log_mutex;
std::ofstream g_log_file;
std::filesystem::path g_log_path;
uint64_t g_log_bytes_written = 0;

void rotate_log_file_locked() {
    if (g_log_path.empty()) return;
    g_log_file.close();
    std::error_code ec;
    const std::filesystem::path old_path = g_log_path.string() + ".old";
    std::filesystem::remove(old_path, ec);
    ec.clear();
    std::filesystem::rename(g_log_path, old_path, ec);
    g_log_file.open(g_log_path, std::ios::out | std::ios::trunc);
    g_log_bytes_written = 0;
}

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

bool is_enabled(Level level) noexcept {
    return static_cast<int>(level) >= static_cast<int>(g_min_level.load(std::memory_order_relaxed));
}

void set_log_file(const std::filesystem::path& path) {
    std::scoped_lock lock(g_log_mutex);
    g_log_file.close();
    g_log_path = path;
    g_log_bytes_written = 0;
    if (!g_log_path.empty()) {
        std::error_code ec;
        const auto existing_size = std::filesystem::file_size(g_log_path, ec);
        if (!ec && existing_size >= k_max_log_file_bytes) {
            rotate_log_file_locked();
        } else {
            g_log_file.open(g_log_path, std::ios::out | std::ios::app);
            g_log_bytes_written = ec ? 0u : static_cast<uint64_t>(existing_size);
        }
    }
}

void write(Level level, std::string_view message) {
    if (!is_enabled(level)) {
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
        if (g_log_bytes_written >= k_max_log_file_bytes) {
            rotate_log_file_locked();
        }
        if (g_log_file.is_open()) {
            g_log_file.write(line.data(), static_cast<std::streamsize>(line.size()));
            g_log_file.flush();
            g_log_bytes_written += static_cast<uint64_t>(line.size());
        }
    }

#ifdef _WIN32
    OutputDebugStringA(line.c_str());
#endif
}

} // namespace slw::log
