#pragma once

#include "slw/audio/audio_engine.hpp"
#include "slw/core/config.hpp"
#include "slw/core/error.hpp"
#include "slw/core/pause_state.hpp"
#include "slw/core/thread_pool.hpp"
#include "slw/formats/vcd.hpp"
#include "slw/host/desktop_host.hpp"
#include "slw/scene/scene_builder.hpp"
#include "slw/scene/scene_cache.hpp"
#include "slw/scene/scene_ir.hpp"
#include "slw/sim/nav_collision.hpp"
#include "slw/sim/sim_snapshot.hpp"
#include "slw/sim/sim_thread.hpp"
#include "slw/sim/triple_buffer.hpp"
#include "slw/vfs/vfs.hpp"

#include <windows.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace slw::daemon {

inline constexpr uint32_t k_max_device_lost_retries = 3;
inline constexpr uint32_t k_frames_to_reset_retries = 60;
inline constexpr uint32_t k_max_smoke_test_seconds = 86400;
inline constexpr uint32_t k_default_idle_pause_release_seconds = 30;
inline constexpr UINT_PTR k_smoke_test_timer_id = 9001;
inline constexpr wchar_t k_single_instance_mutex[] = L"Local\\SlwDaemonSingleInstance";

struct DaemonCliOptions {
    std::filesystem::path config_path;
    std::string map_override;
    std::optional<uint32_t> fps_override;
    std::wstring ipc_pipe_override;
    uint32_t smoke_test_seconds = 0;
    uint32_t idle_pause_release_seconds = k_default_idle_pause_release_seconds;
    bool ignore_occlusion = false;
    bool reinit_test = false; // Verifies VkDeviceContext initialize -> shutdown -> initialize cycle cleanly
    bool disable_cache = false;
};


struct ResolvedBaseGame {
    std::string game_id;
    std::filesystem::path game_dir;
    bool via_auto_detect = false;
};


struct DaemonSharedState {
    std::mutex mutex;
    std::condition_variable cv;
    std::condition_variable ack_cv;

    bool shutdown_requested = false;
    bool gpu_release_requested = false;
    bool gpu_released_ack = false;
    bool reattach_pending = false;
    bool monitor_switch_pending = false;
    bool reload_from_disk_pending = false;
    bool display_resize_pending = false;
    bool config_reload_pending = false;
    bool async_load_ready = false;

    HWND wallpaper_hwnd = nullptr;
    uint32_t width = 0;
    uint32_t height = 0;
    slw::host::MonitorRect monitor_rect{};

    slw::Config config;
    std::filesystem::path shader_dir;
    uint32_t idle_pause_release_seconds = k_default_idle_pause_release_seconds;

    slw::PauseState pause_state;

    uint64_t total_frames_rendered = 0;
    uint64_t total_device_lost_recoveries = 0;
    uint32_t last_draw_calls = 0;
    double last_avg_frame_cpu_ms = 0.0;
    double last_max_frame_cpu_ms = 0.0;
    double last_avg_rec_cpu_ms = 0.0;
    double last_max_rec_cpu_ms = 0.0;
    double last_measured_fps = 0.0;
    float last_load_ms = 0.0f;
    bool last_load_cache_hit = false;
    std::string loaded_map_name;
    std::string loaded_game_id;
    std::string loaded_game_dir;
    std::string active_monitor_name;
    std::string desktop_mode_name;
    std::vector<std::string> available_maps;
    slw::sim::SimThread* active_sim_thread = nullptr; // Guarded by mutex; null when stopped
};

struct AsyncLoadResult {
    uint64_t generation = 0;
    slw::Config config;
    slw::Result<slw::scene::WorldScene> scene_res = slw::make_error(slw::ErrorCode::IoError, "Not loaded");
    slw::sim::NavCollisionBvh nav_bvh;
    std::vector<std::string> surface_names;
    std::vector<std::pair<std::string, slw::formats::ParsedVcdScene>> vcd_scenes;
    slw::audio::PreparedMapAudioPtr prepared_audio;
    slw::scene::SceneCacheStats cache_stats{};
    std::filesystem::path pending_cache_path;
    slw::scene::SceneBuildOptions pending_cache_options{};
    std::optional<std::vector<std::string>> available_maps;
    std::string mounted_game_id;
    std::string mounted_cfg_game;
    std::filesystem::path mounted_game_dir;
    bool mounted_via_auto_detect = false;
    float load_ms = 0.0f;
};

// Dedicated Loader thread (Spec v3.1 Section 2 & 8.1):
// Orchestrates cold/cached map loading + NavCollisionBvh construction off the Render thread


std::filesystem::path exe_directory();
std::filesystem::path resolve_config_path();
std::filesystem::path resolve_cache_dir(const slw::Config& cfg);
std::string normalize_path_key(const std::filesystem::path& path);
slw::Result<ResolvedBaseGame> resolve_base_game_dir(const slw::Config& cfg);
std::string sanitize_cache_token(std::string_view raw, std::string_view fallback);
std::string make_namespaced_cache_key(std::string_view game_id, std::string_view map_name);
void launch_settings_ui(slw::host::TrayWatcherWindow& tray);
std::filesystem::path resolve_shader_dir();
std::wstring utf8_to_wide(std::string_view utf8);
double query_working_set_mb() noexcept;
bool is_recoverable_gpu_error(slw::ErrorCode code) noexcept;
slw::Config load_or_default_config(const std::filesystem::path& path);

class AsyncMapLoader {
public:
    using ReadyCallback = std::function<void()>;

    AsyncMapLoader(slw::ThreadPool* pool, ReadyCallback on_ready, slw::audio::AudioEngine* audio = nullptr)
        : m_pool(pool), m_on_ready(std::move(on_ready)), m_audio(audio) {}

    ~AsyncMapLoader() { stop(); }

    AsyncMapLoader(const AsyncMapLoader&) = delete;
    AsyncMapLoader& operator=(const AsyncMapLoader&) = delete;

    uint64_t enqueue(const slw::Config& cfg) {
        uint64_t gen = 0;
        {
            std::scoped_lock lock(m_mutex);
            if (m_active_cancel) m_active_cancel->store(true, std::memory_order_release);
            if (!m_thread.joinable()) {
                m_thread = std::jthread([this](std::stop_token st) { run(st); });
            }
            gen = ++m_generation;
            auto tok = std::make_shared<std::atomic<bool>>(false);
            m_pending = Request{ gen, cfg, std::move(tok) };
            m_completed.reset();
        }
        m_cv.notify_one();
        return gen;
    }

    void cancel() {
        std::scoped_lock lock(m_mutex);
        if (m_active_cancel) m_active_cancel->store(true, std::memory_order_release);
        if (m_pending && m_pending->cancel) m_pending->cancel->store(true, std::memory_order_release);
        ++m_generation;
        m_pending.reset();
        m_completed.reset();
    }

    void stop() {
        cancel();
        if (m_thread.joinable()) {
            m_thread.request_stop();
            m_cv.notify_all();
            m_thread.join();
        }
        cancel();
    }

    [[nodiscard]] bool has_pending_or_active() const noexcept {
        std::scoped_lock lock(m_mutex);
        return m_pending.has_value() || m_active;
    }

    [[nodiscard]] std::optional<AsyncLoadResult> take_completed() {
        std::scoped_lock lock(m_mutex);
        if (!m_completed.has_value()) return std::nullopt;
        if (m_completed->generation != m_generation) {
            m_completed.reset();
            return std::nullopt;
        }
        std::optional<AsyncLoadResult> out = std::move(m_completed);
        m_completed.reset();
        return out;
    }

    // Synchronous helper used only by --reinit-test (runs directly on the calling thread).
    [[nodiscard]] AsyncLoadResult load_sync(const slw::Config& cfg) {
        auto tok = std::make_shared<std::atomic<bool>>(false);
        return execute_load(0u, cfg, tok.get());
    }

private:
    struct Request {
        uint64_t generation = 0;
        slw::Config config;
        std::shared_ptr<std::atomic<bool>> cancel;
    };


    slw::VoidResult ensure_vfs_mounted(const slw::Config& cfg, std::optional<std::vector<std::string>>& out_maps,
                                       std::string& out_resolved_map, std::string& out_game_id);
    AsyncLoadResult execute_load(uint64_t gen, const slw::Config& cfg, std::atomic<bool>* cancel_flag);
    void run(std::stop_token st);

    slw::ThreadPool* m_pool = nullptr;
    ReadyCallback m_on_ready;
    slw::audio::AudioEngine* m_audio = nullptr;

    // Owned exclusively by the Loader thread (or sync caller when stopped).
    slw::vfs::FileSystem m_vfs;
    std::string m_base_game_id;
    std::string m_last_cfg_game;
    std::filesystem::path m_last_cfg_game_dir;
    std::filesystem::path m_base_game_dir;
    std::filesystem::path m_enumerated_base_dir;
    std::filesystem::path m_mounted_game_dir;
    slw::formats::ScenesImage m_scenes_image;
    std::filesystem::path m_scenes_image_dir;
    std::shared_ptr<std::atomic<bool>> m_active_cancel;
    bool m_mounted_via_auto_detect = false;

    mutable std::mutex m_mutex;
    std::condition_variable_any m_cv;
    uint64_t m_generation = 0;
    std::optional<Request> m_pending;
    std::optional<AsyncLoadResult> m_completed;
    bool m_active = false;
    std::jthread m_thread;
};


void run_render_thread(DaemonSharedState& shared, slw::host::TrayWatcherWindow& tray,
                       slw::audio::AudioEngine& audio_engine);
int run_reinit_verification_test(slw::host::IDesktopHost& desktop_host, const std::filesystem::path& shader_dir,
                                 const slw::Config& cfg);

} // namespace slw::daemon
