#include "slw/audio/audio_engine.hpp"
#include "slw/core/config.hpp"
#include "slw/core/file_util.hpp"
#include "slw/core/log.hpp"
#include "slw/core/log_file.hpp"
#include "slw/core/map_override.hpp"
#include "slw/core/math.hpp"
#include "slw/core/pause_state.hpp"
#include "slw/core/string_util.hpp"
#include "slw/core/thread_pool.hpp"
#include "slw/formats/bsp.hpp"
#include "slw/formats/vcd.hpp"
#include "slw/formats/vmt.hpp"
#include "slw/host/audio_mute_watcher.hpp"
#include "slw/host/desktop_host.hpp"
#include "slw/ipc/pipe_win32.hpp"
#include "slw/ipc/protocol.hpp"
#include "slw/renderer/renderer.hpp"
#include "slw/rhi/vulkan/vk_device.hpp"
#include "slw/scene/scene_builder.hpp"
#include "slw/scene/scene_cache.hpp"
#include "slw/sim/sim_thread.hpp"
#include "slw/sim/sim_world.hpp"
#include "slw/sim/snapshot_interpolation.hpp"
#include "slw/sim/triple_buffer.hpp"
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"
#include "slw_shader_dir.hpp"

#include <windows.h>

#include <psapi.h>
#include <shellapi.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

constexpr uint32_t k_max_device_lost_retries = 3;
constexpr uint32_t k_frames_to_reset_retries = 60;
constexpr uint32_t k_max_smoke_test_seconds = 86400;
constexpr uint32_t k_default_idle_pause_release_seconds = 30;
constexpr UINT_PTR k_smoke_test_timer_id = 9001;
constexpr wchar_t k_single_instance_mutex[] = L"Local\\SlwDaemonSingleInstance";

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

std::filesystem::path exe_directory() {
    wchar_t exe_path[MAX_PATH]{};
    GetModuleFileNameW(nullptr, exe_path, MAX_PATH);
    return std::filesystem::path(exe_path).parent_path();
}

std::filesystem::path resolve_config_path() {
    return exe_directory() / "slw.toml";
}

std::filesystem::path resolve_cache_dir(const slw::Config& cfg) {
    if (!cfg.cache_dir.empty()) {
        return cfg.cache_dir;
    }
    return exe_directory() / "cache";
}

struct ResolvedBaseGame {
    std::string game_id;
    std::filesystem::path game_dir;
    bool via_auto_detect = false;
};

std::string normalize_path_key(const std::filesystem::path& path) {
    std::error_code ec;
    std::filesystem::path p = std::filesystem::weakly_canonical(path, ec);
    if (ec || p.empty()) {
        p = path.lexically_normal();
    }
    std::string s = slw::util::to_lower_ascii(p.generic_string());
    while (s.size() > 1u && s.back() == '/') {
        if (s.size() == 3u && s[1] == ':') break;
        s.pop_back();
    }
    return s;
}

slw::Result<ResolvedBaseGame> resolve_base_game_dir(const slw::Config& cfg) {
    if (!cfg.game_dir.empty()) {
        const std::string target_key = normalize_path_key(cfg.game_dir);
        std::string inferred_id = "custom";
        for (const auto& g : slw::vfs::discover_installed_games()) {
            if (normalize_path_key(g.game_dir) == target_key) {
                inferred_id = g.id;
                break;
            }
        }
        return ResolvedBaseGame{ std::move(inferred_id), cfg.game_dir, false };
    }
    if (!cfg.game.empty()) {
        auto found = slw::vfs::find_game_dir(cfg.game);
        if (!found) return std::unexpected(found.error());
        return ResolvedBaseGame{ slw::util::to_lower_ascii(cfg.game), std::move(*found), true };
    }
    const auto games = slw::vfs::discover_installed_games();
    for (const auto& g : games) {
        if (slw::util::equals_ignore_case(g.id, "hl2")) {
            return ResolvedBaseGame{ g.id, g.game_dir, true };
        }
    }
    if (!games.empty()) {
        return ResolvedBaseGame{ games.front().id, games.front().game_dir, true };
    }
    auto fallback = slw::vfs::find_hl2_game_dir();
    if (!fallback) return std::unexpected(fallback.error());
    return ResolvedBaseGame{ "hl2", std::move(*fallback), true };
}

std::string sanitize_cache_token(std::string_view raw, std::string_view fallback) {
    std::string lower = slw::util::to_lower_ascii(raw);
    std::string out;
    out.reserve(lower.size());
    for (char c : lower) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) out = std::string(fallback);
    return out;
}

std::string make_namespaced_cache_key(std::string_view game_id, std::string_view map_name) {
    std::string map_norm = slw::util::to_lower_ascii(map_name);
    slw::util::normalize_slashes_in_place(map_norm);
    const std::string_view map_stem = slw::util::strip_map_path_to_stem(map_norm);
    return sanitize_cache_token(game_id, "custom") + "__" + sanitize_cache_token(map_stem, "unnamed");
}

void launch_settings_ui(slw::host::TrayWatcherWindow& tray) {
    const std::filesystem::path ui_exe = exe_directory() / "slw-ui.exe";
    if (!slw::util::file_exists_nothrow(ui_exe)) {
        slw::log::warn("Unable to launch slw-ui: '{}' not found", ui_exe.string());
        tray.show_balloon(L"Source Live Wallpaper", L"slw-ui.exe was not found next to slw-daemon.exe.", true);
        return;
    }
    std::wstring cmd_line = L"\"" + ui_exe.wstring() + L"\"";
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(ui_exe.c_str(), cmd_line.data(), nullptr, nullptr, FALSE, 0, nullptr, exe_directory().c_str(),
                        &si, &pi)) {
        slw::log::warn("CreateProcessW for slw-ui.exe failed (Win32 error {})", GetLastError());
        tray.show_balloon(L"Source Live Wallpaper", L"Failed to launch slw-ui.exe.", true);
        return;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    slw::log::info("Launched slw-ui.exe (pid={})", pi.dwProcessId);
}

std::filesystem::path resolve_shader_dir() {
    const std::filesystem::path portable = exe_directory() / "shaders";
    if (slw::util::file_exists_nothrow(portable / "world_vs.spv")) {
        return portable;
    }
    return std::filesystem::path(k_slw_shader_dir);
}

std::wstring utf8_to_wide(std::string_view utf8) {
    if (utf8.empty()) return {};
    const int needed = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    if (needed <= 0) return {};
    std::wstring out(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), out.data(), needed);
    return out;
}

double query_working_set_mb() noexcept {
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return 0.0;
    }
    return static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0);
}

bool is_recoverable_gpu_error(slw::ErrorCode code) noexcept {
    return code == slw::ErrorCode::DeviceLost || code == slw::ErrorCode::SurfaceLost;
}

slw::Config load_or_default_config(const std::filesystem::path& path) {
    if (!slw::util::file_exists_nothrow(path)) {
        slw::log::info("Config '{}' not found; using built-in defaults", path.string());
        return slw::Config{};
    }
    auto res = slw::load_config_file(path);
    if (!res) {
        slw::log::warn("Failed to load config ({}): {}; falling back to defaults",
                       slw::error_code_name(res.error().code), res.error().message);
        return slw::Config{};
    }
    return *res;
}

DaemonCliOptions parse_command_line() {
    DaemonCliOptions opt{};
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv) return opt;

    auto to_utf8 = [](LPCWSTR ws) -> std::string {
        if (!ws) return {};
        const int needed = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
        if (needed <= 1) return {};
        std::string s(static_cast<size_t>(needed - 1), '\0');
        WideCharToMultiByte(CP_UTF8, 0, ws, -1, s.data(), needed, nullptr, nullptr);
        return s;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = to_utf8(argv[i]);
        if (arg == "--config") {
            if (i + 1 >= argc) {
                slw::log::warn("Missing value for --config");
                continue;
            }
            opt.config_path = argv[++i];
        } else if (arg == "--map") {
            if (i + 1 >= argc) {
                slw::log::warn("Missing value for --map");
                continue;
            }
            opt.map_override = to_utf8(argv[++i]);
        } else if (arg == "--fps-cap") {
            if (i + 1 >= argc) {
                slw::log::warn("Missing value for --fps-cap");
                continue;
            }
            if (const auto f = slw::util::parse_uint32(to_utf8(argv[++i])); f && (*f == 30 || *f == 60)) {
                opt.fps_override = *f;
            } else {
                slw::log::warn("Ignoring invalid --fps-cap value (expected 30 or 60)");
            }
        } else if (arg == "--smoke-test") {
            if (i + 1 >= argc) {
                slw::log::warn("Missing value for --smoke-test");
                continue;
            }
            if (const auto sec = slw::util::parse_uint32(to_utf8(argv[++i]))) {
                opt.smoke_test_seconds = std::min(*sec, k_max_smoke_test_seconds);
            } else {
                slw::log::warn("Ignoring invalid --smoke-test duration");
            }
        } else if (arg == "--ignore-occlusion") {
            opt.ignore_occlusion = true;
        } else if (arg == "--reinit-test") {
            opt.reinit_test = true;
        } else if (arg == "--no-cache") {
            opt.disable_cache = true;
        } else if (arg == "--pause-release-sec") {
            if (i + 1 >= argc) {
                slw::log::warn("Missing value for --pause-release-sec");
                continue;
            }
            if (const auto sec = slw::util::parse_uint32(to_utf8(argv[++i]))) {
                opt.idle_pause_release_seconds = std::min(*sec, k_max_smoke_test_seconds);
            } else {
                slw::log::warn("Ignoring invalid --pause-release-sec value");
            }
        } else if (arg == "--ipc-pipe") {
            if (i + 1 >= argc) {
                slw::log::warn("Missing value for --ipc-pipe");
                continue;
            }
            opt.ipc_pipe_override = argv[++i];
        } else {
            slw::log::warn("Ignoring unknown argument '{}'", arg);
        }
    }

    LocalFree(argv);
    return opt;
}

class HighResFrameTimer {
public:
    HighResFrameTimer() {
#ifdef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
        m_timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
#endif
        if (!m_timer) {
            m_timer = CreateWaitableTimerW(nullptr, FALSE, nullptr);
        }
    }

    ~HighResFrameTimer() {
        if (m_timer) CloseHandle(m_timer);
    }

    HighResFrameTimer(const HighResFrameTimer&) = delete;
    HighResFrameTimer& operator=(const HighResFrameTimer&) = delete;

    void wait_until(std::chrono::steady_clock::time_point target_time) const {
        const auto now = std::chrono::steady_clock::now();
        if (target_time <= now) return;

        const auto remaining_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(target_time - now).count();
        if (m_timer) {
            if (remaining_ns <= 200'000) return; // Avoid Sleep(1) oversleeping on sub-0.2 ms tails.
            // Negative value in 100-ns intervals = relative wait.
            LARGE_INTEGER due{};
            due.QuadPart = -(remaining_ns / 100);
            if (SetWaitableTimer(m_timer, &due, 0, nullptr, nullptr, FALSE)) {
                WaitForSingleObject(m_timer, INFINITE);
                return;
            }
        }
        const DWORD ms = static_cast<DWORD>(std::max<int64_t>(1, remaining_ns / 1'000'000));
        Sleep(ms);
    }

private:
    HANDLE m_timer = nullptr;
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
// and dispatches Background jobs onto the shared ThreadPool without blocking live frames.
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
                                       std::string& out_resolved_map, std::string& out_game_id) {
        const std::string req_game = slw::util::to_lower_ascii(cfg.game);
        const bool selection_changed = m_base_game_dir.empty() || cfg.game_dir != m_last_cfg_game_dir ||
                                       req_game != m_last_cfg_game;
        if (selection_changed) {
            auto resolved_base = resolve_base_game_dir(cfg);
            if (!resolved_base) return std::unexpected(resolved_base.error());
            m_base_game_dir = std::move(resolved_base->game_dir);
            m_base_game_id = std::move(resolved_base->game_id);
            m_mounted_via_auto_detect = resolved_base->via_auto_detect;
            m_last_cfg_game = req_game;
            m_last_cfg_game_dir = cfg.game_dir;
        }

        const auto resolved = slw::vfs::resolve_map_game_dir(m_base_game_dir, cfg.map);
        out_resolved_map = resolved.map_name;
        out_game_id = m_base_game_id;

        const bool base_changed = (m_base_game_dir != m_enumerated_base_dir);

        if (resolved.game_dir != m_mounted_game_dir || m_vfs.game_mount_count() == 0) {
            m_vfs.clear_game_mounts();
            if (auto r = m_vfs.mount_game_directory(resolved.game_dir); !r) {
                return r;
            }
            m_mounted_game_dir = resolved.game_dir;
        }

        if (base_changed) {
            m_enumerated_base_dir = m_base_game_dir;
            out_maps = slw::vfs::list_available_maps(m_base_game_dir);
        }
        return {};
    }

    AsyncLoadResult execute_load(uint64_t gen, const slw::Config& cfg, std::atomic<bool>* cancel_flag) {
        AsyncLoadResult result{};
        result.generation = gen;
        result.config = cfg;

        const auto load_start = std::chrono::steady_clock::now();
        std::string resolved_map_name;
        std::string active_game_id;
        if (auto r = ensure_vfs_mounted(cfg, result.available_maps, resolved_map_name, active_game_id); !r) {
            result.scene_res = std::unexpected(r.error());
            return result;
        }
        result.mounted_game_id = active_game_id;
        result.mounted_game_dir = m_base_game_dir;
        result.mounted_via_auto_detect = m_mounted_via_auto_detect;

        struct PakfileUnmountGuard {
            slw::vfs::FileSystem& vfs;
            ~PakfileUnmountGuard() { vfs.unmount_pakfile(); }
        } pak_guard{ m_vfs };

        slw::scene::SceneBuildOptions build_opts{};
        build_opts.thread_pool = m_pool;
        // Audio uses tagged BSP face fans, which can differ from the
        // tessellated solids used for probes. Only share identical inputs.
        if (!m_audio) build_opts.solid_world_bvh = &result.nav_bvh;

        const std::filesystem::path cache_dir = cfg.enable_disk_cache ? resolve_cache_dir(cfg) : std::filesystem::path{};
        const std::string cache_key = make_namespaced_cache_key(active_game_id, cfg.map);
        result.scene_res =
            cfg.enable_disk_cache
                ? slw::scene::load_world_scene_cached(m_vfs, resolved_map_name, cache_dir, build_opts,
                                                      &result.cache_stats, cache_key, /*write_on_miss=*/false)
                : slw::scene::load_world_scene_from_vfs(m_vfs, resolved_map_name, build_opts);
        if (result.scene_res && cfg.enable_disk_cache && !result.cache_stats.cache_hit && !cache_dir.empty()) {
            result.pending_cache_path = slw::scene::scene_cache_path_for_map(cache_dir, cache_key);
            result.pending_cache_options = build_opts;
            result.pending_cache_options.thread_pool = nullptr;
            result.pending_cache_options.solid_world_bvh = nullptr;
        }

        if (result.scene_res) {
            // Load BSP once if needed for surface-aware footsteps and/or Steam Audio acoustic geometry
            std::optional<slw::formats::BspFile> map_bsp;
            if (m_audio) {
                const std::string bsp_vpath = slw::util::normalize_map_virtual_path(resolved_map_name);
                if (auto bsp_file = m_vfs.read_file(bsp_vpath)) {
                    if (auto parsed = slw::formats::parse_bsp(bsp_file->data)) {
                        map_bsp = std::move(*parsed);
                    }
                }
            }

            // Build NavCollisionBvh with per-triangle $surfaceprop indices for surface-aware footsteps
            std::vector<glm::vec3> col_pos;
            std::vector<uint32_t> col_idx;
            std::vector<uint16_t> col_surfs;
            result.surface_names.push_back("default");
            if (map_bsp && !map_bsp->models.empty()) {
                std::unordered_map<std::string, uint16_t, slw::util::TransparentStringHash, std::equal_to<>> surf_map;
                surf_map.emplace("default", uint16_t{ 0u });
                std::unordered_map<std::string, uint16_t, slw::util::TransparentStringHash, std::equal_to<>> mat_surf;
                const auto& wm = map_bsp->models[0];
                const uint32_t f0 = static_cast<uint32_t>(std::max(0, wm.first_face));
                const uint32_t fn = static_cast<uint32_t>(std::max(0, wm.num_faces));
                std::vector<glm::vec3> fverts;
                for (uint32_t fi = 0; fi < fn; ++fi) {
                    const uint32_t idx = f0 + fi;
                    if (idx >= map_bsp->faces.size()) break;
                    const auto& face = map_bsp->faces[idx];
                    if (face.num_edges < 3 || face.first_edge < 0) continue;
                    const std::string_view mname = map_bsp->get_face_material_name(face);
                    uint16_t sidx = 0u;
                    if (!mname.empty()) {
                        const std::string ml = slw::util::to_lower_ascii(mname);
                        if (auto it = mat_surf.find(ml); it != mat_surf.end()) {
                            sidx = it->second;
                        } else {
                            if (auto vmt = slw::formats::load_and_resolve_vmt(m_vfs, ml, 4u);
                                vmt && !vmt->surface_prop.empty()) {
                                auto sit = surf_map.find(vmt->surface_prop);
                                if (sit == surf_map.end() && result.surface_names.size() < 65535u) {
                                    sidx = static_cast<uint16_t>(result.surface_names.size());
                                    surf_map.emplace(vmt->surface_prop, sidx);
                                    result.surface_names.push_back(vmt->surface_prop);
                                } else if (sit != surf_map.end()) {
                                    sidx = sit->second;
                                }
                            }
                            mat_surf.emplace(ml, sidx);
                        }
                    }
                    fverts.clear();
                    for (int32_t e = 0; e < face.num_edges; ++e) {
                        const size_t sei = static_cast<size_t>(face.first_edge) + static_cast<size_t>(e);
                        if (sei >= map_bsp->surf_edges.size()) break;
                        const int32_t se = map_bsp->surf_edges[sei];
                        const size_t ei =
                            (se >= 0) ? static_cast<size_t>(se) : static_cast<size_t>(-static_cast<int64_t>(se));
                        if (ei >= map_bsp->edges.size()) break;
                        const uint16_t vi = (se >= 0) ? map_bsp->edges[ei].v0 : map_bsp->edges[ei].v1;
                        if (vi >= map_bsp->vertices.size()) break;
                        fverts.push_back(map_bsp->vertices[vi]);
                    }
                    if (fverts.size() < 3u) continue;
                    const uint32_t base_v = static_cast<uint32_t>(col_pos.size());
                    for (const auto& p : fverts) col_pos.push_back(p);
                    for (uint32_t k = 1u; k + 1u < static_cast<uint32_t>(fverts.size()); ++k) {
                        col_idx.push_back(base_v);
                        col_idx.push_back(base_v + k);
                        col_idx.push_back(base_v + k + 1u);
                        col_surfs.push_back(sidx);
                    }
                }
            }
            if (!col_idx.empty()) {
                result.nav_bvh.build(col_pos, col_idx, col_surfs);
            } else if (!build_opts.solid_world_bvh) {
                slw::scene::build_solid_world_bvh(*result.scene_res, result.nav_bvh);
            }
            result.nav_bvh.prepare_ground_queries();

            // Load choreographed .vcd scenes (via scenes.image + loose VFS) and collect extra sound keys
            std::vector<std::string> extra_sound_keys;
            if (m_audio) {
                if (m_scenes_image_dir != m_mounted_game_dir) {
                    m_scenes_image.clear();
                    (void)m_scenes_image.load_from_vfs(m_vfs);
                    m_scenes_image_dir = m_mounted_game_dir;
                }
                for (const auto& ent : result.scene_res->entities.entities) {
                    if (!slw::util::equals_ignore_case(ent.class_name(), "logic_choreographed_scene")) continue;
                    auto sf = ent.find_string("SceneFile");
                    if (!sf || sf->empty()) continue;
                    if (auto sc = slw::formats::load_scene_from_vfs(m_vfs, &m_scenes_image, *sf)) {
                        for (const auto& sp : sc->speak_events) {
                            if (!sp.sound_name.empty()) extra_sound_keys.push_back(sp.sound_name);
                        }
                        result.vcd_scenes.emplace_back(std::string(*sf), std::move(*sc));
                    }
                }
                for (const auto& skel : result.scene_res->skeletons) {
                    for (const auto& seq : skel.sequences) {
                        for (const auto& ev : seq.events) {
                            if (!ev.options.empty() &&
                                (slw::util::equals_ignore_case(ev.event_name, "AE_CL_PLAYSOUND") ||
                                 slw::util::equals_ignore_case(ev.event_name, "AE_SV_PLAYSOUND") ||
                                 slw::util::equals_ignore_case(ev.event_name, "AE_CL_PLAYSOUND_LOOPING") ||
                                 ev.event == 5004 || ev.event == 1008 || ev.event == 1004)) {
                                extra_sound_keys.push_back(ev.options);
                            } else if (!ev.options.empty() && ev.event >= 6004 && ev.event <= 6007) {
                                extra_sound_keys.push_back(ev.options + ".FootstepLeft");
                                extra_sound_keys.push_back(ev.options + ".FootstepRight");
                                extra_sound_keys.push_back(ev.options + ".RunFootstepLeft");
                                extra_sound_keys.push_back(ev.options + ".RunFootstepRight");
                            }
                        }
                    }
                }

                const std::string_view map_stem = slw::util::strip_map_path_to_stem(resolved_map_name);
                auto prep = m_audio->prepare_map_audio(
                    m_vfs, result.scene_res->entities, m_mounted_game_dir.string(), map_bsp ? &*map_bsp : nullptr,
                    map_stem, resolve_cache_dir(cfg), extra_sound_keys, cancel_flag);
                if (prep) {
                    result.prepared_audio = std::move(*prep);
                } else {
                    slw::log::warn("Audio map prepare warning: {}", prep.error().message);
                }
            }
        }

        result.load_ms =
            std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - load_start).count();
        return result;
    }

    void run(std::stop_token st) {
        while (true) {
            Request req{};
            {
                std::unique_lock lock(m_mutex);
                m_cv.wait(lock, st, [this] { return m_pending.has_value(); });
                if (st.stop_requested()) {
                    break;
                }
                if (!m_pending.has_value()) {
                    continue;
                }
                req = std::move(*m_pending);
                m_pending.reset();
                m_active_cancel = req.cancel;
                m_active = true;
            }

            AsyncLoadResult res = execute_load(req.generation, req.config, req.cancel.get());
            bool notify = false;
            {
                std::scoped_lock lock(m_mutex);
                m_active = false;
                m_active_cancel.reset();
                if (req.generation == m_generation && !st.stop_requested()) {
                    m_completed = std::move(res);
                    notify = true;
                }
            }
            if (notify && m_on_ready) {
                m_on_ready();
            }
        }
    }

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

struct RenderRuntime {
    // Member order ensures reverse destruction: map_loader -> sim_thread -> renderer -> rhi -> thread_pool.
    slw::ThreadPool thread_pool;
    std::string mounted_game_id;
    std::string mounted_cfg_game;
    std::filesystem::path mounted_game_dir;
    bool mounted_via_auto_detect = false;
    std::string loaded_map;
    bool has_loaded_scene = false;
    bool has_in_flight_load = false;
    std::string in_flight_map;
    std::string in_flight_game;
    std::filesystem::path in_flight_game_dir;
    bool in_flight_auto_detect = false;
    bool in_flight_disk_cache = true;
    slw::renderer::CameraParams default_camera{};
    slw::renderer::CameraParams camera{};
    slw::rhi::vk::VkDeviceContext rhi;
    slw::renderer::WorldRenderer renderer;
    slw::sim::SimWorld sim_world;
    slw::sim::TripleBuffer<slw::sim::SimSnapshot> sim_triple;
    slw::sim::SimThread sim_thread;
    slw::sim::SnapshotInterpolationBuffer sim_interpolation;
    std::unique_ptr<AsyncMapLoader> map_loader;
    std::jthread cache_writer_thread;
    std::vector<slw::renderer::DynamicDrawTransform> dynamic_transforms;
    std::vector<slw::renderer::DynamicSpriteState> dynamic_sprites;
    std::vector<slw::renderer::DynamicParticleState> dynamic_particles;
    std::vector<slw::renderer::DynamicLightState> dynamic_lights;
    std::vector<slw::renderer::DynamicAnimState> dynamic_anims;
    std::vector<slw::physics::RopePose> dynamic_ropes;
    std::chrono::steady_clock::time_point anim_start_time = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point last_frame_time = std::chrono::steady_clock::now();
    DaemonSharedState* shared_state = nullptr;
    slw::audio::AudioEngine* audio_engine = nullptr;
    bool gpu_ready = false;
    uint32_t retry_count = 0;
    uint32_t successful_frames_since_recovery = 0;

    void ensure_loader() {
        if (map_loader) return;
        map_loader = std::make_unique<AsyncMapLoader>(
            &thread_pool,
            [this]() {
                if (!shared_state) return;
                {
                    std::scoped_lock lock(shared_state->mutex);
                    shared_state->async_load_ready = true;
                }
                shared_state->cv.notify_all();
            },
            audio_engine);
    }

    void clear_in_flight() noexcept {
        has_in_flight_load = false;
        in_flight_map.clear();
        in_flight_game.clear();
        in_flight_game_dir.clear();
        in_flight_auto_detect = false;
        in_flight_disk_cache = true;
    }

    [[nodiscard]] bool matches_in_flight_load(const slw::Config& cfg) const {
        if (!has_in_flight_load) return false;
        const bool want_auto = cfg.game_dir.empty();
        return cfg.map == in_flight_map && slw::util::to_lower_ascii(cfg.game) == in_flight_game &&
               want_auto == in_flight_auto_detect && (want_auto || cfg.game_dir == in_flight_game_dir) &&
               cfg.enable_disk_cache == in_flight_disk_cache;
    }

    void queue_async_load(const slw::Config& cfg) {
        ensure_loader();
        if (shared_state) {
            std::scoped_lock lock(shared_state->mutex);
            shared_state->async_load_ready = false;
        }
        has_in_flight_load = true;
        in_flight_map = cfg.map;
        in_flight_game = slw::util::to_lower_ascii(cfg.game);
        in_flight_game_dir = cfg.game_dir;
        in_flight_auto_detect = cfg.game_dir.empty();
        in_flight_disk_cache = cfg.enable_disk_cache;
        slw::log::info("Queued async load for map '{}' (workers={})", cfg.map, thread_pool.worker_count());
        map_loader->enqueue(cfg);
    }

    void stop_sim() {
        if (shared_state) {
            std::scoped_lock lock(shared_state->mutex);
            if (shared_state->active_sim_thread == &sim_thread) {
                shared_state->active_sim_thread = nullptr;
            }
        }
        sim_thread.stop();
    }

    void start_sim() {
        if (!shared_state) return;
        sim_thread.start(sim_world, sim_triple, shared_state->pause_state);
        sim_interpolation.clear();
        {
            std::scoped_lock lock(shared_state->mutex);
            shared_state->active_sim_thread = &sim_thread;
        }
    }

    void release_gpu() {
        if (map_loader) {
            map_loader->cancel();
        }
        if (shared_state) {
            std::scoped_lock lock(shared_state->mutex);
            shared_state->async_load_ready = false;
        }
        stop_sim();
        if (audio_engine) {
            audio_engine->unload_map();
        }
        sim_world.clear();
        dynamic_transforms.clear();
        dynamic_sprites.clear();
        dynamic_particles.clear();
        dynamic_lights.clear();
        dynamic_anims.clear();
        dynamic_ropes.clear();
        loaded_map.clear();
        has_loaded_scene = false;
        clear_in_flight();
        renderer.set_thread_pool(nullptr);
        renderer.shutdown();
        rhi.shutdown();
        gpu_ready = false;
    }

    slw::VoidResult commit_loaded_scene(AsyncLoadResult&& loaded, const slw::Config& current_cfg) {
        const auto commit_start = std::chrono::steady_clock::now();
        clear_in_flight();

        if (loaded.available_maps.has_value() && shared_state) {
            std::scoped_lock lock(shared_state->mutex);
            shared_state->available_maps = std::move(*loaded.available_maps);
        }
        if (!loaded.scene_res) {
            return std::unexpected(loaded.scene_res.error());
        }

        mounted_game_id = std::move(loaded.mounted_game_id);
        mounted_cfg_game = slw::util::to_lower_ascii(loaded.config.game);
        mounted_game_dir = std::move(loaded.mounted_game_dir);
        mounted_via_auto_detect = loaded.mounted_via_auto_detect;

        slw::scene::WorldScene& scene = *loaded.scene_res;
        if (scene.initial_camera.has_value()) {
            default_camera.origin = scene.initial_camera->origin;
            default_camera.angles = scene.initial_camera->angles;
            default_camera.fov43 = scene.initial_camera->fov43;
        } else {
            default_camera = slw::renderer::CameraParams{};
        }

        if (current_cfg.camera_override.has_value()) {
            camera.origin = current_cfg.camera_override->origin;
            camera.angles = current_cfg.camera_override->angles;
            camera.fov43 = current_cfg.camera_override->fov;
        } else {
            camera = default_camera;
        }

        if (auto up_res = renderer.upload_scene(scene); !up_res) {
            return up_res;
        }
        {
            const std::filesystem::path ov_dir = resolve_config_path().parent_path() / "overrides";
            const std::filesystem::path ov_path =
                slw::resolve_map_override_path(ov_dir, mounted_game_id, loaded.config.map);
            if (!ov_path.empty()) {
                auto ov = slw::load_map_override_file(ov_path);
                if (ov && ov->has_value()) {
                    renderer.set_map_override(*ov);
                    slw::log::info("Loaded map visual override '{}'", ov_path.string());
                } else {
                    if (!ov) {
                        slw::log::warn("Invalid map override '{}': {}", ov_path.string(), ov.error().message);
                    }
                    renderer.set_map_override(std::nullopt);
                }
            } else {
                renderer.set_map_override(std::nullopt);
            }
        }
        loaded_map = loaded.config.map;
        has_loaded_scene = true;

        const bool defer_cache_write = !loaded.pending_cache_path.empty();
        if (!defer_cache_write) {
            // Release heavy GPU-uploaded CPU buffers immediately before loading SimWorld.
            std::vector<slw::scene::SceneTexture>().swap(scene.textures);
            std::vector<uint16_t>().swap(scene.lightmap_atlas.rgba16f_data);
            std::vector<slw::scene::WorldVertex>().swap(scene.vertices);
            std::vector<uint32_t>().swap(scene.indices);
            std::vector<slw::scene::PropVertex>().swap(scene.prop_vertices);
            std::vector<uint32_t>().swap(scene.prop_indices);
            std::vector<slw::scene::SkinnedVertex>().swap(scene.skinned_vertices);
            std::vector<uint32_t>().swap(scene.skinned_indices);
        }

        // Rebuild and restart 20 Hz simulation world for the newly loaded map.
        stop_sim();
        std::vector<slw::sim::EntityBounds> ent_bounds;
        std::vector<slw::sim::EntitySkeletonBinding> skel_bindings;
        ent_bounds.reserve(scene.dynamic_entities.size());
        for (const auto& de : scene.dynamic_entities) {
            ent_bounds.push_back(slw::sim::EntityBounds{ de.entity_id, de.local_mins, de.local_maxs });
            if (!de.is_rope && de.skeleton_index != slw::scene::k_invalid_index) {
                skel_bindings.push_back(slw::sim::EntitySkeletonBinding{ de.entity_id, de.skeleton_index,
                                                                         de.initial_sequence, de.hold_animation,
                                                                         de.random_animation, de.playback_rate });
            }
        }
        sim_world.load(scene.entities, ent_bounds, scene.collision);
        if (!defer_cache_write) {
            scene.collision = {};
        }
        if (!scene.skeletons.empty() && !skel_bindings.empty()) {
            sim_world.set_skeleton_data(scene.skeletons, skel_bindings);
        }
        {
            const slw::sim::EffectDefaults effect_defaults{
                scene.effect_defaults.tesla_mat,
                scene.effect_defaults.fire_mat,
                scene.effect_defaults.steam_mat,
                scene.effect_defaults.spark_mat,
            };
            std::vector<slw::sim::EffectAmbientBinding> effect_ambients;
            effect_ambients.reserve(scene.effect_ambients.size());
            for (const auto& ea : scene.effect_ambients) {
                effect_ambients.push_back(slw::sim::EffectAmbientBinding{ ea.entity_id, ea.ambient_rgb });
            }
            std::vector<slw::sim::EffectMaterialBinding> tesla_mats;
            tesla_mats.reserve(scene.tesla_entity_materials.size());
            for (const auto& tm : scene.tesla_entity_materials) {
                tesla_mats.push_back(slw::sim::EffectMaterialBinding{ tm.entity_id, tm.material_index });
            }
            sim_world.set_effect_data(effect_defaults, effect_ambients, tesla_mats);
            sim_world.set_particle_detail(static_cast<uint8_t>(loaded.config.graphics.particle_detail));
            if (!scene.particle_systems.empty()) {
                std::vector<slw::sim::PcfSystemBinding> pcf_bindings;
                pcf_bindings.reserve(scene.particle_systems.size());
                for (const auto& ps : scene.particle_systems) {
                    slw::sim::PcfSystemBinding b{};
                    b.def = ps.def;
                    b.material_index = ps.material_index;
                    b.frame_count = std::max<uint32_t>(1u, ps.frame_count);
                    if (ps.material_index < scene.materials.size()) {
                        const auto& mat = scene.materials[ps.material_index];
                        b.is_additive = mat.additive;
                        if (mat.base_texture_idx < scene.textures.size()) {
                            b.sheet_sequences = scene.textures[mat.base_texture_idx].sheet_sequences;
                        }
                    }
                    pcf_bindings.push_back(std::move(b));
                }
                sim_world.set_pcf_data(pcf_bindings);
            }
        }
        sim_world.set_navigation_data(scene.nav_graph, std::move(loaded.nav_bvh));
        {
            std::vector<slw::sim::WaterSurfaceBox> water_boxes;
            for (const auto& wb : scene.batches) {
                if (!wb.is_water || wb.is_3d_skybox) continue;
                if (wb.material_index < scene.materials.size() &&
                    scene.materials[wb.material_index].is_water_above &&
                    (wb.bounds_max.z - wb.bounds_min.z) < 8.0f) {
                    water_boxes.push_back(slw::sim::WaterSurfaceBox{
                        wb.bounds_min, wb.bounds_max, 0.5f * (wb.bounds_min.z + wb.bounds_max.z) });
                }
            }
            if (!water_boxes.empty()) {
                sim_world.set_water_surfaces(std::move(water_boxes));
            }
        }
        if (!loaded.surface_names.empty()) {
            sim_world.set_surface_names(std::move(loaded.surface_names));
        }
        for (auto& [spath, vcd] : loaded.vcd_scenes) {
            sim_world.register_choreographed_scene(spath, std::move(vcd));
        }
        if (audio_engine && loaded.prepared_audio) {
            audio_engine->commit_prepared_map_audio(std::move(loaded.prepared_audio));
        }
        dynamic_transforms.clear();
        dynamic_sprites.clear();
        dynamic_particles.clear();
        dynamic_lights.clear();
        dynamic_anims.clear();
        dynamic_ropes.clear();
        anim_start_time = std::chrono::steady_clock::now();
        last_frame_time = anim_start_time;
        start_sim();

        const size_t dyn_entity_count = scene.dynamic_entities.size();
        if (defer_cache_write) {
            if (cache_writer_thread.joinable()) {
                cache_writer_thread.join();
            }
            auto scene_for_cache = std::make_shared<slw::scene::WorldScene>(std::move(*loaded.scene_res));
            auto cache_path = std::move(loaded.pending_cache_path);
            const uint64_t fingerprint = loaded.cache_stats.source_fingerprint;
            const auto cache_opts = loaded.pending_cache_options;
            cache_writer_thread =
                std::jthread([scene_ptr = std::move(scene_for_cache), path = std::move(cache_path), fingerprint,
                              cache_opts]() {
                    if (auto save_res = slw::scene::save_scene_cache(path, *scene_ptr, fingerprint, cache_opts);
                        !save_res) {
                        slw::log::warn("Failed to save scene cache '{}': {}", path.string(), save_res.error().message);
                    } else {
                        std::error_code ec;
                        const auto sz = std::filesystem::file_size(path, ec);
                        slw::log::info("Saved scene cache '{}' ({:.1f} MB) [async]", path.string(),
                                       static_cast<double>(ec ? 0u : sz) / (1024.0 * 1024.0));
                    }
                });
        }

        const float commit_ms =
            std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - commit_start).count();
        const float total_ms = loaded.load_ms + commit_ms;
        if (shared_state) {
            std::scoped_lock lock(shared_state->mutex);
            shared_state->last_load_ms = total_ms;
            shared_state->last_load_cache_hit = loaded.cache_stats.cache_hit;
            shared_state->loaded_map_name = loaded_map;
            shared_state->loaded_game_id = mounted_game_id;
            shared_state->loaded_game_dir = mounted_game_dir.generic_string();
        }
        slw::log::info("Daemon loaded map '{}' in {:.1f} ms (loader={:.1f} ms, commit={:.1f} ms, cache={}, "
                       "dynEntities={}, RAM={:.1f} MB)",
                       loaded_map, total_ms, loaded.load_ms, commit_ms,
                       loaded.cache_stats.cache_hit ? "HIT" : "MISS", dyn_entity_count,
                       query_working_set_mb());
        return {};
    }

    slw::VoidResult load_scene_into_gpu(const slw::Config& cfg) {
        ensure_loader();
        return commit_loaded_scene(map_loader->load_sync(cfg), cfg);
    }

    slw::VoidResult apply_graphics_and_targets(const slw::Config& cfg) {
        if (auto r = renderer.apply_graphics_config(cfg.graphics); !r) {
            return r;
        }
        if (rhi.swapchain_width() > 0 && rhi.swapchain_height() > 0) {
            const auto [iw, ih] =
                slw::resolve_internal_resolution(rhi.swapchain_width(), rhi.swapchain_height(), cfg.graphics.resolution);
            if (auto r = renderer.resize_targets(iw, ih); !r) {
                return r;
            }
            if (auto r = renderer.prepare_output_target(rhi.swapchain_width(), rhi.swapchain_height()); !r) {
                return r;
            }
        }
        return {};
    }

    slw::VoidResult init_gpu_and_scene(HWND hwnd, uint32_t width, uint32_t height,
                                       const std::filesystem::path& shader_dir, const slw::Config& cfg,
                                       bool sync_load = true) {
        release_gpu();
        if (!hwnd || !IsWindow(hwnd) || width == 0 || height == 0) {
            return slw::make_error(slw::ErrorCode::HostError, "Invalid wallpaper HWND/dimensions for GPU init");
        }

        // Overlap async CPU map loading (VFS mount, cache/BSP build, nav BVH, audio prep) with
        // Vulkan device/swapchain/pipeline initialization so the scene is ready as soon as GPU init finishes.
        if (!sync_load) {
            queue_async_load(cfg);
        }

        slw::rhi::vk::DeviceCreateInfo dev_info{};
        dev_info.hwnd = hwnd;
        dev_info.width = width;
        dev_info.height = height;
        dev_info.low_priority_queue = true;
        dev_info.prefer_mailbox_present = (cfg.fps_cap == 0u);
        if (cfg.enable_disk_cache) {
            dev_info.pipeline_cache_path = resolve_cache_dir(cfg) / "vk_pipeline_cache.bin";
        }
#ifndef NDEBUG
        dev_info.enable_validation = true;
#endif
        if (auto r = rhi.initialize(dev_info); !r) {
            release_gpu();
            return r;
        }
        if (auto r = renderer.initialize(rhi, shader_dir, &cfg.graphics); !r) {
            release_gpu();
            return r;
        }
        renderer.set_thread_pool(&thread_pool);
        rhi.save_pipeline_cache();
        if (auto r = apply_graphics_and_targets(cfg); !r) {
            release_gpu();
            return r;
        }
        gpu_ready = true;

        if (sync_load) {
            if (auto r = load_scene_into_gpu(cfg); !r) {
                release_gpu();
                return r;
            }
        }
        return {};
    }
};

void run_render_thread(DaemonSharedState& shared, slw::host::TrayWatcherWindow& tray,
                       slw::audio::AudioEngine& audio_engine) {
    RenderRuntime rt;
    rt.shared_state = &shared;
    rt.audio_engine = &audio_engine;
    HighResFrameTimer frame_timer;

    auto window_start = std::chrono::steady_clock::now();
    uint32_t window_frames = 0;
    double window_cpu_ms_sum = 0.0;
    double window_cpu_ms_max = 0.0;
    double window_rec_ms_sum = 0.0;
    double window_rec_ms_max = 0.0;
    double window_acq_ms_sum = 0.0;
    double window_acq_ms_max = 0.0;
    double window_pres_ms_sum = 0.0;
    double window_pres_ms_max = 0.0;
    bool was_paused = false;
    std::optional<std::chrono::steady_clock::time_point> paused_since;
    auto reset_slo_window = [&]() {
        window_start = std::chrono::steady_clock::now();
        window_frames = 0;
        window_cpu_ms_sum = 0.0;
        window_cpu_ms_max = 0.0;
        window_rec_ms_sum = 0.0;
        window_rec_ms_max = 0.0;
        window_acq_ms_sum = 0.0;
        window_acq_ms_max = 0.0;
        window_pres_ms_sum = 0.0;
        window_pres_ms_max = 0.0;
    };

    auto pause_with_error = [&](slw::PauseReason reason, std::wstring_view tooltip, std::wstring_view balloon) {
        shared.pause_state.set_reason(reason, true);
        const uint32_t mask = shared.pause_state.reasons();
        tray.set_paused_state(true, utf8_to_wide(slw::format_pause_reasons(mask)));
        tray.show_balloon(tooltip, balloon, true);
    };

    auto schedule_recovery = [&](const slw::Error& err) {
        rt.release_gpu();

        if (!is_recoverable_gpu_error(err.code)) {
            slw::log::error("Fatal daemon initialization/load error ({}): {}", slw::error_code_name(err.code),
                            err.message);
            pause_with_error(slw::PauseReason::FatalError, L"Source Live Wallpaper", utf8_to_wide(err.message));
            return;
        }

        if (rt.retry_count >= k_max_device_lost_retries) {
            slw::log::error("Device lost recovery exhausted ({} retries); pausing daemon ({})",
                            k_max_device_lost_retries, err.message);
            pause_with_error(slw::PauseReason::DeviceLostLimit, L"Source Live Wallpaper",
                             L"Graphics device was lost repeatedly and rendering has been paused.");
            return;
        }

        rt.retry_count += 1u;
        const auto backoff = std::chrono::milliseconds(250u << (rt.retry_count - 1u));
        slw::log::warn("GPU/surface recovery {}/{} after '{}' (backoff {} ms)", rt.retry_count,
                       k_max_device_lost_retries, err.message, backoff.count());

        // Interruptible backoff wait: wakes immediately on shutdown or Explorer restart release.
        std::unique_lock lock(shared.mutex);
        shared.cv.wait_for(lock, backoff, [&]() { return shared.shutdown_requested || shared.gpu_release_requested; });
    };

    for (;;) {
        HWND hwnd = nullptr;
        uint32_t width = 0;
        uint32_t height = 0;
        slw::host::MonitorRect monitor_rect{};
        bool do_release = false;
        bool do_idle_release = false;
        uint32_t idle_release_sec = 0;
        bool do_resize = false;
        bool do_reload = false;
        bool do_check_load_ready = false;
        slw::Config cfg_copy;
        std::filesystem::path shader_dir_copy;

        {
            std::unique_lock lock(shared.mutex);
            const auto can_render_now = [&]() {
                return !shared.pause_state.is_paused() && shared.wallpaper_hwnd != nullptr && shared.width > 0 &&
                       shared.height > 0;
            };
            const auto wake_pred = [&]() {
                return shared.shutdown_requested || shared.gpu_release_requested ||
                       (can_render_now() && (!rt.gpu_ready || rt.has_loaded_scene || shared.async_load_ready));
            };
            const bool paused_before_wait = shared.pause_state.is_paused();
            if (paused_before_wait) {
                was_paused = true;
            } else {
                paused_since.reset();
            }
            idle_release_sec = shared.idle_pause_release_seconds;
            if (rt.gpu_ready && idle_release_sec > 0u && paused_before_wait && !wake_pred()) {
                if (!paused_since.has_value()) {
                    paused_since = std::chrono::steady_clock::now();
                }
                const auto deadline = *paused_since + std::chrono::seconds(idle_release_sec);
                if (!shared.cv.wait_until(lock, deadline, wake_pred)) {
                    if (shared.pause_state.is_paused() && !shared.shutdown_requested && !shared.gpu_release_requested) {
                        do_idle_release = true;
                    }
                }
            } else {
                shared.cv.wait(lock, wake_pred);
            }

            if (shared.shutdown_requested) {
                break;
            }
            if (shared.gpu_release_requested) {
                do_release = true;
            } else if (!do_idle_release) {
                if (can_render_now() && rt.gpu_ready && shared.async_load_ready) {
                    do_check_load_ready = true;
                    shared.async_load_ready = false;
                }
                // Only consume resize/reload once unpaused with a loaded scene and valid surface so
                // events arriving while paused or during initial async load are never dropped.
                if (rt.has_loaded_scene && can_render_now()) {
                    do_resize = shared.display_resize_pending;
                    shared.display_resize_pending = false;
                    do_reload = shared.config_reload_pending;
                    shared.config_reload_pending = false;
                }
                hwnd = shared.wallpaper_hwnd;
                width = shared.width;
                height = shared.height;
                monitor_rect = shared.monitor_rect;
                cfg_copy = shared.config;
                shader_dir_copy = shared.shader_dir;
            }
        }

        if (do_release) {
            rt.release_gpu();
            paused_since.reset();
            {
                std::scoped_lock lock(shared.mutex);
                shared.gpu_release_requested = false;
                shared.gpu_released_ack = true;
            }
            shared.ack_cv.notify_all();
            continue;
        }

        if (do_idle_release) {
            const double before_mb = query_working_set_mb();
            rt.release_gpu();
            SetProcessWorkingSetSize(GetCurrentProcess(), static_cast<SIZE_T>(-1), static_cast<SIZE_T>(-1));
            paused_since.reset();
            slw::log::info("Paused for >= {} s -> released GPU & scene resources (RAM {:.1f} MB -> {:.1f} MB)",
                           idle_release_sec, before_mb, query_working_set_mb());
            continue;
        }

        if (shared.pause_state.is_paused() || !hwnd || width == 0 || height == 0) {
            was_paused = true;
            continue;
        }
        paused_since.reset();
        if (was_paused) {
            was_paused = false;
            reset_slo_window();
        }

        if (!rt.gpu_ready) {
            if (auto r = rt.init_gpu_and_scene(hwnd, width, height, shader_dir_copy, cfg_copy, /*sync_load=*/false);
                !r) {
                schedule_recovery(r.error());
            } else {
                if (rt.retry_count > 0) {
                    std::scoped_lock lock(shared.mutex);
                    shared.total_device_lost_recoveries += 1u;
                    slw::log::info("GPU recovery succeeded on attempt {}", rt.retry_count);
                }
                rt.successful_frames_since_recovery = 0;
                reset_slo_window();
            }
            continue;
        }

        // Check for completed async map loads from the dedicated Loader thread (non-blocking).
        if (do_check_load_ready && rt.map_loader) {
            if (auto done = rt.map_loader->take_completed()) {
                const bool was_initial = !rt.has_loaded_scene;
                const std::string done_map = done->config.map;
                if (auto r = rt.commit_loaded_scene(std::move(*done), cfg_copy); !r) {
                    if (was_initial) {
                        schedule_recovery(r.error());
                        continue;
                    }
                    slw::log::error("Async map reload '{}' failed: {}", done_map, r.error().message);
                    tray.show_balloon(L"Source Live Wallpaper",
                                      utf8_to_wide("Failed to load map '" + done_map + "': " + r.error().message),
                                      true);
                } else {
                    reset_slo_window();
                }
            }
        }

        if (!rt.has_loaded_scene) {
            continue;
        }

        if (do_resize) {
            if (auto r = rt.rhi.resize_swapchain(width, height); !r) {
                if (is_recoverable_gpu_error(r.error().code)) {
                    schedule_recovery(r.error());
                    continue;
                }
                slw::log::error("ResizeSwapchain failed: {}", r.error().message);
            } else if (rt.rhi.swapchain_width() > 0 && rt.rhi.swapchain_height() > 0) {
                if (auto tr = rt.apply_graphics_and_targets(cfg_copy); !tr) {
                    slw::log::error("ResizeTargets failed: {}", tr.error().message);
                    Sleep(100);
                    continue;
                }
            }
        }

        if (do_reload) {
            if (auto gr = rt.apply_graphics_and_targets(cfg_copy); !gr) {
                if (is_recoverable_gpu_error(gr.error().code)) {
                    schedule_recovery(gr.error());
                    continue;
                }
                slw::log::error("Graphics config update failed: {}", gr.error().message);
            }
            rt.sim_thread.set_particle_detail(static_cast<uint8_t>(cfg_copy.graphics.particle_detail));
            const std::string req_game = slw::util::to_lower_ascii(cfg_copy.game);
            const bool game_changed =
                !cfg_copy.game_dir.empty()
                    ? (cfg_copy.game_dir != rt.mounted_game_dir || rt.mounted_via_auto_detect)
                    : (!rt.mounted_via_auto_detect ||
                       (!req_game.empty() ? (req_game != rt.mounted_game_id) : !rt.mounted_cfg_game.empty()));
            if (cfg_copy.map != rt.loaded_map || game_changed) {
                if (!rt.matches_in_flight_load(cfg_copy)) {
                    rt.queue_async_load(cfg_copy);
                }
            } else {
                if (rt.has_in_flight_load && rt.map_loader) {
                    // User reverted back to the already-loaded map while another map was loading.
                    rt.map_loader->cancel();
                    rt.clear_in_flight();
                    std::scoped_lock lock(shared.mutex);
                    shared.async_load_ready = false;
                }
                if (cfg_copy.camera_override.has_value()) {
                    rt.camera.origin = cfg_copy.camera_override->origin;
                    rt.camera.angles = cfg_copy.camera_override->angles;
                    rt.camera.fov43 = cfg_copy.camera_override->fov;
                } else {
                    rt.camera = rt.default_camera;
                }
            }
            reset_slo_window();
            if (auto pm_res = rt.rhi.set_prefer_mailbox_present(cfg_copy.fps_cap == 0u); !pm_res) {
                slw::log::warn("Failed to switch swapchain present mode: {}", pm_res.error().message);
            }
            const auto [iw, ih] = slw::resolve_internal_resolution(rt.rhi.swapchain_width(), rt.rhi.swapchain_height(),
                                                                   cfg_copy.graphics.resolution);
            slw::log::info("Render config updated: map='{}', fps_cap={}, exposure={:.2f}, internal={}x{}, aa={}x",
                           cfg_copy.map, cfg_copy.fps_cap, cfg_copy.exposure, iw, ih,
                           static_cast<uint32_t>(rt.renderer.effective_sample_count()));
        }

        const auto frame_start = std::chrono::steady_clock::now();
        const uint32_t fps_cap = (cfg_copy.fps_cap == 0u || cfg_copy.fps_cap == 60u) ? cfg_copy.fps_cap : 30u;
        const auto frame_budget = (fps_cap > 0u) ? std::chrono::nanoseconds(1'000'000'000LL / fps_cap)
                                                 : std::chrono::nanoseconds::zero();

        if (rt.rhi.swapchain_width() == 0 || rt.rhi.swapchain_height() == 0) {
            Sleep(50);
            continue;
        }
        {
            const auto [iw, ih] = slw::resolve_internal_resolution(rt.rhi.swapchain_width(), rt.rhi.swapchain_height(),
                                                                   cfg_copy.graphics.resolution);
            if (auto tr = rt.renderer.resize_targets(iw, ih); !tr) {
                if (is_recoverable_gpu_error(tr.error().code)) {
                    schedule_recovery(tr.error());
                } else {
                    slw::log::error("ResizeTargets failed: {}", tr.error().message);
                    Sleep(100);
                }
                continue;
            }
        }

        slw::rhi::vk::FrameContext frame{};
        const auto acq_start = std::chrono::steady_clock::now();
        auto acq = rt.rhi.begin_frame(frame);
        const double acq_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - acq_start).count();
        if (!acq) {
            if (is_recoverable_gpu_error(acq.error().code)) {
                schedule_recovery(acq.error());
            } else {
                slw::log::error("BeginFrame failed: {}", acq.error().message);
                Sleep(100);
            }
            continue;
        }
        if (!*acq) {
            if (fps_cap > 0u) {
                frame_timer.wait_until(frame_start + frame_budget);
            }
            continue;
        }

        slw::renderer::RenderTargetView rtv{};
        rtv.image = frame.swapchain_image;
        rtv.view = frame.swapchain_view;
        rtv.width = frame.width;
        rtv.height = frame.height;
        rtv.initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        rtv.final_layout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

        // Acquire latest 20 Hz simulation snapshot from lock-free TripleBuffer.
        // Anchor interpolation to fixed tick boundaries, independent of snapshot delivery time.
        const auto sim_now = std::chrono::steady_clock::now();
        const double sim_now_sec = std::chrono::duration<double>(sim_now.time_since_epoch()).count();
        if (rt.sim_triple.acquire()) {
            rt.sim_interpolation.push(rt.sim_triple.read_buffer());
        }
        const auto sim_sample = rt.sim_interpolation.sample(sim_now_sec);
        const slw::sim::SimSnapshot& snap = sim_sample.snapshot;
        const float sim_alpha = sim_sample.alpha;

        // Push current desktop cursor position & interaction options into SimThread (zero work when paused).
        // Pass rt.camera as override whenever config overrides camera OR map lacks a point_viewcontrol.
        if (rt.sim_thread.is_running()) {
            slw::sim::SimInteractionState inter{};
            inter.enable_head_tracking = cfg_copy.enable_head_tracking;
            inter.enable_click_stimulus = cfg_copy.enable_desktop_click;
            if (cfg_copy.enable_head_tracking) {
                const auto cq = slw::host::query_normalized_cursor(monitor_rect);
                inter.cursor.active = cq.inside_monitor;
                inter.cursor.norm_pos = glm::vec2(cq.norm_x, cq.norm_y);
                const auto [iw, ih] = slw::resolve_internal_resolution(frame.width, frame.height,
                                                                       cfg_copy.graphics.resolution);
                inter.cursor.viewport_aspect = static_cast<float>(std::max<uint32_t>(1u, iw)) /
                                               static_cast<float>(std::max<uint32_t>(1u, ih));
            }
            if (cfg_copy.camera_override.has_value() || !snap.camera.active) {
                inter.has_camera_override = true;
                inter.camera_origin = rt.camera.origin;
                inter.camera_angles = rt.camera.angles;
                inter.camera_fov43 = rt.camera.fov43;
            }
            rt.sim_thread.set_interaction_state(inter);
        }
        rt.dynamic_transforms.resize(snap.transforms.size());
        for (size_t i = 0; i < snap.transforms.size(); ++i) {
            const auto& t = snap.transforms[i];
            rt.dynamic_transforms[i] =
                slw::renderer::DynamicDrawTransform{ t.entity_id, slw::sim::interpolate_transform_matrix(t, sim_alpha),
                                                     t.visible, t.body_group, t.template_entity_id };
        }

        rt.dynamic_sprites.resize(snap.sprites.size());
        for (size_t i = 0; i < snap.sprites.size(); ++i) {
            const auto& sp = snap.sprites[i];
            rt.dynamic_sprites[i] = slw::renderer::DynamicSpriteState{
                sp.entity_id,  glm::mix(sp.prev_pos, sp.curr_pos, sim_alpha), sp.color, sp.alpha, sp.scale, sp.visible,
                sp.render_mode
            };
        }

        rt.dynamic_particles.resize(snap.particles.size());
        for (size_t i = 0; i < snap.particles.size(); ++i) {
            const auto& pt = snap.particles[i];
            rt.dynamic_particles[i] = slw::renderer::DynamicParticleState{
                glm::mix(pt.prev_pos, pt.curr_pos, sim_alpha),
                glm::mix(pt.prev_end, pt.curr_end, sim_alpha),
                pt.color,
                glm::mix(pt.prev_alpha, pt.curr_alpha, sim_alpha),
                glm::mix(pt.prev_size, pt.curr_size, sim_alpha),
                glm::mix(pt.prev_rot, pt.curr_rot, sim_alpha),
                pt.uv_rect,
                pt.material_index,
                pt.frame_index,
                pt.flags
            };
        }

        rt.dynamic_lights.resize(snap.lights.size());
        for (size_t i = 0; i < snap.lights.size(); ++i) {
            const auto& lt = snap.lights[i];
            const glm::vec3 dir_lerp = glm::mix(lt.prev_dir, lt.curr_dir, sim_alpha);
            const float dir_len = glm::length(dir_lerp);
            rt.dynamic_lights[i] =
                slw::renderer::DynamicLightState{ glm::mix(lt.prev_pos, lt.curr_pos, sim_alpha),
                                                  (dir_len > 1e-4f) ? (dir_lerp / dir_len) : lt.curr_dir,
                                                  lt.linear_color,
                                                  glm::mix(lt.prev_intensity, lt.curr_intensity, sim_alpha),
                                                  lt.radius,
                                                  lt.kind,
                                                  lt.flags,
                                                  lt.constant_attn,
                                                  lt.linear_attn,
                                                  lt.quadratic_attn,
                                                  lt.stop_dot,
                                                  lt.stop_dot2 };
        }

        auto lerp_cycle = [](float a, float b, float t, bool looping) noexcept -> float {
            if (looping) {
                if (b < a && (a - b) > 0.5f) {
                    float c = a + ((b + 1.0f) - a) * t;
                    return (c >= 1.0f) ? (c - 1.0f) : c;
                }
                if (b > a && (b - a) > 0.5f) {
                    float c = (a + 1.0f) + (b - (a + 1.0f)) * t;
                    return (c >= 1.0f) ? (c - 1.0f) : c;
                }
            }
            return a + (b - a) * t;
        };
        rt.dynamic_anims.resize(snap.anims.size());
        for (size_t i = 0; i < snap.anims.size(); ++i) {
            const auto& an = snap.anims[i];
            slw::renderer::DynamicAnimState dst{};
            dst.entity_id = an.entity_id;
            dst.skeleton_index = an.skeleton_index;
            dst.eval.sequence = an.seq;
            dst.eval.prev_sequence = an.prev_seq;
            dst.eval.cycle = lerp_cycle(an.prev_cycle, an.curr_cycle, sim_alpha, an.looping);
            dst.eval.prev_cycle =
                lerp_cycle(an.prev_seq_prev_cycle, an.prev_seq_curr_cycle, sim_alpha, an.prev_seq_looping);
            dst.eval.blend_weight = glm::mix(an.prev_blend_weight, an.curr_blend_weight, sim_alpha);
            dst.eval.pose_param_count = an.pose_param_count;
            for (uint32_t p = 0; p < dst.eval.pose_param_count && p < slw::scene::k_max_pose_params; ++p) {
                dst.eval.pose_params[p] = glm::mix(an.prev_pose_params[p], an.curr_pose_params[p], sim_alpha);
            }
            rt.dynamic_anims[i] = dst;
        }

        const float frame_dt_sec =
            std::clamp(std::chrono::duration<float>(sim_now - rt.last_frame_time).count(), 0.0f, 0.25f);
        rt.last_frame_time = sim_now;
        const float anim_time_sec = std::chrono::duration<float>(sim_now - rt.anim_start_time).count();

        slw::renderer::AtmosphereParams atmo{};
        atmo.time_seconds = anim_time_sec;
        atmo.delta_time_seconds = frame_dt_sec;
        if (snap.fog.active) {
            atmo.has_fog_override = true;
            atmo.fog.enabled = snap.fog.enabled;
            atmo.fog.blend = snap.fog.blend;
            atmo.fog.radial = snap.fog.radial;
            atmo.fog.color = snap.fog.color;
            atmo.fog.color2 = snap.fog.color2;
            atmo.fog.dir = snap.fog.dir;
            atmo.fog.start = snap.fog.start;
            atmo.fog.end = snap.fog.end;
            atmo.fog.max_density = snap.fog.max_density;
            atmo.fog.far_z = snap.fog.far_z;
        }
        if (snap.tonemap.active) {
            atmo.tonemap.auto_exposure = true;
            atmo.tonemap.auto_exposure_min = snap.tonemap.auto_exposure_min;
            atmo.tonemap.auto_exposure_max = snap.tonemap.auto_exposure_max;
            atmo.tonemap.tonemap_rate = snap.tonemap.tonemap_rate;
            atmo.tonemap.bloom_scale = snap.tonemap.bloom_scale;
        }
        atmo.sprites = rt.dynamic_sprites;
        atmo.particles = rt.dynamic_particles;
        atmo.has_lights_override = true;
        atmo.lights = rt.dynamic_lights;
        atmo.anims = rt.dynamic_anims;
        rt.dynamic_ropes.resize(snap.ropes.size());
        for (size_t i = 0u; i < snap.ropes.size(); ++i) {
            rt.dynamic_ropes[i] = slw::sim::interpolate_rope(snap.ropes[i], sim_alpha);
        }
        atmo.ropes = rt.dynamic_ropes;
        if (snap.rotor_wash.active) {
            // Avoid interpolating across a jump when a different helicopter or water elevation becomes active.
            const bool snap_wash =
                std::abs(snap.rotor_wash.curr_water_pos.z - snap.rotor_wash.prev_water_pos.z) > 1.0f ||
                glm::distance(snap.rotor_wash.curr_water_pos, snap.rotor_wash.prev_water_pos) > 256.0f;
            atmo.rotor_wash.active = true;
            atmo.rotor_wash.water_pos =
                snap_wash ? snap.rotor_wash.curr_water_pos
                          : glm::mix(snap.rotor_wash.prev_water_pos, snap.rotor_wash.curr_water_pos, sim_alpha);
            atmo.rotor_wash.strength =
                snap_wash ? snap.rotor_wash.curr_strength
                          : glm::mix(snap.rotor_wash.prev_strength, snap.rotor_wash.curr_strength, sim_alpha);
            atmo.rotor_wash.radius = snap.rotor_wash.radius;
            atmo.rotor_wash.velocity_xy = snap.rotor_wash.velocity_xy;
        }

        slw::renderer::CameraParams frame_cam = rt.camera;
        if (!cfg_copy.camera_override.has_value() && snap.camera.active) {
            frame_cam.origin = glm::mix(snap.camera.prev_origin, snap.camera.curr_origin, sim_alpha);
            frame_cam.angles = slw::sim::lerp_qangle(snap.camera.prev_angles, snap.camera.curr_angles, sim_alpha);
            frame_cam.fov43 = glm::mix(snap.camera.prev_fov43, snap.camera.curr_fov43, sim_alpha);
        }

        if (rt.audio_engine) {
            const auto basis = slw::math::qangle_to_basis(frame_cam.angles);
            const slw::audio::ListenerState listener{ frame_cam.origin, basis.forward, -basis.left };
            rt.audio_engine->sync_snapshot(snap, listener);
        }

        if (auto rec = rt.renderer.record_frame(frame.cmd, rtv, frame_cam, cfg_copy.exposure, rt.dynamic_transforms,
                                                nullptr, &atmo);
            !rec) {
            // Recreate GPU state so the unsignaled fence / acquired imageAvailable semaphore is cleaned safely.
            slw::log::error("RecordFrame failed: {}", rec.error().message);
            schedule_recovery(slw::Error{ slw::ErrorCode::DeviceLost, rec.error().message });
            continue;
        }

        const auto pres_start = std::chrono::steady_clock::now();
        if (auto pres = rt.rhi.end_frame_and_present(frame); !pres) {
            slw::log::error("EndFrameAndPresent failed: {}", pres.error().message);
            schedule_recovery(is_recoverable_gpu_error(pres.error().code)
                                  ? pres.error()
                                  : slw::Error{ slw::ErrorCode::DeviceLost, pres.error().message });
            continue;
        }
        const auto frame_end = std::chrono::steady_clock::now();
        const double pres_ms = std::chrono::duration<double, std::milli>(frame_end - pres_start).count();
        const double cpu_ms = std::chrono::duration<double, std::milli>(frame_end - frame_start).count();

        if (rt.retry_count > 0) {
            rt.successful_frames_since_recovery += 1u;
            if (rt.successful_frames_since_recovery >= k_frames_to_reset_retries) {
                rt.retry_count = 0;
                rt.successful_frames_since_recovery = 0;
            }
        }

        window_frames += 1u;
        window_cpu_ms_sum += cpu_ms;
        window_cpu_ms_max = std::max(window_cpu_ms_max, cpu_ms);
        const double rec_ms = rt.renderer.last_stats().cpu_total_record_ms;
        window_rec_ms_sum += rec_ms;
        window_rec_ms_max = std::max(window_rec_ms_max, rec_ms);
        window_acq_ms_sum += acq_ms;
        window_acq_ms_max = std::max(window_acq_ms_max, acq_ms);
        window_pres_ms_sum += pres_ms;
        window_pres_ms_max = std::max(window_pres_ms_max, pres_ms);

        {
            std::scoped_lock lock(shared.mutex);
            shared.total_frames_rendered += 1u;
            shared.last_draw_calls = rt.renderer.last_stats().draw_calls;
        }

        const double elapsed_sec = std::chrono::duration<double>(frame_end - window_start).count();
        if (elapsed_sec >= 5.0) {
            const double avg_ms = window_cpu_ms_sum / std::max<uint32_t>(1, window_frames);
            const double avg_rec_ms = window_rec_ms_sum / std::max<uint32_t>(1, window_frames);
            const double fps = static_cast<double>(window_frames) / elapsed_sec;
            const double ram_mb = query_working_set_mb();
            {
                std::scoped_lock lock(shared.mutex);
                shared.last_avg_frame_cpu_ms = avg_ms;
                shared.last_max_frame_cpu_ms = window_cpu_ms_max;
                shared.last_avg_rec_cpu_ms = avg_rec_ms;
                shared.last_max_rec_cpu_ms = window_rec_ms_max;
                shared.last_measured_fps = fps;
            }
            slw::log::info("SLO | fps={:.1f}/{} | acq={:.2f}/{:.2f}ms rec={:.3f}/{:.3f}ms pres={:.2f}/{:.2f}ms | wall "
                           "avg={:.2f}ms max={:.2f}ms | drawCalls={} | RAM={:.1f} MB | recoveries={}",
                           fps, fps_cap, window_acq_ms_sum / std::max<uint32_t>(1, window_frames), window_acq_ms_max,
                           avg_rec_ms, window_rec_ms_max, window_pres_ms_sum / std::max<uint32_t>(1, window_frames),
                           window_pres_ms_max, avg_ms, window_cpu_ms_max, rt.renderer.last_stats().draw_calls, ram_mb,
                           shared.total_device_lost_recoveries);

            reset_slo_window();
        }

        if (fps_cap > 0u) {
            frame_timer.wait_until(frame_start + frame_budget);
        }
    }

    rt.release_gpu();
    slw::log::info("Render thread stopped cleanly");
}

int run_reinit_verification_test(slw::host::IDesktopHost& desktop_host, const std::filesystem::path& shader_dir,
                                 const slw::Config& cfg) {
    slw::log::info("Running VkDeviceContext Init -> Shutdown -> Init re-initialization test");
    RenderRuntime rt;
    const auto rect = desktop_host.primary_monitor_screen_rect();

    for (int cycle = 1; cycle <= 2; ++cycle) {
        if (auto r = rt.init_gpu_and_scene(desktop_host.wallpaper_hwnd(), rect.width, rect.height, shader_dir, cfg);
            !r) {
            slw::log::error("Re-init test cycle {} failed: {}", cycle, r.error().message);
            return 1;
        }
        slw::rhi::vk::FrameContext frame{};
        auto acq = rt.rhi.begin_frame(frame);
        if (!acq || !*acq) {
            slw::log::error("Re-init test cycle {} BeginFrame failed", cycle);
            rt.release_gpu();
            return 1;
        }
        slw::renderer::RenderTargetView rtv{
            frame.swapchain_image, frame.swapchain_view,      frame.width,
            frame.height,          VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
        };
        if (auto rec = rt.renderer.record_frame(frame.cmd, rtv, rt.camera, cfg.exposure); !rec) {
            slw::log::error("Re-init test cycle {} RecordFrame failed: {}", cycle, rec.error().message);
            rt.release_gpu();
            return 1;
        }
        if (auto pres = rt.rhi.end_frame_and_present(frame); !pres) {
            slw::log::error("Re-init test cycle {} EndFrameAndPresent failed: {}", cycle, pres.error().message);
            rt.release_gpu();
            return 1;
        }
        rt.release_gpu();
        slw::log::info("Re-init test cycle {} passed cleanly (RAM={:.1f} MB)", cycle, query_working_set_mb());
    }
    return 0;
}

} // namespace

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    slw::log::set_level(slw::log::Level::Info);
    slw::log::set_log_file(exe_directory() / "slw.log");

    HANDLE single_instance_mutex = CreateMutexW(nullptr, TRUE, k_single_instance_mutex);
    if (single_instance_mutex != nullptr && GetLastError() == ERROR_ALREADY_EXISTS) {
        slw::log::warn("Another slw-daemon instance is already running; exiting");
        CloseHandle(single_instance_mutex);
        return 0;
    }

    const DaemonCliOptions cli = parse_command_line();
    const std::filesystem::path config_path = cli.config_path.empty() ? resolve_config_path() : cli.config_path;

    slw::log::info("slw-daemon starting (v0.3 M11)");

    slw::Config config = load_or_default_config(config_path);
    if (!cli.map_override.empty()) config.map = cli.map_override;
    if (cli.fps_override.has_value()) config.fps_cap = *cli.fps_override;
    if (cli.disable_cache) config.enable_disk_cache = false;
    if (cli.ignore_occlusion) config.pause_when_occluded = false;

    slw::log::info("Config active: map='{}', fps_cap={}, exposure={:.2f}, monitor='{}', disk_cache={}, "
                   "pause_when_occluded={}, pause_on_battery={}",
                   config.map, config.fps_cap, config.exposure, config.monitor.empty() ? "primary" : config.monitor,
                   config.enable_disk_cache, config.pause_when_occluded, config.pause_on_battery);

    if (auto vk_res = slw::rhi::vk::probe_vulkan_loader(); !vk_res) {
        slw::log::error("Vulkan loader check failed: {}", vk_res.error().message);
        if (single_instance_mutex) CloseHandle(single_instance_mutex);
        return 1;
    }

    auto desktop_host = slw::host::create_win32_desktop_host();
    if (auto attach_res = desktop_host->attach_monitor(config.monitor); !attach_res) {
        slw::log::error("Failed to attach desktop host: {}", attach_res.error().message);
        if (single_instance_mutex) CloseHandle(single_instance_mutex);
        return 1;
    }

    const auto shader_dir = resolve_shader_dir();
    if (cli.reinit_test) {
        const int rc = run_reinit_verification_test(*desktop_host, shader_dir, config);
        desktop_host->detach();
        if (single_instance_mutex) CloseHandle(single_instance_mutex);
        return rc;
    }

    DaemonSharedState shared{};
    shared.idle_pause_release_seconds = cli.idle_pause_release_seconds;
    shared.config = config;
    shared.shader_dir = shader_dir;
    shared.wallpaper_hwnd = desktop_host->wallpaper_hwnd();
    shared.monitor_rect = desktop_host->primary_monitor_screen_rect();
    shared.width = shared.monitor_rect.width;
    shared.height = shared.monitor_rect.height;
    shared.active_monitor_name = desktop_host->active_monitor_name();
    shared.desktop_mode_name = std::string(slw::host::desktop_mode_name(desktop_host->mode()));

    slw::host::TrayWatcherWindow tray;
    slw::host::AutoPauseWatcher auto_pause;
    slw::host::DesktopInteractionWatcher desktop_interaction;
    slw::host::AudioMuteWatcher audio_mute_watcher;
    slw::audio::AudioEngine audio_engine;
    slw::ipc::PipeServer ipc_server;
    std::jthread render_thread;
    bool shutdown_done = false;

    {
        slw::audio::AudioConfig acfg{};
        acfg.enabled = config.enable_audio;
        acfg.volume = config.audio_volume;
        acfg.ambience_volume = config.audio_ambience_volume;
        acfg.music_volume = config.audio_music_volume;
        acfg.sfx_volume = config.audio_sfx_volume;
        acfg.dialogue_volume = config.audio_dialogue_volume;
        acfg.output_mode = config.audio_output_mode;
        acfg.acoustics_quality = config.audio_acoustics_quality;
        acfg.cache_dir = resolve_cache_dir(config);
        acfg.open_device = true;
        if (auto ar = audio_engine.init(acfg); !ar) {
            slw::log::warn("AudioEngine init warning: {}", ar.error().message);
        }
    }

    auto perform_shutdown = [&]() {
        if (shutdown_done) return;
        shutdown_done = true;
        desktop_interaction.stop();
        audio_mute_watcher.stop();
        ipc_server.stop();
        {
            std::scoped_lock lock(shared.mutex);
            shared.shutdown_requested = true;
        }
        shared.cv.notify_all();
        if (render_thread.joinable()) {
            render_thread.join();
        }
        audio_engine.shutdown();
        auto_pause.stop();
        desktop_host->detach();
        tray.destroy();
    };

    auto sync_audio_settings = [&]() {
        bool en_audio = true;
        float vol = 0.5f;
        float amb_v = 1.0f;
        float mus_v = 0.8f;
        float sfx_v = 1.0f;
        float dlg_v = 1.0f;
        slw::AudioOutputMode out_mode = slw::AudioOutputMode::Headphones;
        slw::AcousticsQuality acq = slw::AcousticsQuality::High;
        bool auto_mute = true;
        bool mute_paused = true;
        {
            std::scoped_lock lock(shared.mutex);
            en_audio = shared.config.enable_audio;
            vol = shared.config.audio_volume;
            amb_v = shared.config.audio_ambience_volume;
            mus_v = shared.config.audio_music_volume;
            sfx_v = shared.config.audio_sfx_volume;
            dlg_v = shared.config.audio_dialogue_volume;
            out_mode = shared.config.audio_output_mode;
            acq = shared.config.audio_acoustics_quality;
            auto_mute = shared.config.auto_mute_other_audio;
            mute_paused = shared.config.mute_when_paused;
        }
        audio_engine.set_enabled(en_audio);
        audio_engine.set_volume(vol);
        audio_engine.set_category_volumes(amb_v, mus_v, sfx_v, dlg_v);
        audio_engine.set_output_mode(out_mode);
        audio_engine.set_acoustics_quality(acq);
        audio_engine.set_paused_mute(mute_paused && shared.pause_state.is_paused());
        audio_mute_watcher.set_enabled(auto_mute);
        if (!auto_mute) {
            audio_engine.set_external_mute(false);
        }
        tray.set_audio_muted_state(!en_audio);
    };

    auto sync_interaction_enabled = [&]() {
        bool click_enabled = false;
        {
            std::scoped_lock lock(shared.mutex);
            click_enabled = shared.config.enable_desktop_click;
        }
        desktop_interaction.set_enabled(!shared.pause_state.is_paused() && click_enabled);
    };

    auto update_pause = [&](slw::PauseReason reason, bool active) {
        const uint32_t prev_mask = shared.pause_state.reasons();
        const bool toggled = shared.pause_state.set_reason(reason, active);
        const uint32_t next_mask = shared.pause_state.reasons();
        if (prev_mask != next_mask) {
            const bool is_paused = next_mask != 0u;
            const std::string reason_str = slw::format_pause_reasons(next_mask);
            if (toggled) {
                slw::log::info("Wallpaper state -> {} (reasons={})", is_paused ? "PAUSED" : "RUNNING", reason_str);
            }
            tray.set_paused_state(is_paused, utf8_to_wide(reason_str));
            sync_interaction_enabled();
            sync_audio_settings();
            {
                std::scoped_lock lock(shared.mutex);
                if (shared.active_sim_thread) shared.active_sim_thread->notify_state_changed();
            }
            shared.cv.notify_all();
        }
    };

    auto apply_auto_pause_snapshot = [&](const slw::host::AutoPauseSnapshot& snap) {
        bool pause_occluded = true;
        bool pause_battery = false;
        {
            std::scoped_lock lock(shared.mutex);
            pause_occluded = !cli.ignore_occlusion && shared.config.pause_when_occluded;
            pause_battery = shared.config.pause_on_battery;
        }
        update_pause(slw::PauseReason::OccludedOrFullscreen, pause_occluded && snap.occluded_or_fullscreen);
        update_pause(slw::PauseReason::NotificationState, pause_occluded && snap.notification_state_busy);
        update_pause(slw::PauseReason::OnBattery, pause_battery && snap.on_battery);
    };

    auto reattach_desktop_host = [&](std::string_view reason) {
        slw::log::info("{} -> releasing GPU surface and re-attaching desktop host", reason);
        std::string monitor_selector;
        {
            std::unique_lock lock(shared.mutex);
            monitor_selector = shared.config.monitor;
            shared.reattach_pending = true;
            shared.gpu_release_requested = true;
            shared.gpu_released_ack = false;
            shared.wallpaper_hwnd = nullptr;
            shared.width = 0;
            shared.height = 0;
        }
        shared.cv.notify_all();

        bool released = false;
        {
            std::unique_lock lock(shared.mutex);
            released = shared.ack_cv.wait_for(lock, std::chrono::seconds(3), [&]() { return shared.gpu_released_ack; });
        }
        if (!released) {
            slw::log::warn("Render thread did not release GPU within 3 s; deferring desktop re-attach");
            return;
        }

        if (auto r = desktop_host->attach_monitor(monitor_selector); !r) {
            slw::log::error("Desktop host attach failed: {}", r.error().message);
            return;
        }
        const auto rect = desktop_host->primary_monitor_screen_rect();
        auto_pause.set_target_monitor(rect, desktop_host->is_spanning_all_monitors());
        desktop_interaction.set_target_monitor(rect);
        {
            std::scoped_lock lock(shared.mutex);
            shared.reattach_pending = false;
            shared.monitor_switch_pending = false;
            shared.wallpaper_hwnd = desktop_host->wallpaper_hwnd();
            shared.monitor_rect = rect;
            shared.width = rect.width;
            shared.height = rect.height;
            shared.active_monitor_name = desktop_host->active_monitor_name();
            shared.desktop_mode_name = std::string(slw::host::desktop_mode_name(desktop_host->mode()));
        }
        shared.cv.notify_all();
    };

    auto reload_config_from_disk = [&]() {
        slw::Config reloaded = load_or_default_config(config_path);
        if (!cli.map_override.empty()) reloaded.map = cli.map_override;
        if (cli.fps_override.has_value()) reloaded.fps_cap = *cli.fps_override;
        if (cli.disable_cache) reloaded.enable_disk_cache = false;
        if (cli.ignore_occlusion) reloaded.pause_when_occluded = false;
        bool monitor_changed = false;
        {
            std::scoped_lock lock(shared.mutex);
            monitor_changed = (reloaded.monitor != shared.config.monitor);
            shared.config = reloaded;
            shared.config_reload_pending = true;
        }
        if (monitor_changed) {
            reattach_desktop_host("Monitor setting changed via config reload");
        }
        auto_pause.set_occlusion_enabled(!cli.ignore_occlusion && reloaded.pause_when_occluded);
        auto_pause.evaluate_now();
        sync_interaction_enabled();
        sync_audio_settings();
        shared.cv.notify_all();
        slw::log::info("Config reloaded: map='{}', fps_cap={}, monitor='{}'", reloaded.map, reloaded.fps_cap,
                       reloaded.monitor.empty() ? "primary" : reloaded.monitor);
    };

    slw::host::TrayCallbacks callbacks{};
    callbacks.on_settings_requested = [&]() {
        launch_settings_ui(tray);
    };
    callbacks.on_pause_toggled = [&](bool should_pause) {
        update_pause(slw::PauseReason::Manual, should_pause);
    };
    callbacks.on_audio_mute_toggled = [&](bool should_mute) {
        slw::Config snap_cfg;
        {
            std::scoped_lock lock(shared.mutex);
            shared.config.enable_audio = !should_mute;
            snap_cfg = shared.config;
        }
        sync_audio_settings();
        if (auto sr = slw::save_config_file(config_path, snap_cfg); !sr) {
            slw::log::warn("Tray Mute Audio: failed to save config: {}", sr.error().message);
        }
    };
    callbacks.on_reload_requested = [&]() {
        reload_config_from_disk();
    };
    callbacks.on_taskbar_created = [&]() {
        reattach_desktop_host("Explorer restarted");
    };
    callbacks.on_display_changed = [&](uint32_t w, uint32_t h) {
        slw::log::info("Display changed ({}x{}) -> updating desktop host bounds", w, h);
        if (auto r = desktop_host->update_bounds(); !r) {
            slw::log::error("UpdateBounds failed: {}", r.error().message);
            return;
        }
        const auto rect = desktop_host->primary_monitor_screen_rect();
        auto_pause.set_target_monitor(rect, desktop_host->is_spanning_all_monitors());
        desktop_interaction.set_target_monitor(rect);
        {
            std::scoped_lock lock(shared.mutex);
            shared.monitor_rect = rect;
            shared.width = rect.width;
            shared.height = rect.height;
            shared.active_monitor_name = desktop_host->active_monitor_name();
            shared.display_resize_pending = true;
        }
        shared.cv.notify_all();
    };
    callbacks.on_session_lock_changed = [&](bool locked) {
        update_pause(slw::PauseReason::SessionLocked, locked);
    };
    callbacks.on_session_active_changed = [&](bool connected) {
        update_pause(slw::PauseReason::SessionInactive, !connected);
    };
    callbacks.on_display_power_changed = [&](bool display_on) {
        update_pause(slw::PauseReason::DisplayOff, !display_on);
    };
    callbacks.on_suspend_changed = [&](bool suspended) {
        update_pause(slw::PauseReason::SystemSuspended, suspended);
    };
    callbacks.on_power_status_changed = [&]() {
        auto_pause.evaluate_now();
    };
    auto process_main_thread_pending = [&]() {
        bool need_reattach = false;
        bool need_monitor_switch = false;
        bool need_reload = false;
        {
            std::scoped_lock lock(shared.mutex);
            need_reattach = shared.reattach_pending || shared.gpu_release_requested;
            need_monitor_switch = shared.monitor_switch_pending;
            need_reload = shared.reload_from_disk_pending;
            shared.reload_from_disk_pending = false;
        }
        if (need_reload) {
            reload_config_from_disk();
        } else if (need_monitor_switch) {
            reattach_desktop_host("Monitor switched via IPC");
        } else if (need_reattach) {
            reattach_desktop_host("Deferred Explorer restart re-attach");
        }
    };
    callbacks.on_periodic_check = [&]() {
        auto_pause.evaluate_now();
        process_main_thread_pending();
    };
    callbacks.on_wake = [&]() {
        bool pause_occluded = true;
        {
            std::scoped_lock lock(shared.mutex);
            pause_occluded = !cli.ignore_occlusion && shared.config.pause_when_occluded;
        }
        auto_pause.set_occlusion_enabled(pause_occluded);
        auto_pause.evaluate_now();
        process_main_thread_pending();
    };
    callbacks.on_exit_requested = []() {
        slw::log::info("Exit requested via tray");
    };
    callbacks.on_end_session = [&]() {
        slw::log::info("WM_ENDSESSION received -> stopping render thread and restoring wallpaper");
        perform_shutdown();
    };
    callbacks.on_raw_input = [&](LPARAM l_param) {
        desktop_interaction.on_raw_input(l_param);
    };

    if (auto res = tray.create(std::move(callbacks)); !res) {
        slw::log::error("Failed to create tray watcher window: {}", res.error().message);
        desktop_host->detach();
        if (single_instance_mutex) CloseHandle(single_instance_mutex);
        return 1;
    }

    // Start Named Pipe IPC server (\\.\pipe\slw_ipc, restricted to current user SID)
    auto handle_ipc_request = [&](const slw::ipc::Frame& req) -> slw::ipc::Frame {
        auto make_ack = [](std::string msg) {
            slw::ipc::Frame f{};
            f.msg_type = slw::ipc::MsgType::Ack;
            f.flags = slw::ipc::k_flag_response;
            f.payload = slw::ipc::serialize_ack(slw::ipc::AckPayload{ std::move(msg) });
            return f;
        };
        auto make_err = [](slw::ErrorCode code, std::string msg) {
            slw::ipc::Frame f{};
            f.msg_type = slw::ipc::MsgType::Error;
            f.flags = slw::ipc::k_flag_response | slw::ipc::k_flag_error;
            f.payload =
                slw::ipc::serialize_error(slw::ipc::ErrorPayload{ static_cast<uint32_t>(code), std::move(msg) });
            return f;
        };

        switch (req.msg_type) {
        case slw::ipc::MsgType::LoadMap: {
            auto p = slw::ipc::deserialize_load_map(req.payload);
            if (!p || p->map_name.empty()) {
                return make_err(slw::ErrorCode::InvalidFormat, "Invalid or empty map name");
            }
            slw::Config snap_cfg;
            {
                std::scoped_lock lock(shared.mutex);
                if (!p->game.empty() && !slw::util::equals_ignore_case(p->game, "custom")) {
                    shared.config.game = slw::util::to_lower_ascii(p->game);
                    shared.config.game_dir.clear();
                } else if (!p->game_dir.empty()) {
                    shared.config.game_dir = std::filesystem::path(p->game_dir);
                    shared.config.game.clear();
                }
                shared.config.map = p->map_name;
                shared.config_reload_pending = true;
                snap_cfg = shared.config;
            }
            if (p->persist) {
                if (auto sr = slw::save_config_file(config_path, snap_cfg); !sr) {
                    slw::log::warn("IPC LoadMap: failed to save config: {}", sr.error().message);
                }
            }
            shared.cv.notify_all();
            return make_ack("Loading map " + p->map_name);
        }
        case slw::ipc::MsgType::SetFpsCap: {
            auto p = slw::ipc::deserialize_set_fps_cap(req.payload);
            if (!p || (p->fps_cap != 0u && p->fps_cap != 30u && p->fps_cap != 60u)) {
                return make_err(slw::ErrorCode::ConfigError, "fps_cap must be 0 (uncapped), 30, or 60");
            }
            slw::Config snap_cfg;
            {
                std::scoped_lock lock(shared.mutex);
                shared.config.fps_cap = p->fps_cap;
                shared.config_reload_pending = true;
                snap_cfg = shared.config;
            }
            if (p->persist) {
                if (auto sr = slw::save_config_file(config_path, snap_cfg); !sr) {
                    slw::log::warn("IPC SetFpsCap: failed to save config: {}", sr.error().message);
                }
            }
            shared.cv.notify_all();
            return make_ack("FPS cap updated");
        }
        case slw::ipc::MsgType::SetCameraMode: {
            auto p = slw::ipc::deserialize_set_camera_mode(req.payload);
            if (!p) return make_err(slw::ErrorCode::InvalidFormat, "Invalid SetCameraMode payload");
            if (p->use_override && (p->fov < 20.0f || p->fov > 130.0f)) {
                return make_err(slw::ErrorCode::ConfigError, "Camera FOV must be in [20, 130]");
            }
            slw::Config snap_cfg;
            {
                std::scoped_lock lock(shared.mutex);
                if (p->use_override) {
                    shared.config.camera_override = slw::CameraOverride{ p->origin, p->angles, p->fov };
                } else {
                    shared.config.camera_override.reset();
                }
                shared.config_reload_pending = true;
                snap_cfg = shared.config;
            }
            if (p->persist) {
                if (auto sr = slw::save_config_file(config_path, snap_cfg); !sr) {
                    slw::log::warn("IPC SetCameraMode: failed to save config: {}", sr.error().message);
                }
            }
            shared.cv.notify_all();
            return make_ack("Camera mode updated");
        }
        case slw::ipc::MsgType::Pause:
            update_pause(slw::PauseReason::Manual, true);
            return make_ack("Paused");
        case slw::ipc::MsgType::Resume:
            update_pause(slw::PauseReason::Manual, false);
            return make_ack("Resumed");
        case slw::ipc::MsgType::QueryTelemetry: {
            slw::ipc::TelemetryPayload tel{};
            {
                std::scoped_lock lock(shared.mutex);
                tel.fps = shared.last_measured_fps;
                tel.fps_cap = shared.config.fps_cap;
                tel.avg_rec_cpu_ms = shared.last_avg_rec_cpu_ms;
                tel.avg_wall_ms = shared.last_avg_frame_cpu_ms;
                tel.draw_calls = shared.last_draw_calls;
                tel.total_frames = shared.total_frames_rendered;
                tel.recoveries = shared.total_device_lost_recoveries;
                tel.current_map = shared.loaded_map_name.empty() ? shared.config.map : shared.loaded_map_name;
                tel.current_game = shared.loaded_game_id.empty() ? shared.config.game : shared.loaded_game_id;
                tel.current_game_dir = shared.loaded_game_dir.empty() ? shared.config.game_dir.generic_string()
                                                                      : shared.loaded_game_dir;
                tel.active_monitor = shared.active_monitor_name;
                tel.desktop_mode = shared.desktop_mode_name;
                tel.last_load_ms = shared.last_load_ms;
                tel.last_load_cache_hit = shared.last_load_cache_hit;
            }
            tel.ram_mb = query_working_set_mb();
            const uint32_t mask = shared.pause_state.reasons();
            tel.paused = (mask != 0u);
            tel.pause_reasons = slw::format_pause_reasons(mask);
            {
                const auto astats = audio_engine.stats();
                tel.steam_audio_active = astats.steam_audio_active;
                tel.embree_active = astats.embree_active;
                tel.probe_bake_in_progress = astats.probe_bake_in_progress;
                tel.probe_count = astats.probe_count;
                tel.audio_active_voices = astats.active_voices;
            }

            slw::ipc::Frame f{};
            f.msg_type = slw::ipc::MsgType::Telemetry;
            f.flags = slw::ipc::k_flag_response;
            f.payload = slw::ipc::serialize_telemetry(tel);
            return f;
        }
        case slw::ipc::MsgType::GetConfig: {
            slw::Config snap_cfg;
            {
                std::scoped_lock lock(shared.mutex);
                snap_cfg = shared.config;
            }
            slw::ipc::Frame f{};
            f.msg_type = slw::ipc::MsgType::ConfigData;
            f.flags = slw::ipc::k_flag_response;
            f.payload = slw::ipc::serialize_config_data(snap_cfg);
            return f;
        }
        case slw::ipc::MsgType::SetSettings: {
            auto p = slw::ipc::deserialize_set_settings(req.payload);
            if (!p) return make_err(slw::ErrorCode::InvalidFormat, "Invalid SetSettings payload");
            if (p->exposure <= 0.0f || p->exposure > 32.0f) {
                return make_err(slw::ErrorCode::ConfigError, "Exposure must be in (0, 32]");
            }
            slw::Config snap_cfg;
            bool monitor_changed = false;
            {
                std::scoped_lock lock(shared.mutex);
                monitor_changed = (p->monitor != shared.config.monitor);
                shared.config.exposure = p->exposure;
                shared.config.pause_when_occluded = p->pause_when_occluded;
                shared.config.pause_on_battery = p->pause_on_battery;
                shared.config.monitor = p->monitor;
                shared.config.enable_disk_cache = p->enable_disk_cache;
                shared.config.enable_head_tracking = p->enable_head_tracking;
                shared.config.enable_desktop_click = p->enable_desktop_click;
                shared.config.game_dir = std::filesystem::path(p->game_dir);
                if (slw::util::equals_ignore_case(shared.config.game, "custom")) shared.config.game.clear();
                shared.config_reload_pending = true;
                if (monitor_changed) shared.monitor_switch_pending = true;
                snap_cfg = shared.config;
            }
            sync_interaction_enabled();
            if (p->persist) {
                if (auto sr = slw::save_config_file(config_path, snap_cfg); !sr) {
                    slw::log::warn("IPC SetSettings: failed to save config: {}", sr.error().message);
                }
            }
            tray.wake_main_thread();
            shared.cv.notify_all();
            return make_ack("Settings updated");
        }
        case slw::ipc::MsgType::SetGraphics: {
            auto p = slw::ipc::deserialize_set_graphics(req.payload);
            if (!p || !slw::is_valid_graphics_config(p->graphics)) {
                return make_err(slw::ErrorCode::InvalidFormat, "Invalid SetGraphics payload");
            }
            slw::Config snap_cfg;
            {
                std::scoped_lock lock(shared.mutex);
                shared.config.graphics = p->graphics;
                shared.config_reload_pending = true;
                snap_cfg = shared.config;
            }
            if (p->persist) {
                if (auto sr = slw::save_config_file(config_path, snap_cfg); !sr) {
                    slw::log::warn("IPC SetGraphics: failed to save config: {}", sr.error().message);
                }
            }
            shared.cv.notify_all();
            return make_ack("Graphics settings updated");
        }
        case slw::ipc::MsgType::SetAudio: {
            auto p = slw::ipc::deserialize_set_audio(req.payload);
            if (!p) {
                return make_err(slw::ErrorCode::InvalidFormat, "Invalid SetAudio payload");
            }
            slw::Config snap_cfg;
            {
                std::scoped_lock lock(shared.mutex);
                shared.config.enable_audio = p->enable_audio;
                shared.config.audio_volume = p->audio_volume;
                shared.config.auto_mute_other_audio = p->auto_mute_other_audio;
                shared.config.mute_when_paused = p->mute_when_paused;
                shared.config.audio_ambience_volume = p->audio_ambience_volume;
                shared.config.audio_music_volume = p->audio_music_volume;
                shared.config.audio_sfx_volume = p->audio_sfx_volume;
                shared.config.audio_dialogue_volume = p->audio_dialogue_volume;
                shared.config.audio_output_mode = p->audio_output_mode;
                shared.config.audio_acoustics_quality = p->audio_acoustics_quality;
                snap_cfg = shared.config;
            }
            sync_audio_settings();
            if (p->persist) {
                if (auto sr = slw::save_config_file(config_path, snap_cfg); !sr) {
                    slw::log::warn("IPC SetAudio: failed to save config: {}", sr.error().message);
                }
            }
            return make_ack("Audio settings updated");
        }
        case slw::ipc::MsgType::ListGames: {
            std::filesystem::path custom_game_dir;
            {
                std::scoped_lock lock(shared.mutex);
                custom_game_dir = shared.config.game_dir;
            }
            const auto discovered = slw::vfs::discover_installed_games();
            std::vector<slw::ipc::GameEntry> entries;
            entries.reserve(discovered.size() + 1u);
            const std::string custom_key =
                custom_game_dir.empty() ? std::string{} : normalize_path_key(custom_game_dir);
            bool custom_matched = false;
            for (const auto& g : discovered) {
                if (!custom_key.empty() && normalize_path_key(g.game_dir) == custom_key) {
                    custom_matched = true;
                }
                entries.push_back(
                    slw::ipc::GameEntry{ g.id, g.display_name, g.game_dir.generic_string(), false });
            }
            if (!custom_game_dir.empty() && !custom_matched) {
                std::string leaf = custom_game_dir.filename().string();
                if (leaf.empty()) leaf = custom_game_dir.generic_string();
                entries.push_back(slw::ipc::GameEntry{ "custom", "Custom (" + leaf + ")",
                                                       custom_game_dir.generic_string(), true });
            }
            slw::ipc::Frame f{};
            f.msg_type = slw::ipc::MsgType::GameList;
            f.flags = slw::ipc::k_flag_response;
            f.payload = slw::ipc::serialize_game_list(entries);
            return f;
        }
        case slw::ipc::MsgType::ListMaps: {
            auto req_payload = slw::ipc::deserialize_list_maps(req.payload);
            if (!req_payload) {
                return make_err(req_payload.error().code, req_payload.error().message);
            }
            std::vector<std::string> maps;
            if (!req_payload->game.empty() || !req_payload->game_dir.empty()) {
                std::filesystem::path target_dir;
                if (!req_payload->game_dir.empty()) {
                    target_dir = std::filesystem::path(req_payload->game_dir);
                } else if (!slw::util::equals_ignore_case(req_payload->game, "custom")) {
                    if (auto found = slw::vfs::find_game_dir(req_payload->game)) {
                        target_dir = *found;
                    }
                } else {
                    std::scoped_lock lock(shared.mutex);
                    target_dir = shared.config.game_dir;
                }
                if (!target_dir.empty()) {
                    maps = slw::vfs::list_available_maps(target_dir);
                }
            } else {
                slw::Config cfg_snap;
                {
                    std::scoped_lock lock(shared.mutex);
                    maps = shared.available_maps;
                    cfg_snap = shared.config;
                }
                // If daemon started paused before RenderThread mounted VFS, enumerate on demand.
                if (maps.empty()) {
                    if (auto resolved = resolve_base_game_dir(cfg_snap)) {
                        maps = slw::vfs::list_available_maps(resolved->game_dir);
                        if (!maps.empty()) {
                            std::scoped_lock lock(shared.mutex);
                            if (shared.available_maps.empty()) shared.available_maps = maps;
                        }
                    }
                }
            }
            slw::ipc::Frame f{};
            f.msg_type = slw::ipc::MsgType::MapList;
            f.flags = slw::ipc::k_flag_response;
            f.payload = slw::ipc::serialize_map_list(maps);
            return f;
        }
        case slw::ipc::MsgType::ListMonitors: {
            const auto mons = slw::host::enumerate_monitors();
            std::vector<slw::ipc::MonitorEntry> entries;
            entries.reserve(mons.size());
            for (const auto& m : mons) {
                entries.push_back(slw::ipc::MonitorEntry{ m.index, m.device_name, m.friendly_name, m.rect.x, m.rect.y,
                                                          m.rect.width, m.rect.height, m.is_primary });
            }
            slw::ipc::Frame f{};
            f.msg_type = slw::ipc::MsgType::MonitorList;
            f.flags = slw::ipc::k_flag_response;
            f.payload = slw::ipc::serialize_monitor_list(entries);
            return f;
        }
        case slw::ipc::MsgType::ClearCache: {
            std::filesystem::path cache_dir;
            {
                std::scoped_lock lock(shared.mutex);
                cache_dir = resolve_cache_dir(shared.config);
            }
            auto cleared = slw::scene::clear_disk_cache(cache_dir);
            if (!cleared) {
                return make_err(cleared.error().code, cleared.error().message);
            }
            return make_ack(std::format("Cleared {} cache file(s)", *cleared));
        }
        case slw::ipc::MsgType::ReloadConfig: {
            {
                std::scoped_lock lock(shared.mutex);
                shared.reload_from_disk_pending = true;
            }
            tray.wake_main_thread();
            return make_ack("Reloading config");
        }
        default:
            return make_err(slw::ErrorCode::UnsupportedFeature, "Unknown IPC message type");
        }
    };

    const std::wstring pipe_name =
        cli.ipc_pipe_override.empty() ? std::wstring(slw::ipc::k_default_pipe_name) : cli.ipc_pipe_override;
    if (auto ipc_res = ipc_server.start(handle_ipc_request, pipe_name, "0.2.0"); !ipc_res) {
        slw::log::warn("IPC server failed to start: {}", ipc_res.error().message);
    } else {
        slw::log::info("IPC server listening on named pipe");
    }

    if (auto ap_res = auto_pause.start(desktop_host->primary_monitor_screen_rect(), apply_auto_pause_snapshot,
                                       desktop_host->is_spanning_all_monitors(),
                                       !cli.ignore_occlusion && config.pause_when_occluded);
        !ap_res) {
        slw::log::warn("AutoPauseWatcher failed to start: {}", ap_res.error().message);
    }

    if (auto di_res = desktop_interaction.start(tray.hwnd(), desktop_host->primary_monitor_screen_rect(),
                                                [&](float norm_x, float norm_y) {
                                                    std::scoped_lock lock(shared.mutex);
                                                    if (shared.pause_state.is_paused() ||
                                                        !shared.config.enable_desktop_click ||
                                                        !shared.active_sim_thread) {
                                                        return;
                                                    }
                                                    const auto [iw, ih] = slw::resolve_internal_resolution(
                                                        shared.width, shared.height, shared.config.graphics.resolution);
                                                    const float aspect =
                                                        static_cast<float>(std::max<uint32_t>(1u, iw)) /
                                                        static_cast<float>(std::max<uint32_t>(1u, ih));
                                                    slw::log::info("Desktop click ({:.3f}, {:.3f}) -> sim", norm_x,
                                                                   norm_y);
                                                    shared.active_sim_thread->push_screen_click(norm_x, norm_y, aspect);
                                                });
        !di_res) {
        slw::log::warn("DesktopInteractionWatcher failed to start: {}", di_res.error().message);
    } else {
        sync_interaction_enabled();
    }

    if (cli.smoke_test_seconds > 0 && tray.hwnd()) {
        slw::log::info("Smoke test mode enabled ({} s, ignoreOcclusion={})", cli.smoke_test_seconds,
                       cli.ignore_occlusion ? "true" : "false");
        SetTimer(tray.hwnd(), k_smoke_test_timer_id, cli.smoke_test_seconds * 1000u,
                 [](HWND hwnd, UINT, UINT_PTR id, DWORD) {
                     KillTimer(hwnd, id);
                     PostQuitMessage(0);
                 });
    }

    if (auto am_res = audio_mute_watcher.start(
            [&](bool external_active) { audio_engine.set_external_mute(external_active); },
            config.auto_mute_other_audio);
        !am_res) {
        slw::log::warn("AudioMuteWatcher failed to start: {}", am_res.error().message);
    }
    sync_audio_settings();

    render_thread = std::jthread([&](std::stop_token) { run_render_thread(shared, tray, audio_engine); });

    const int exit_code = tray.run_message_loop();
    perform_shutdown();

    if (single_instance_mutex) {
        ReleaseMutex(single_instance_mutex);
        CloseHandle(single_instance_mutex);
    }

    slw::log::info("slw-daemon summary | frames={} | lastFps={:.1f} | avgRecCpu={:.3f}ms maxRecCpu={:.3f}ms | "
                   "avgWall={:.2f}ms maxWall={:.2f}ms | drawCalls={} | RAM={:.1f} MB | recoveries={}",
                   shared.total_frames_rendered, shared.last_measured_fps, shared.last_avg_rec_cpu_ms,
                   shared.last_max_rec_cpu_ms, shared.last_avg_frame_cpu_ms, shared.last_max_frame_cpu_ms,
                   shared.last_draw_calls, query_working_set_mb(), shared.total_device_lost_recoveries);
    slw::log::info("slw-daemon exited cleanly (code={})", exit_code);
    slw::log::set_log_file({});
    return exit_code;
}
