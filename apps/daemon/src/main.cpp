#include "daemon_internal.hpp"
#include "slw/core/log.hpp"
#include "slw/core/log_file.hpp"
#include "slw/core/string_util.hpp"
#include "slw/host/audio_mute_watcher.hpp"
#include "slw/ipc/pipe_win32.hpp"
#include "slw/ipc/protocol.hpp"
#include "slw/rhi/vulkan/vk_device.hpp"
#include "slw/vfs/steam.hpp"

#include <windows.h>

#include <shellapi.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <format>

namespace {

using namespace slw::daemon;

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


} // namespace

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    using namespace slw::daemon;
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
