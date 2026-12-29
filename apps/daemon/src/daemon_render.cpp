#include "daemon_internal.hpp"
#include "slw/core/log.hpp"
#include "slw/core/math.hpp"
#include "slw/core/string_util.hpp"
#include "slw/renderer/renderer.hpp"
#include "slw/rhi/vulkan/vk_device.hpp"
#include "slw/sim/sim_world.hpp"
#include "slw/sim/snapshot_interpolation.hpp"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>

namespace slw::daemon {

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

} // namespace slw::daemon
