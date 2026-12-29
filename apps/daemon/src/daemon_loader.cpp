#include "daemon_internal.hpp"
#include "slw/core/file_util.hpp"
#include "slw/core/log.hpp"
#include "slw/core/map_override.hpp"
#include "slw/core/string_util.hpp"
#include "slw/formats/bsp.hpp"
#include "slw/formats/vmt.hpp"
#include "slw/scene/scene_builder.hpp"
#include "slw/scene/scene_cache.hpp"
#include "slw/vfs/steam.hpp"
#include "slw_shader_dir.hpp"

#include <windows.h>

#include <psapi.h>
#include <shellapi.h>

#include <algorithm>
#include <chrono>
#include <format>

namespace slw::daemon {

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


slw::VoidResult AsyncMapLoader::ensure_vfs_mounted(const slw::Config& cfg, std::optional<std::vector<std::string>>& out_maps,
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


AsyncLoadResult AsyncMapLoader::execute_load(uint64_t gen, const slw::Config& cfg, std::atomic<bool>* cancel_flag) {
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


void AsyncMapLoader::run(std::stop_token st) {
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


} // namespace slw::daemon
