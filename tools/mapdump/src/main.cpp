#include "slw/core/log.hpp"
#include "slw/core/string_util.hpp"
#include "slw/formats/bsp.hpp"
#include "slw/formats/entity.hpp"
#include "slw/formats/vmt.hpp"
#include "slw/formats/vtf.hpp"
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"

#include <cstdio>
#include <filesystem>
#include <map>
#include <print>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct CliOptions {
    std::string game_id;
    std::filesystem::path game_dir;
    std::string map_name;
    bool all_backgrounds = false;
    bool verify_vtf_decode = false;
};

void print_usage() {
    std::print("Usage: slw-mapdump [options]\n"
               "  --game <id>           Source game ID to auto-detect (e.g. hl2, bms)\n"
               "  --game-dir <path>     Path to Source game/mod directory (auto-detected if omitted)\n"
               "  --hl2-dir <path>      Alias for --game-dir\n"
               "  --map <name>          Map name (e.g. background01 or maps/background01.bsp)\n"
               "  --all-backgrounds     Dump background01..background07\n"
               "  --verify-vtf-decode   Fully decode every referenced VTF (not just headers)\n");
}

bool parse_args(int argc, char** argv, CliOptions& opt) {
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--game" && i + 1 < argc) {
            opt.game_id = argv[++i];
        } else if ((arg == "--hl2-dir" || arg == "--game-dir") && i + 1 < argc) {
            opt.game_dir = argv[++i];
        } else if (arg == "--map" && i + 1 < argc) {
            opt.map_name = argv[++i];
        } else if (arg == "--all-backgrounds") {
            opt.all_backgrounds = true;
        } else if (arg == "--verify-vtf-decode") {
            opt.verify_vtf_decode = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage();
            return false;
        } else {
            std::println(stderr, "Unknown argument: {}", arg);
            print_usage();
            return false;
        }
    }
    if (!opt.all_backgrounds && opt.map_name.empty()) {
        opt.map_name = "background05";
    }
    return true;
}

int dump_single_map(slw::vfs::FileSystem& vfs, const std::string& map_virtual_path, bool verify_vtf_decode) {
    auto bsp_bytes_res = vfs.read_file(map_virtual_path);
    if (!bsp_bytes_res) {
        std::println(stderr, "[ERROR] Failed to read '{}': {}", map_virtual_path, bsp_bytes_res.error().message);
        return 1;
    }

    auto bsp_res = slw::formats::parse_bsp(bsp_bytes_res->data);
    if (!bsp_res) {
        std::println(stderr, "[ERROR] Failed to parse BSP '{}': {}", map_virtual_path, bsp_res.error().message);
        return 1;
    }
    const slw::formats::BspFile& bsp = *bsp_res;

    // Extract & mount pakfile for this map
    auto pak_res = slw::formats::extract_bsp_pakfile(bsp_bytes_res->data);
    size_t pak_file_count = 0;
    if (pak_res && !pak_res->empty()) {
        auto pak_archive = slw::vfs::PakfileArchive::open_non_owning(*pak_res);
        if (pak_archive) pak_file_count = (*pak_archive)->file_count();
        if (auto m = vfs.mount_pakfile(std::move(*pak_res)); !m) {
            std::println(stderr, "[WARN] Failed to mount pakfile: {}", m.error().message);
        }
    } else {
        vfs.unmount_pakfile();
    }

    std::println("======================================================================");
    std::println("Map: {}", map_virtual_path);
    std::println("  BSP Version : {} (revision {}) | Lighting Pair: {}", bsp.version, bsp.map_revision,
                 bsp.using_hdr ? "HDR (58+53)" : "LDR (7+8)");
    std::println("  Geometry    : models={}, faces={}, verts={}, disps={}, dispVerts={}", bsp.models.size(),
                 bsp.faces.size(), bsp.vertices.size(), bsp.disp_infos.size(), bsp.disp_verts.size());
    std::println("  Visibility  : nodes={}, leafs={}, clusters={}, lightingSamples={}, pakEntries={}",
                 bsp.nodes.size(), bsp.leafs.size(), bsp.visibility.num_clusters, bsp.lighting.size(), pak_file_count);

    if (auto cam = slw::formats::resolve_initial_camera(bsp.entities)) {
        const int32_t leaf = bsp.find_leaf_for_point(cam->origin);
        std::println("  Camera      : origin=({:.2f}, {:.2f}, {:.2f}) angles=({:.2f}, {:.2f}, {:.2f}) fov43={:.1f} ({}) leaf={}",
                     cam->origin.x, cam->origin.y, cam->origin.z, cam->angles.x, cam->angles.y, cam->angles.z,
                     cam->fov43, cam->fov_from_env_zoom ? "env_zoom" : "viewcontrol/default", leaf);
    } else {
        std::println("  Camera      : <none>");
    }

    if (auto sky = slw::formats::extract_sky_camera(bsp.entities)) {
        std::println("  3D Skybox   : origin=({:.1f}, {:.1f}, {:.1f}) scale={:.1f} fog={}", sky->origin.x, sky->origin.y,
                     sky->origin.z, sky->scale, sky->fog_enabled ? "on" : "off");
    } else {
        std::println("  3D Skybox   : <none>");
    }

    const auto brushes = slw::formats::collect_renderable_brush_entities(bsp.entities);
    size_t disabled_brushes = 0;
    for (const auto& b : brushes) {
        if (b.start_disabled) ++disabled_brushes;
    }
    std::println("  Brushes     : {} renderable ({} StartDisabled=1)", brushes.size(), disabled_brushes);

    // Resolve all unique materials referenced by tex_data_strings
    std::set<std::string> unique_mats;
    for (const auto& s : bsp.tex_data_strings) {
        if (!s.empty()) unique_mats.insert(s);
    }

    std::map<std::string, size_t> resolved_shader_counts;
    std::set<std::string> unique_vtf_paths;
    size_t patched_count = 0;
    size_t fallback_count = 0;
    size_t missing_vmts = 0;
    size_t alpha_test_count = 0;
    size_t translucent_count = 0;

    for (const auto& mat_name : unique_mats) {
        auto vmt_res = slw::formats::load_and_resolve_vmt(vfs, mat_name);
        if (!vmt_res) {
            ++missing_vmts;
            continue;
        }
        const auto& m = *vmt_res;
        resolved_shader_counts[m.raw_shader_name]++;
        if (m.was_patched) ++patched_count;
        if (m.used_fallback) ++fallback_count;
        if (m.alpha_test) ++alpha_test_count;
        if (m.translucent) ++translucent_count;

        for (const auto& tex : { m.base_texture, m.base_texture2, m.hdr_compressed_texture, m.bump_map, m.bump_map2,
                                 m.env_map_mask, m.refract_texture }) {
            if (!tex.empty()) unique_vtf_paths.insert(tex);
        }
    }

    std::println(
        "  Materials   : {} unique | {} patched | {} fallback | {} missing | alphatest={} translucent={}",
        unique_mats.size(), patched_count, fallback_count, missing_vmts, alpha_test_count, translucent_count);
    std::println("  Resolved Shaders:");
    for (const auto& [sh, cnt] : resolved_shader_counts) {
        std::println("    - {:<28} : {}", sh, cnt);
    }

    std::map<std::string, size_t> vtf_format_counts;
    size_t missing_vtfs = 0;
    size_t decode_errors = 0;

    for (const auto& vtf_path : unique_vtf_paths) {
        auto raw_vtf = vfs.read_file(vtf_path);
        if (!raw_vtf) {
            ++missing_vtfs;
            continue;
        }
        if (verify_vtf_decode) {
            auto parsed = slw::formats::parse_vtf(raw_vtf->data);
            if (!parsed) {
                ++decode_errors;
                vtf_format_counts["<decode_error:" + parsed.error().message + ">"]++;
            } else {
                const std::string key =
                    std::string(slw::formats::vtf_image_format_name(parsed->header.high_res_format)) + " -> " +
                    std::string(slw::formats::gpu_texture_format_name(parsed->gpu_format));
                vtf_format_counts[key]++;
            }
        } else {
            auto hdr = slw::formats::inspect_vtf_header(raw_vtf->data);
            if (!hdr) {
                ++decode_errors;
            } else {
                const std::string key = std::string(slw::formats::vtf_image_format_name(hdr->high_res_format)) + " (v" +
                                        std::to_string(hdr->version_major) + "." + std::to_string(hdr->version_minor) +
                                        ")";
                vtf_format_counts[key]++;
            }
        }
    }

    std::println("  VTF Textures: {} unique | {} missing | {} errors", unique_vtf_paths.size(), missing_vtfs,
                 decode_errors);
    for (const auto& [fmt, cnt] : vtf_format_counts) {
        std::println("    - {:<32} : {}", fmt, cnt);
    }

    vfs.unmount_pakfile();
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    slw::log::set_level(slw::log::Level::Warn);

    CliOptions opt{};
    if (!parse_args(argc, argv, opt)) {
        return 1;
    }

    if (opt.game_dir.empty()) {
        if (!opt.game_id.empty()) {
            auto found = slw::vfs::find_game_dir(opt.game_id);
            if (!found) {
                std::println(stderr, "Unable to locate game '{}': {}\nPass --game-dir explicitly.", opt.game_id,
                             found.error().message);
                return 1;
            }
            opt.game_dir = *found;
        } else {
            auto found = slw::vfs::find_hl2_game_dir();
            if (!found) {
                std::println(stderr, "Unable to auto-detect HL2: {}\nPass --game or --game-dir explicitly.",
                             found.error().message);
                return 1;
            }
            opt.game_dir = *found;
        }
    }

    std::filesystem::path mount_dir = opt.game_dir;
    std::string resolved_map_name = opt.map_name;
    if (!opt.all_backgrounds) {
        const auto resolved = slw::vfs::resolve_map_game_dir(opt.game_dir, opt.map_name);
        mount_dir = resolved.game_dir;
        resolved_map_name = resolved.map_name;
    }

    std::println("Game Dir: {}", mount_dir.string());

    slw::vfs::FileSystem vfs;
    if (auto res = vfs.mount_game_directory(mount_dir); !res) {
        std::println(stderr, "Failed to mount game directory: {}", res.error().message);
        return 1;
    }

    std::vector<std::string> maps;
    if (opt.all_backgrounds) {
        for (int i = 1; i <= 7; ++i) {
            maps.push_back("maps/background0" + std::to_string(i) + ".bsp");
        }
    } else {
        maps.push_back(slw::util::normalize_map_virtual_path(resolved_map_name, false));
    }

    int failures = 0;
    for (const auto& m : maps) {
        failures += dump_single_map(vfs, m, opt.verify_vtf_decode);
    }
    return failures == 0 ? 0 : 1;
}
