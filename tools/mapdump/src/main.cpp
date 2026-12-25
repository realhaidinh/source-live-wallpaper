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
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct CliOptions {
    std::filesystem::path hl2_dir;
    std::string map_name;
    bool all_backgrounds = false;
    bool verify_vtf_decode = false;
};

void print_usage() {
    std::printf("Usage: slw-mapdump [options]\n"
                "  --hl2-dir <path>      Path to Half-Life 2 'hl2' directory (auto-detected if omitted)\n"
                "  --map <name>          Map name (e.g. background01 or maps/background01.bsp)\n"
                "  --all-backgrounds     Dump background01..background07\n"
                "  --verify-vtf-decode   Fully decode every referenced VTF (not just headers)\n");
}

bool parse_args(int argc, char** argv, CliOptions& opt) {
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--hl2-dir" && i + 1 < argc) {
            opt.hl2_dir = argv[++i];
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
            std::fprintf(stderr, "Unknown argument: %.*s\n", static_cast<int>(arg.size()), arg.data());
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
        std::fprintf(stderr, "[ERROR] Failed to read '%s': %s\n", map_virtual_path.c_str(),
                     bsp_bytes_res.error().message.c_str());
        return 1;
    }

    auto bsp_res = slw::formats::parse_bsp(bsp_bytes_res->data);
    if (!bsp_res) {
        std::fprintf(stderr, "[ERROR] Failed to parse BSP '%s': %s\n", map_virtual_path.c_str(),
                     bsp_res.error().message.c_str());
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
            std::fprintf(stderr, "[WARN] Failed to mount pakfile: %s\n", m.error().message.c_str());
        }
    } else {
        vfs.unmount_pakfile();
    }

    std::printf("======================================================================\n");
    std::printf("Map: %s\n", map_virtual_path.c_str());
    std::printf("  BSP Version : %d (revision %d) | Lighting Pair: %s\n", bsp.version, bsp.map_revision,
                bsp.using_hdr ? "HDR (58+53)" : "LDR (7+8)");
    std::printf("  Geometry    : models=%zu, faces=%zu, verts=%zu, disps=%zu, dispVerts=%zu\n", bsp.models.size(),
                bsp.faces.size(), bsp.vertices.size(), bsp.disp_infos.size(), bsp.disp_verts.size());
    std::printf("  Visibility  : nodes=%zu, leafs=%zu, clusters=%u, lightingSamples=%zu, pakEntries=%zu\n",
                bsp.nodes.size(), bsp.leafs.size(), bsp.visibility.num_clusters, bsp.lighting.size(), pak_file_count);

    if (auto cam = slw::formats::resolve_initial_camera(bsp.entities)) {
        const int32_t leaf = bsp.find_leaf_for_point(cam->origin);
        std::printf("  Camera      : origin=(%.2f, %.2f, %.2f) angles=(%.2f, %.2f, %.2f) fov43=%.1f (%s) leaf=%d\n",
                    cam->origin.x, cam->origin.y, cam->origin.z, cam->angles.x, cam->angles.y, cam->angles.z,
                    cam->fov43, cam->fov_from_env_zoom ? "env_zoom" : "viewcontrol/default", leaf);
    } else {
        std::printf("  Camera      : <none>\n");
    }

    if (auto sky = slw::formats::extract_sky_camera(bsp.entities)) {
        std::printf("  3D Skybox   : origin=(%.1f, %.1f, %.1f) scale=%.1f fog=%s\n", sky->origin.x, sky->origin.y,
                    sky->origin.z, sky->scale, sky->fog_enabled ? "on" : "off");
    } else {
        std::printf("  3D Skybox   : <none>\n");
    }

    const auto brushes = slw::formats::collect_renderable_brush_entities(bsp.entities);
    size_t disabled_brushes = 0;
    for (const auto& b : brushes) {
        if (b.start_disabled) ++disabled_brushes;
    }
    std::printf("  Brushes     : %zu renderable (%zu StartDisabled=1)\n", brushes.size(), disabled_brushes);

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

    std::printf(
        "  Materials   : %zu unique | %zu patched | %zu fallback | %zu missing | alphatest=%zu translucent=%zu\n",
        unique_mats.size(), patched_count, fallback_count, missing_vmts, alpha_test_count, translucent_count);
    std::printf("  Resolved Shaders:\n");
    for (const auto& [sh, cnt] : resolved_shader_counts) {
        std::printf("    - %-28s : %zu\n", sh.c_str(), cnt);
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

    std::printf("  VTF Textures: %zu unique | %zu missing | %zu errors\n", unique_vtf_paths.size(), missing_vtfs,
                decode_errors);
    for (const auto& [fmt, cnt] : vtf_format_counts) {
        std::printf("    - %-32s : %zu\n", fmt.c_str(), cnt);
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

    if (opt.hl2_dir.empty()) {
        auto found = slw::vfs::find_hl2_game_dir();
        if (!found) {
            std::fprintf(stderr, "Unable to auto-detect HL2: %s\nPass --hl2-dir explicitly.\n",
                         found.error().message.c_str());
            return 1;
        }
        opt.hl2_dir = *found;
    }

    std::filesystem::path mount_dir = opt.hl2_dir;
    std::string resolved_map_name = opt.map_name;
    if (!opt.all_backgrounds) {
        const auto resolved = slw::vfs::resolve_hl2_map_game_dir(opt.hl2_dir, opt.map_name);
        mount_dir = resolved.game_dir;
        resolved_map_name = resolved.map_name;
    }

    std::printf("HL2 Game Dir: %s\n", mount_dir.string().c_str());

    slw::vfs::FileSystem vfs;
    if (auto res = vfs.mount_game_directory(mount_dir); !res) {
        std::fprintf(stderr, "Failed to mount game directory: %s\n", res.error().message.c_str());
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
