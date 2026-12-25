#include "slw/core/log.hpp"
#include "slw/core/string_util.hpp"
#include "slw/formats/ani.hpp"
#include "slw/formats/bsp.hpp"
#include "slw/formats/mdl.hpp"
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <print>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct CliOptions {
    std::filesystem::path hl2_dir;
    std::vector<std::string> models;
    std::string map_name;
    bool all_background_props = false;
    bool dump_bones = false;
    bool dump_sequences = false;
    bool verify_math = true;
    int max_seq_print = 20;
};

void print_usage() {
    std::print("Usage: slw-mdldump [options]\n"
               "  --hl2-dir <path>        Path to Half-Life 2 'hl2' directory (auto-detected if omitted)\n"
               "  --model <path>          Virtual MDL path (repeatable, e.g. models/humans/group01/male_07.mdl)\n"
               "  --map <name>            Inspect all prop_dynamic / npc_* models referenced in a BSP map\n"
               "  --all-background-props  Inspect all prop_dynamic / npc_* models across background01..07\n"
               "  --bones                 Print full bone hierarchy\n"
               "  --sequences             Print sequence list (up to --max-seq)\n"
               "  --max-seq <n>           Max sequences to print per model (default: 20)\n");
}

bool parse_args(int argc, char** argv, CliOptions& opt) {
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--hl2-dir" && i + 1 < argc) {
            opt.hl2_dir = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            opt.models.emplace_back(argv[++i]);
        } else if (arg == "--map" && i + 1 < argc) {
            opt.map_name = argv[++i];
        } else if (arg == "--all-background-props") {
            opt.all_background_props = true;
        } else if (arg == "--bones") {
            opt.dump_bones = true;
        } else if (arg == "--sequences") {
            opt.dump_sequences = true;
        } else if (arg == "--max-seq" && i + 1 < argc) {
            const std::string_view val_str(argv[++i]);
            const auto parsed = slw::util::parse_int(val_str);
            if (!parsed) {
                std::println(stderr, "Invalid value for --max-seq: {}", val_str);
                return false;
            }
            opt.max_seq_print = std::max(0, *parsed);
        } else if (arg == "-h" || arg == "--help") {
            print_usage();
            return false;
        } else {
            std::println(stderr, "Unknown argument: {}", arg);
            print_usage();
            return false;
        }
    }
    if (opt.models.empty() && opt.map_name.empty() && !opt.all_background_props) {
        opt.models = {
            "models/humans/group01/male_07.mdl",
            "models/police.mdl",
            "models/combine_soldier.mdl",
            "models/crow.mdl",
            "models/gman.mdl",
        };
    }
    return true;
}

glm::mat4 trs_to_mat4(const glm::vec3& pos, const glm::quat& rot) noexcept {
    glm::mat4 m = glm::mat4_cast(rot);
    m[3] = glm::vec4(pos, 1.0f);
    return m;
}

glm::mat4 pose_to_bone_to_mat4(const std::array<glm::vec4, 3>& rows) noexcept {
    // Convert row-major 3x4 to column-major glm::mat4
    glm::mat4 m(1.0f);
    for (int col = 0; col < 4; ++col) {
        m[col][0] = rows[0][col];
        m[col][1] = rows[1][col];
        m[col][2] = rows[2][col];
        m[col][3] = (col == 3) ? 1.0f : 0.0f;
    }
    return m;
}

int dump_model(const slw::vfs::FileSystem& vfs, const std::string& model_path, const CliOptions& opt) {
    auto skel_res = slw::formats::load_model_skeleton_from_vfs(vfs, model_path, true);
    if (!skel_res) {
        std::println(stderr, "[ERROR] Failed to load skeleton '{}': {}", model_path, skel_res.error().message);
        return 1;
    }
    const auto& skel = *skel_res;

    // Also verify VVD bone weights/indices bounds if .vvd/.vtx exist
    auto mdl_res = slw::formats::load_static_model_from_vfs(vfs, model_path);
    uint32_t total_verts = 0;
    uint32_t bad_bone_idx_verts = 0;
    uint32_t bad_weight_verts = 0;
    if (mdl_res) {
        for (const auto& mesh : mdl_res->meshes) {
            for (const auto& v : mesh.vertices) {
                ++total_verts;
                float w_sum = 0.0f;
                const uint8_t n = std::min<uint8_t>(v.num_bones, 3u);
                for (uint8_t k = 0; k < n; ++k) {
                    w_sum += v.bone_weights[k];
                    if (v.bone_indices[k] >= skel.bones.size()) {
                        ++bad_bone_idx_verts;
                        break;
                    }
                }
                if (n > 0 && std::abs(w_sum - 1.0f) > 0.02f) {
                    ++bad_weight_verts;
                }
            }
        }
    }

    // Verify radian_euler_to_quat vs stored bone.quat and rest_world * pose_to_bone == Identity
    float max_quat_err = 0.0f;
    float max_bind_err = 0.0f;
    std::vector<glm::mat4> rest_world(skel.bones.size(), glm::mat4(1.0f));
    for (size_t b = 0; b < skel.bones.size(); ++b) {
        const auto& bone = skel.bones[b];
        const glm::quat from_euler = slw::formats::radian_euler_to_quat(bone.rot);
        const float dot_val = std::abs(glm::dot(from_euler, bone.quat));
        const float q_err = 1.0f - std::min(1.0f, dot_val);
        if (q_err > max_quat_err) max_quat_err = q_err;

        const glm::mat4 local_m = trs_to_mat4(bone.pos, bone.quat);
        if (bone.parent >= 0 && static_cast<size_t>(bone.parent) < b) {
            rest_world[b] = rest_world[static_cast<size_t>(bone.parent)] * local_m;
        } else {
            rest_world[b] = local_m;
        }
        const glm::mat4 skin_bind = rest_world[b] * pose_to_bone_to_mat4(bone.pose_to_bone);
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 3; ++r) {
                const float expected = (c == r) ? 1.0f : 0.0f;
                const float err = std::abs(skin_bind[c][r] - expected);
                if (err > max_bind_err) max_bind_err = err;
            }
        }
    }

    uint32_t non_empty_tracks = 0;
    uint32_t delta_anims = 0;
    for (const auto& clip : skel.anims) {
        if (clip.is_delta()) ++delta_anims;
        non_empty_tracks += clip.track_count;
    }

    std::println("=== {} ===", skel.model_path);
    std::println("  Version: {} | Checksum: 0x{:08X} | Bones: {} | PoseParams: {}", skel.version,
                 static_cast<uint32_t>(skel.checksum), skel.bones.size(), skel.pose_params.size());
    std::println("  LocalAnims: {} | TotalAnims: {} (delta={}, tracks={}, sectioned={}, frameAnim={})",
                 skel.local_anim_count, skel.anims.size(), delta_anims, non_empty_tracks, skel.section_anim_count,
                 skel.frame_anim_count);
    std::println("  LocalSeqs: {} | TotalSeqs: {} | IncludeModels: {} (merged={})", skel.local_seq_count,
                 skel.sequences.size(), skel.include_models.size(), skel.included_model_count);
    if (!skel.anim_block_file_name.empty()) {
        std::println("  AnimBlockFile: '{}' (blocks={})", skel.anim_block_file_name, skel.anim_block_count);
    }
    if (mdl_res) {
        std::println("  MeshVerts: {} | BadBoneIdx: {} | BadWeightSum: {}", total_verts, bad_bone_idx_verts,
                     bad_weight_verts);
    }
    std::println("  MathVerify: max(1-|dot(eulerQ,boneQ)|)={:.6f} | max|restWorld*poseToBone - I|={:.5f}", max_quat_err,
                 max_bind_err);

    if (!skel.pose_params.empty()) {
        std::print("  PoseParams: ");
        for (size_t i = 0; i < skel.pose_params.size(); ++i) {
            const auto& pp = skel.pose_params[i];
            std::print("{}{}[{:.1f}..{:.1f}]", i > 0 ? ", " : "", pp.name, pp.start, pp.end);
        }
        std::println("");
    }

    if (opt.dump_bones) {
        for (size_t b = 0; b < skel.bones.size(); ++b) {
            const auto& bone = skel.bones[b];
            std::println("    bone[{:2}] parent={:2} name='{}' pos=({:.2f},{:.2f},{:.2f})", b, bone.parent, bone.name,
                         bone.pos.x, bone.pos.y, bone.pos.z);
        }
    }

    if (opt.dump_sequences) {
        const size_t limit = std::min(skel.sequences.size(), static_cast<size_t>(opt.max_seq_print));
        for (size_t s = 0; s < limit; ++s) {
            const auto& seq = skel.sequences[s];
            std::println("    seq[{:3}] '{}' act='{}' grid={}x{} dur={:.2f}s loop={} delta={} al={} src='{}'", s,
                         seq.name, seq.activity_name, seq.group_size[0], seq.group_size[1],
                         skel.sequence_duration(static_cast<int32_t>(s)),
                         skel.sequence_is_looping(static_cast<int32_t>(s)) ? 1 : 0, seq.is_delta() ? 1 : 0,
                         seq.auto_layers.size(), seq.source_model);
        }
        if (skel.sequences.size() > limit) {
            std::println("    ... ({} more sequences)", skel.sequences.size() - limit);
        }
    }

    return (bad_bone_idx_verts > 0 || max_bind_err > 0.05f) ? 1 : 0;
}

void collect_models_from_map(slw::vfs::FileSystem& vfs, const std::string& map_name,
                             std::set<std::string>& out_models) {
    const std::string path = slw::util::normalize_map_virtual_path(map_name, false);

    auto bsp_file = vfs.read_file(path);
    if (!bsp_file) return;
    auto bsp_res = slw::formats::parse_bsp(bsp_file->data);
    if (!bsp_res) return;
    for (const auto& ent : bsp_res->entities.entities) {
        const std::string_view cls = ent.class_name();
        if (cls == "prop_dynamic" || cls == "prop_dynamic_override" || cls.starts_with("npc_")) {
            const std::string_view mdl = ent.model();
            if (!mdl.empty()) {
                std::string m(mdl);
                slw::util::normalize_slashes_in_place(m);
                out_models.insert(std::move(m));
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    CliOptions opt{};
    if (!parse_args(argc, argv, opt)) {
        return 1;
    }

    std::filesystem::path hl2_dir = opt.hl2_dir;
    if (hl2_dir.empty()) {
        auto disc = slw::vfs::find_hl2_game_dir();
        if (!disc) {
            std::println(stderr, "Failed to auto-detect HL2 install: {}", disc.error().message);
            return 1;
        }
        hl2_dir = *disc;
    }

    slw::vfs::FileSystem vfs;
    if (auto r = vfs.mount_game_directory(hl2_dir); !r) {
        std::println(stderr, "Failed to mount '{}': {}", hl2_dir.string(), r.error().message);
        return 1;
    }

    std::set<std::string> targets(opt.models.begin(), opt.models.end());
    if (!opt.map_name.empty()) {
        collect_models_from_map(vfs, opt.map_name, targets);
    }
    if (opt.all_background_props) {
        for (int i = 1; i <= 7; ++i) {
            collect_models_from_map(vfs, "background0" + std::to_string(i), targets);
        }
    }

    int failures = 0;
    for (const auto& m : targets) {
        failures += dump_model(vfs, m, opt);
    }

    std::println("\nInspected {} models ({} failures).", targets.size(), failures);
    return failures == 0 ? 0 : 1;
}
