#include "slw/formats/mdl.hpp"

#include "slw/core/binary_reader.hpp"
#include "slw/core/math.hpp"
#include "slw/core/string_util.hpp"
#include "slw/formats/vmt.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace slw::formats {

namespace {

struct VvdVertexRaw {
    glm::vec3 position{ 0.0f };
    glm::vec3 normal{ 0.0f, 0.0f, 1.0f };
    glm::vec2 uv{ 0.0f };
    std::array<float, 3> bone_weights{ 1.0f, 0.0f, 0.0f };
    std::array<uint8_t, 3> bone_indices{ 0u, 0u, 0u };
    uint8_t num_bones = 1u;
};

Result<std::vector<VvdVertexRaw>> parse_vvd_lod0(std::span<const std::byte> vvd_bytes, int32_t expected_checksum) {

    constexpr size_t k_vvd_header_size = 64;
    constexpr size_t k_vvd_vertex_size = 48;
    constexpr size_t k_vvd_fixup_size = 12;

    if (!util::has_range(vvd_bytes, 0, k_vvd_header_size)) {
        return make_error(ErrorCode::OutOfBounds, "VVD buffer smaller than header");
    }
    if (std::memcmp(vvd_bytes.data(), "IDSV", 4) != 0) {
        return make_error(ErrorCode::InvalidFormat, "Invalid VVD magic (expected IDSV)");
    }
    const int32_t version = util::read_le<int32_t>(vvd_bytes, 4);
    if (version != 4) {
        return make_error(ErrorCode::UnsupportedFeature, "Unsupported VVD version {}", version);
    }
    const int32_t checksum = util::read_le<int32_t>(vvd_bytes, 8);
    if (expected_checksum != 0 && checksum != expected_checksum) {
        return make_error(ErrorCode::InvalidFormat, "VVD checksum mismatch");
    }

    const int32_t num_lod0_verts = util::read_le<int32_t>(vvd_bytes, 16);
    const int32_t num_fixups = util::read_le<int32_t>(vvd_bytes, 48);
    const int32_t fixup_start = util::read_le<int32_t>(vvd_bytes, 52);
    const int32_t vert_start = util::read_le<int32_t>(vvd_bytes, 56);

    if (num_lod0_verts < 0 || vert_start < 0 ||
        !util::has_array_range(vvd_bytes, static_cast<size_t>(vert_start), static_cast<size_t>(num_lod0_verts),
                               k_vvd_vertex_size)) {
        return make_error(ErrorCode::OutOfBounds, "VVD vertex array out of bounds");
    }

    auto read_vert = [&](size_t idx) -> VvdVertexRaw {
        const size_t base = static_cast<size_t>(vert_start) + idx * k_vvd_vertex_size;
        VvdVertexRaw v{};
        // mstudioboneweight_t (16 bytes at offset 0): float weight[3], char bone[3], byte numbones
        v.bone_weights[0] = util::read_le<float>(vvd_bytes, base + 0);
        v.bone_weights[1] = util::read_le<float>(vvd_bytes, base + 4);
        v.bone_weights[2] = util::read_le<float>(vvd_bytes, base + 8);
        v.bone_indices[0] = std::to_integer<uint8_t>(vvd_bytes[base + 12]);
        v.bone_indices[1] = std::to_integer<uint8_t>(vvd_bytes[base + 13]);
        v.bone_indices[2] = std::to_integer<uint8_t>(vvd_bytes[base + 14]);
        v.num_bones = std::min<uint8_t>(std::to_integer<uint8_t>(vvd_bytes[base + 15]), 3u);
        v.position = glm::vec3(util::read_le<float>(vvd_bytes, base + 16), util::read_le<float>(vvd_bytes, base + 20),
                               util::read_le<float>(vvd_bytes, base + 24));
        v.normal = glm::vec3(util::read_le<float>(vvd_bytes, base + 28), util::read_le<float>(vvd_bytes, base + 32),
                             util::read_le<float>(vvd_bytes, base + 36));
        v.uv = glm::vec2(util::read_le<float>(vvd_bytes, base + 40), util::read_le<float>(vvd_bytes, base + 44));
        return v;
    };

    std::vector<VvdVertexRaw> out;
    if (num_fixups == 0) {
        out.resize(static_cast<size_t>(num_lod0_verts));
        for (int32_t i = 0; i < num_lod0_verts; ++i) {
            out[static_cast<size_t>(i)] = read_vert(static_cast<size_t>(i));
        }
        return out;
    }

    if (num_fixups < 0 || fixup_start < 0 ||
        !util::has_array_range(vvd_bytes, static_cast<size_t>(fixup_start), static_cast<size_t>(num_fixups),
                               k_vvd_fixup_size)) {
        return make_error(ErrorCode::OutOfBounds, "VVD fixup table out of bounds");
    }

    out.reserve(static_cast<size_t>(num_lod0_verts));
    for (int32_t f = 0; f < num_fixups; ++f) {
        const size_t fo = static_cast<size_t>(fixup_start) + static_cast<size_t>(f) * k_vvd_fixup_size;
        const int32_t lod = util::read_le<int32_t>(vvd_bytes, fo + 0);
        const int32_t src_id = util::read_le<int32_t>(vvd_bytes, fo + 4);
        const int32_t count = util::read_le<int32_t>(vvd_bytes, fo + 8);
        if (lod < 0 || src_id < 0 || count < 0) {
            return make_error(ErrorCode::InvalidFormat, "VVD fixup {} has negative field", f);
        }
        if (static_cast<uint64_t>(src_id) + static_cast<uint64_t>(count) > static_cast<uint64_t>(num_lod0_verts)) {
            return make_error(ErrorCode::OutOfBounds, "VVD fixup range out of bounds");
        }
        if (static_cast<size_t>(count) > static_cast<size_t>(num_lod0_verts) - out.size()) {
            return make_error(ErrorCode::OutOfBounds, "VVD fixup cumulative vertex count exceeds numLod0Verts");
        }
        for (int32_t k = 0; k < count; ++k) {
            out.push_back(read_vert(static_cast<size_t>(src_id + k)));
        }
    }
    return out;
}

} // namespace

int32_t ParsedStaticModel::resolve_texture_index(int32_t skin_family, int32_t skin_ref_index) const noexcept {
    if (skin_ref_index < 0) return -1;
    if (num_skin_ref > 0 && num_skin_families > 0 && static_cast<uint32_t>(skin_ref_index) < num_skin_ref) {
        const uint32_t fam = (skin_family >= 0 && static_cast<uint32_t>(skin_family) < num_skin_families)
                                 ? static_cast<uint32_t>(skin_family)
                                 : 0u;
        const size_t idx = static_cast<size_t>(fam) * num_skin_ref + static_cast<size_t>(skin_ref_index);
        if (idx < skin_table.size()) {
            const int16_t tex_idx = skin_table[idx];
            if (tex_idx >= 0 && static_cast<size_t>(tex_idx) < texture_names.size()) {
                return tex_idx;
            }
        }
    }
    if (static_cast<size_t>(skin_ref_index) < texture_names.size()) {
        return skin_ref_index;
    }
    return -1;
}

uint32_t ParsedStaticModel::active_sub_model_for_body_group(uint32_t body_group,
                                                            uint32_t body_part_index) const noexcept {
    if (body_part_index >= body_part_model_counts.size() || body_part_index >= body_part_base_values.size()) {
        return 0u;
    }
    const uint32_t count = body_part_model_counts[body_part_index];
    const uint32_t base = body_part_base_values[body_part_index];
    if (count <= 1u || base == 0u) return 0u;
    return (body_group / base) % count;
}

Result<ParsedStaticModel> parse_static_model(std::string_view model_path, std::span<const std::byte> mdl_bytes,
                                             std::span<const std::byte> vvd_bytes,
                                             std::span<const std::byte> vtx_bytes) {

    constexpr size_t k_mdl_min_header_size = 248;
    constexpr size_t k_mdl_bone_size = 216;
    constexpr size_t k_mdl_texture_size = 64;
    constexpr size_t k_mdl_body_part_size = 16;
    constexpr size_t k_mdl_model_size = 148;
    constexpr size_t k_mdl_mesh_size = 116;
    constexpr size_t k_mdl_eyeball_size = 172;
    constexpr size_t k_mdl_mouth_size = 20;

    if (!util::has_range(mdl_bytes, 0, k_mdl_min_header_size)) {
        return make_error(ErrorCode::OutOfBounds, "MDL buffer smaller than header");
    }
    if (std::memcmp(mdl_bytes.data(), "IDST", 4) != 0) {
        return make_error(ErrorCode::InvalidFormat, "Invalid MDL magic (expected IDST)");
    }

    ParsedStaticModel model{};
    model.model_path = std::string(model_path);
    model.version = util::read_le<int32_t>(mdl_bytes, 4);
    if (model.version < 44 || model.version > 49) {
        return make_error(ErrorCode::UnsupportedFeature, "Unsupported MDL version {}", model.version);
    }
    model.checksum = util::read_le<int32_t>(mdl_bytes, 8);
    model.flags = util::read_le<uint32_t>(mdl_bytes, 152);

    const int32_t num_bones = util::read_le<int32_t>(mdl_bytes, 156);
    const int32_t bone_idx = util::read_le<int32_t>(mdl_bytes, 160);
    const bool has_valid_bones = num_bones > 0 && bone_idx >= 0 &&
                                 util::has_array_range(mdl_bytes, static_cast<size_t>(bone_idx),
                                                       static_cast<size_t>(num_bones), k_mdl_bone_size);

    auto is_finite_vec3 = [](const glm::vec3& v) noexcept {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    };

    auto bone_to_model_point = [&](int32_t bone, const glm::vec3& p_bone) -> glm::vec3 {
        if (!is_finite_vec3(p_bone)) return glm::vec3(0.0f);
        if (!has_valid_bones || bone < 0 || bone >= num_bones) return p_bone;
        const size_t bo = static_cast<size_t>(bone_idx) + static_cast<size_t>(bone) * k_mdl_bone_size + 96u;
        const float r00 = util::read_le<float>(mdl_bytes, bo + 0);
        const float r01 = util::read_le<float>(mdl_bytes, bo + 4);
        const float r02 = util::read_le<float>(mdl_bytes, bo + 8);
        const float t0 = util::read_le<float>(mdl_bytes, bo + 12);
        const float r10 = util::read_le<float>(mdl_bytes, bo + 16);
        const float r11 = util::read_le<float>(mdl_bytes, bo + 20);
        const float r12 = util::read_le<float>(mdl_bytes, bo + 24);
        const float t1 = util::read_le<float>(mdl_bytes, bo + 28);
        const float r20 = util::read_le<float>(mdl_bytes, bo + 32);
        const float r21 = util::read_le<float>(mdl_bytes, bo + 36);
        const float r22 = util::read_le<float>(mdl_bytes, bo + 40);
        const float t2 = util::read_le<float>(mdl_bytes, bo + 44);
        const float dx = p_bone.x - t0;
        const float dy = p_bone.y - t1;
        const float dz = p_bone.z - t2;
        const glm::vec3 out(r00 * dx + r10 * dy + r20 * dz, r01 * dx + r11 * dy + r21 * dz,
                            r02 * dx + r12 * dy + r22 * dz);
        return is_finite_vec3(out) ? out : glm::vec3(0.0f);
    };

    auto bone_to_model_dir = [&](int32_t bone, const glm::vec3& d_bone, const glm::vec3& fallback) -> glm::vec3 {
        if (!is_finite_vec3(d_bone)) return fallback;
        glm::vec3 out = d_bone;
        if (has_valid_bones && bone >= 0 && bone < num_bones) {
            const size_t bo = static_cast<size_t>(bone_idx) + static_cast<size_t>(bone) * k_mdl_bone_size + 96u;
            const float r00 = util::read_le<float>(mdl_bytes, bo + 0);
            const float r01 = util::read_le<float>(mdl_bytes, bo + 4);
            const float r02 = util::read_le<float>(mdl_bytes, bo + 8);
            const float r10 = util::read_le<float>(mdl_bytes, bo + 16);
            const float r11 = util::read_le<float>(mdl_bytes, bo + 20);
            const float r12 = util::read_le<float>(mdl_bytes, bo + 24);
            const float r20 = util::read_le<float>(mdl_bytes, bo + 32);
            const float r21 = util::read_le<float>(mdl_bytes, bo + 36);
            const float r22 = util::read_le<float>(mdl_bytes, bo + 40);
            out = glm::vec3(r00 * d_bone.x + r10 * d_bone.y + r20 * d_bone.z,
                            r01 * d_bone.x + r11 * d_bone.y + r21 * d_bone.z,
                            r02 * d_bone.x + r12 * d_bone.y + r22 * d_bone.z);
        }
        if (!is_finite_vec3(out)) return fallback;
        const float len = glm::length(out);
        return (std::isfinite(len) && len > 1e-5f) ? (out / len) : fallback;
    };

    // Optional mouth descriptors (studiohdr_t::nummouths at +292, mouthindex at +296)
    if (util::has_range(mdl_bytes, 292, 8)) {
        const int32_t num_mouths = util::read_le<int32_t>(mdl_bytes, 292);
        const int32_t mouth_idx = util::read_le<int32_t>(mdl_bytes, 296);
        if (num_mouths > 0 && num_mouths <= 16 && mouth_idx >= 0 &&
            util::has_array_range(mdl_bytes, static_cast<size_t>(mouth_idx), static_cast<size_t>(num_mouths),
                                  k_mdl_mouth_size)) {
            model.mouths.reserve(static_cast<size_t>(num_mouths));
            for (int32_t m = 0; m < num_mouths; ++m) {
                const size_t mo = static_cast<size_t>(mouth_idx) + static_cast<size_t>(m) * k_mdl_mouth_size;
                const int32_t bone = util::read_le<int32_t>(mdl_bytes, mo + 0);
                const glm::vec3 fwd_bone(util::read_le<float>(mdl_bytes, mo + 4),
                                         util::read_le<float>(mdl_bytes, mo + 8),
                                         util::read_le<float>(mdl_bytes, mo + 12));
                const int32_t flex_desc = util::read_le<int32_t>(mdl_bytes, mo + 16);
                ModelMouth mouth{};
                mouth.bone = (has_valid_bones && bone >= 0 && bone < num_bones) ? bone : -1;
                mouth.forward_model = bone_to_model_dir(mouth.bone, fwd_bone, glm::vec3(0.0f, -1.0f, 0.0f));
                mouth.flex_desc = flex_desc;
                model.mouths.push_back(mouth);
            }
        }
    }

    // 1. Textures table
    const int32_t num_textures = util::read_le<int32_t>(mdl_bytes, 204);
    const int32_t texture_idx = util::read_le<int32_t>(mdl_bytes, 208);
    if (num_textures < 0 || texture_idx < 0 ||
        !util::has_array_range(mdl_bytes, static_cast<size_t>(texture_idx), static_cast<size_t>(num_textures),
                               k_mdl_texture_size)) {
        return make_error(ErrorCode::OutOfBounds, "MDL texture table out of bounds");
    }
    model.texture_names.reserve(static_cast<size_t>(num_textures));
    for (int32_t t = 0; t < num_textures; ++t) {
        const size_t entry_off = static_cast<size_t>(texture_idx) + static_cast<size_t>(t) * k_mdl_texture_size;
        const int32_t name_off = util::read_le<int32_t>(mdl_bytes, entry_off);
        const int64_t abs_name = static_cast<int64_t>(entry_off) + name_off;
        if (abs_name < 0 || static_cast<size_t>(abs_name) >= mdl_bytes.size()) {
            model.texture_names.emplace_back();
        } else {
            model.texture_names.push_back(util::read_cstr_bounded(mdl_bytes, static_cast<size_t>(abs_name)));
        }
    }

    // 2. cd_materials search directories
    const int32_t num_cd_tex = util::read_le<int32_t>(mdl_bytes, 212);
    const int32_t cd_tex_idx = util::read_le<int32_t>(mdl_bytes, 216);
    if (num_cd_tex > 0 && cd_tex_idx >= 0 &&
        util::has_array_range(mdl_bytes, static_cast<size_t>(cd_tex_idx), static_cast<size_t>(num_cd_tex), 4u)) {
        model.cd_materials.reserve(static_cast<size_t>(num_cd_tex));
        for (int32_t c = 0; c < num_cd_tex; ++c) {
            const int32_t str_off =
                util::read_le<int32_t>(mdl_bytes, static_cast<size_t>(cd_tex_idx) + static_cast<size_t>(c) * 4u);
            if (str_off >= 0 && static_cast<size_t>(str_off) < mdl_bytes.size()) {
                model.cd_materials.push_back(util::read_cstr_bounded(mdl_bytes, static_cast<size_t>(str_off)));
            }
        }
    }

    // 3. Skin family table
    const int32_t num_skin_ref = util::read_le<int32_t>(mdl_bytes, 220);
    const int32_t num_skin_families = util::read_le<int32_t>(mdl_bytes, 224);
    const int32_t skin_idx = util::read_le<int32_t>(mdl_bytes, 228);
    if (num_skin_ref > 0 && num_skin_families > 0 && skin_idx >= 0 &&
        static_cast<size_t>(num_skin_ref) <= (mdl_bytes.size() / 2u) / static_cast<size_t>(num_skin_families)) {
        const size_t total_entries = static_cast<size_t>(num_skin_ref) * static_cast<size_t>(num_skin_families);
        if (util::has_array_range(mdl_bytes, static_cast<size_t>(skin_idx), total_entries, 2u)) {
            model.num_skin_ref = static_cast<uint32_t>(num_skin_ref);
            model.num_skin_families = static_cast<uint32_t>(num_skin_families);
            model.skin_table.resize(total_entries);
            for (size_t i = 0; i < total_entries; ++i) {
                model.skin_table[i] = util::read_le<int16_t>(mdl_bytes, static_cast<size_t>(skin_idx) + i * 2u);
            }
        }
    }

    // 4. Parse VVD LOD-0 vertex pool
    auto vvd_res = parse_vvd_lod0(vvd_bytes, model.checksum);
    if (!vvd_res) return std::unexpected(vvd_res.error());
    const std::vector<VvdVertexRaw>& vvd_verts = *vvd_res;

    // 5. Parse VTX header (packed FileHeader_t = 36 bytes)
    constexpr size_t k_vtx_header_size = 36;
    constexpr size_t k_vtx_body_part_size = 8;
    constexpr size_t k_vtx_model_size = 8;
    constexpr size_t k_vtx_lod_size = 12;
    constexpr size_t k_vtx_mesh_size = 9;
    constexpr size_t k_vtx_strip_group_size = 25;
    constexpr size_t k_vtx_vertex_size = 9;
    constexpr size_t k_vtx_strip_size = 27;

    if (!util::has_range(vtx_bytes, 0, k_vtx_header_size)) {
        return make_error(ErrorCode::OutOfBounds, "VTX buffer smaller than header");
    }
    const int32_t vtx_version = util::read_le<int32_t>(vtx_bytes, 0);
    if (vtx_version != 7) {
        return make_error(ErrorCode::UnsupportedFeature, "Unsupported VTX version {}", vtx_version);
    }
    const int32_t vtx_checksum = util::read_le<int32_t>(vtx_bytes, 16);
    if (model.checksum != 0 && vtx_checksum != model.checksum) {
        return make_error(ErrorCode::InvalidFormat, "VTX checksum mismatch");
    }
    const int32_t vtx_num_body_parts = util::read_le<int32_t>(vtx_bytes, 28);
    const int32_t vtx_bp_offset = util::read_le<int32_t>(vtx_bytes, 32);

    // 6. Walk MDL bodyparts (model 0) in lockstep with VTX bodyparts (model 0, LOD 0)
    const int32_t mdl_num_body_parts = util::read_le<int32_t>(mdl_bytes, 232);
    const int32_t mdl_bp_offset = util::read_le<int32_t>(mdl_bytes, 236);
    if (mdl_num_body_parts < 0 || vtx_num_body_parts < 0 || mdl_bp_offset < 0 || vtx_bp_offset < 0) {
        return make_error(ErrorCode::InvalidFormat, "Invalid bodypart count/offset");
    }

    const int32_t bp_count = std::min(mdl_num_body_parts, vtx_num_body_parts);
    uint32_t global_vhv_mesh_idx = 0;
    std::vector<uint8_t> eyeball_flipped;

    for (int32_t bp = 0; bp < bp_count; ++bp) {
        const size_t mdl_bp_off = static_cast<size_t>(mdl_bp_offset) + static_cast<size_t>(bp) * k_mdl_body_part_size;
        const size_t vtx_bp_off = static_cast<size_t>(vtx_bp_offset) + static_cast<size_t>(bp) * k_vtx_body_part_size;
        if (!util::has_range(mdl_bytes, mdl_bp_off, k_mdl_body_part_size) ||
            !util::has_range(vtx_bytes, vtx_bp_off, k_vtx_body_part_size)) {
            break;
        }

        const int32_t mdl_num_models = util::read_le<int32_t>(mdl_bytes, mdl_bp_off + 4);
        const int32_t mdl_base = util::read_le<int32_t>(mdl_bytes, mdl_bp_off + 8);
        const int32_t mdl_model_off_rel = util::read_le<int32_t>(mdl_bytes, mdl_bp_off + 12);
        const int32_t vtx_num_models = util::read_le<int32_t>(vtx_bytes, vtx_bp_off + 0);
        const int32_t vtx_model_off_rel = util::read_le<int32_t>(vtx_bytes, vtx_bp_off + 4);
        if (mdl_num_models <= 0 || vtx_num_models <= 0) {
            model.body_part_base_values.push_back(1u);
            model.body_part_model_counts.push_back(0u);
            continue;
        }
        const int32_t sub_model_count = std::min(mdl_num_models, vtx_num_models);
        model.body_part_base_values.push_back(mdl_base > 0 ? static_cast<uint32_t>(mdl_base) : 0u);
        model.body_part_model_counts.push_back(static_cast<uint32_t>(sub_model_count));

        for (int32_t sub = 0; sub < sub_model_count; ++sub) {
            const int64_t mdl_model_off = static_cast<int64_t>(mdl_bp_off) + mdl_model_off_rel +
                                          static_cast<int64_t>(sub) * static_cast<int64_t>(k_mdl_model_size);
            const int64_t vtx_model_off = static_cast<int64_t>(vtx_bp_off) + vtx_model_off_rel +
                                          static_cast<int64_t>(sub) * static_cast<int64_t>(k_vtx_model_size);
            if (mdl_model_off < 0 || vtx_model_off < 0 ||
                !util::has_range(mdl_bytes, static_cast<size_t>(mdl_model_off), k_mdl_model_size) ||
                !util::has_range(vtx_bytes, static_cast<size_t>(vtx_model_off), k_vtx_model_size)) {
                break;
            }

            const int32_t mdl_num_meshes = util::read_le<int32_t>(mdl_bytes, static_cast<size_t>(mdl_model_off) + 72);
            const int32_t mdl_mesh_off_rel = util::read_le<int32_t>(mdl_bytes, static_cast<size_t>(mdl_model_off) + 76);
            const int32_t mdl_vert_byte_idx =
                util::read_le<int32_t>(mdl_bytes, static_cast<size_t>(mdl_model_off) + 84);
            const int64_t model_base_vert =
                (mdl_vert_byte_idx >= 0) ? (static_cast<int64_t>(mdl_vert_byte_idx) / 48) : 0;

            // Optional eyeball descriptors on mstudiomodel_t (numeyeballs at +100, eyeballindex at +104)
            const int32_t mdl_num_eyeballs =
                util::read_le<int32_t>(mdl_bytes, static_cast<size_t>(mdl_model_off) + 100);
            const int32_t mdl_eyeball_off_rel =
                util::read_le<int32_t>(mdl_bytes, static_cast<size_t>(mdl_model_off) + 104);
            const int32_t base_eyeball_idx = static_cast<int32_t>(model.eyeballs.size());
            int32_t parsed_eyeball_count = 0;
            if (mdl_num_eyeballs > 0 && mdl_num_eyeballs <= 16) {
                const int64_t eyeballs_base = mdl_model_off + mdl_eyeball_off_rel;
                if (eyeballs_base >= 0 && util::has_array_range(mdl_bytes, static_cast<size_t>(eyeballs_base),
                                                                static_cast<size_t>(mdl_num_eyeballs),
                                                                k_mdl_eyeball_size)) {
                    for (int32_t ei = 0; ei < mdl_num_eyeballs; ++ei) {
                        const size_t eo =
                            static_cast<size_t>(eyeballs_base) + static_cast<size_t>(ei) * k_mdl_eyeball_size;
                        const int32_t e_bone = util::read_le<int32_t>(mdl_bytes, eo + 4);
                        const glm::vec3 org_bone(util::read_le<float>(mdl_bytes, eo + 8),
                                                 util::read_le<float>(mdl_bytes, eo + 12),
                                                 util::read_le<float>(mdl_bytes, eo + 16));
                        const float zoffset = util::read_le<float>(mdl_bytes, eo + 20);
                        const float radius = util::read_le<float>(mdl_bytes, eo + 24);
                        const glm::vec3 up_bone(util::read_le<float>(mdl_bytes, eo + 28),
                                                util::read_le<float>(mdl_bytes, eo + 32),
                                                util::read_le<float>(mdl_bytes, eo + 36));
                        const glm::vec3 fwd_bone(util::read_le<float>(mdl_bytes, eo + 40),
                                                 util::read_le<float>(mdl_bytes, eo + 44),
                                                 util::read_le<float>(mdl_bytes, eo + 48));
                        const int32_t tex_idx = util::read_le<int32_t>(mdl_bytes, eo + 52);
                        const float iris_scale = util::read_le<float>(mdl_bytes, eo + 60);

                        ModelEyeball eb{};
                        eb.bone = (has_valid_bones && e_bone >= 0 && e_bone < num_bones) ? e_bone : -1;
                        eb.org_model = bone_to_model_point(eb.bone, org_bone);
                        eb.up_model = bone_to_model_dir(eb.bone, up_bone, glm::vec3(0.0f, 0.0f, 1.0f));
                        eb.forward_model = bone_to_model_dir(eb.bone, fwd_bone, glm::vec3(0.0f, -1.0f, 0.0f));
                        eb.radius = (radius > 0.01f && radius < 1000.0f) ? radius : 0.5f;
                        eb.iris_scale = (iris_scale > 0.01f && iris_scale < 100.0f) ? iris_scale : 1.0f;
                        eb.zoffset = std::isfinite(zoffset) ? zoffset : 0.0f;
                        eb.texture_index = tex_idx;
                        eb.body_part_index = static_cast<uint32_t>(bp);
                        eb.sub_model_index = static_cast<uint32_t>(sub);
                        model.eyeballs.push_back(eb);
                        parsed_eyeball_count += 1;
                    }
                }
            }

            const int32_t vtx_num_lods = util::read_le<int32_t>(vtx_bytes, static_cast<size_t>(vtx_model_off) + 0);
            const int32_t vtx_lod_off_rel = util::read_le<int32_t>(vtx_bytes, static_cast<size_t>(vtx_model_off) + 4);
            if (mdl_num_meshes <= 0 || vtx_num_lods <= 0) continue;

            const int64_t vtx_lod0_off = vtx_model_off + vtx_lod_off_rel;
            if (vtx_lod0_off < 0 || !util::has_range(vtx_bytes, static_cast<size_t>(vtx_lod0_off), k_vtx_lod_size)) {
                continue;
            }

            const int32_t vtx_num_meshes = util::read_le<int32_t>(vtx_bytes, static_cast<size_t>(vtx_lod0_off) + 0);
            const int32_t vtx_mesh_off_rel = util::read_le<int32_t>(vtx_bytes, static_cast<size_t>(vtx_lod0_off) + 4);
            const int32_t mesh_count = std::min(mdl_num_meshes, vtx_num_meshes);

            for (int32_t m = 0; m < mesh_count; ++m) {
                const uint32_t this_vhv_mesh_idx = (sub == 0) ? global_vhv_mesh_idx++ : UINT32_MAX;
                const int64_t mdl_mesh_off =
                    mdl_model_off + mdl_mesh_off_rel + static_cast<int64_t>(m) * static_cast<int64_t>(k_mdl_mesh_size);
                const int64_t vtx_mesh_off =
                    vtx_lod0_off + vtx_mesh_off_rel + static_cast<int64_t>(m) * static_cast<int64_t>(k_vtx_mesh_size);
                if (mdl_mesh_off < 0 || vtx_mesh_off < 0 ||
                    !util::has_range(mdl_bytes, static_cast<size_t>(mdl_mesh_off), k_mdl_mesh_size) ||
                    !util::has_range(vtx_bytes, static_cast<size_t>(vtx_mesh_off), k_vtx_mesh_size)) {
                    break;
                }

                const int32_t skin_ref = util::read_le<int32_t>(mdl_bytes, static_cast<size_t>(mdl_mesh_off) + 0);
                const int32_t mesh_vert_off = util::read_le<int32_t>(mdl_bytes, static_cast<size_t>(mdl_mesh_off) + 12);
                const int32_t mat_type = util::read_le<int32_t>(mdl_bytes, static_cast<size_t>(mdl_mesh_off) + 24);
                const int32_t mat_param = util::read_le<int32_t>(mdl_bytes, static_cast<size_t>(mdl_mesh_off) + 28);

                const int32_t num_strip_groups =
                    util::read_le<int32_t>(vtx_bytes, static_cast<size_t>(vtx_mesh_off) + 0);
                const int32_t sg_off_rel = util::read_le<int32_t>(vtx_bytes, static_cast<size_t>(vtx_mesh_off) + 4);

                ModelMesh out_mesh{};
                out_mesh.skin_ref_index = skin_ref;
                out_mesh.body_part_index = static_cast<uint32_t>(bp);
                out_mesh.sub_model_index = static_cast<uint32_t>(sub);
                if (mat_type == 1 && mat_param >= 0 && mat_param < parsed_eyeball_count) {
                    out_mesh.eyeball_index = base_eyeball_idx + mat_param;
                }

                for (int32_t sg = 0; sg < num_strip_groups; ++sg) {
                    const int64_t sg_off = vtx_mesh_off + sg_off_rel +
                                           static_cast<int64_t>(sg) * static_cast<int64_t>(k_vtx_strip_group_size);
                    if (sg_off < 0 ||
                        !util::has_range(vtx_bytes, static_cast<size_t>(sg_off), k_vtx_strip_group_size)) {
                        continue;
                    }

                    const int32_t sg_num_verts = util::read_le<int32_t>(vtx_bytes, static_cast<size_t>(sg_off) + 0);
                    const int32_t sg_vert_off_rel = util::read_le<int32_t>(vtx_bytes, static_cast<size_t>(sg_off) + 4);
                    const int32_t sg_num_idx = util::read_le<int32_t>(vtx_bytes, static_cast<size_t>(sg_off) + 8);
                    const int32_t sg_idx_off_rel = util::read_le<int32_t>(vtx_bytes, static_cast<size_t>(sg_off) + 12);
                    const int32_t sg_num_strips = util::read_le<int32_t>(vtx_bytes, static_cast<size_t>(sg_off) + 16);
                    const int32_t sg_strip_rel = util::read_le<int32_t>(vtx_bytes, static_cast<size_t>(sg_off) + 20);

                    if (sg_num_verts <= 0 || sg_num_idx <= 0 || sg_num_strips <= 0) continue;

                    const int64_t verts_base = sg_off + sg_vert_off_rel;
                    const int64_t idx_base = sg_off + sg_idx_off_rel;
                    const int64_t strip_base = sg_off + sg_strip_rel;
                    if (verts_base < 0 || idx_base < 0 || strip_base < 0 ||
                        !util::has_array_range(vtx_bytes, static_cast<size_t>(verts_base),
                                               static_cast<size_t>(sg_num_verts), k_vtx_vertex_size) ||
                        !util::has_array_range(vtx_bytes, static_cast<size_t>(idx_base),
                                               static_cast<size_t>(sg_num_idx), 2u) ||
                        !util::has_array_range(vtx_bytes, static_cast<size_t>(strip_base),
                                               static_cast<size_t>(sg_num_strips), k_vtx_strip_size)) {
                        continue;
                    }

                    const uint32_t local_vert_base = static_cast<uint32_t>(out_mesh.vertices.size());
                    out_mesh.vertices.reserve(out_mesh.vertices.size() + static_cast<size_t>(sg_num_verts));
                    std::vector<uint8_t> vert_valid(static_cast<size_t>(sg_num_verts), 0u);

                    for (int32_t vi = 0; vi < sg_num_verts; ++vi) {
                        const size_t vo = static_cast<size_t>(verts_base) + static_cast<size_t>(vi) * k_vtx_vertex_size;
                        const uint16_t orig_mesh_vert_id = util::read_le<uint16_t>(vtx_bytes, vo + 4);
                        const int64_t vvd_idx =
                            model_base_vert + mesh_vert_off + static_cast<int64_t>(orig_mesh_vert_id);
                        ModelVertex mv{};
                        mv.vhv_mesh_index = this_vhv_mesh_idx;
                        // Source .vhv stores colors in sequential VTX LOD0 strip-group vertex order,
                        // NOT VVD orig_mesh_vert_id order (which spans all LODs on multi-LOD props).
                        mv.vhv_vertex_index = local_vert_base + static_cast<uint32_t>(vi);
                        if (vvd_idx >= 0 && static_cast<size_t>(vvd_idx) < vvd_verts.size()) {
                            const auto& src_v = vvd_verts[static_cast<size_t>(vvd_idx)];
                            mv.position = src_v.position;
                            mv.normal = src_v.normal;
                            mv.uv = src_v.uv;
                            mv.bone_weights = src_v.bone_weights;
                            mv.bone_indices = src_v.bone_indices;
                            mv.num_bones = src_v.num_bones;
                            vert_valid[static_cast<size_t>(vi)] = 1u;
                        }
                        out_mesh.vertices.push_back(mv);
                    }

                    auto emit_tri = [&](uint16_t local_a, uint16_t local_b, uint16_t local_c) {
                        if (local_a >= static_cast<uint32_t>(sg_num_verts) ||
                            local_b >= static_cast<uint32_t>(sg_num_verts) ||
                            local_c >= static_cast<uint32_t>(sg_num_verts)) {
                            return;
                        }
                        if (!vert_valid[local_a] || !vert_valid[local_b] || !vert_valid[local_c]) {
                            return;
                        }
                        if (local_a == local_b || local_b == local_c || local_a == local_c) {
                            return;
                        }
                        const uint32_t ia = local_vert_base + local_a;
                        uint32_t ib = local_vert_base + local_b;
                        uint32_t ic = local_vert_base + local_c;

                        // Source VTX triangles are CW; align outward CCW using average vertex normal.
                        const glm::vec3& pa = out_mesh.vertices[ia].position;
                        const glm::vec3& pb = out_mesh.vertices[ib].position;
                        const glm::vec3& pc = out_mesh.vertices[ic].position;
                        const glm::vec3 tri_cross = glm::cross(pb - pa, pc - pa);
                        const glm::vec3 avg_n =
                            out_mesh.vertices[ia].normal + out_mesh.vertices[ib].normal + out_mesh.vertices[ic].normal;
                        if (glm::dot(tri_cross, avg_n) < 0.0f) {
                            std::swap(ib, ic);
                        }

                        out_mesh.indices.push_back(ia);
                        out_mesh.indices.push_back(ib);
                        out_mesh.indices.push_back(ic);
                    };

                    for (int32_t s = 0; s < sg_num_strips; ++s) {
                        const size_t so = static_cast<size_t>(strip_base) + static_cast<size_t>(s) * k_vtx_strip_size;
                        const int32_t strip_num_idx = util::read_le<int32_t>(vtx_bytes, so + 0);
                        const int32_t strip_idx_off = util::read_le<int32_t>(vtx_bytes, so + 4);
                        // OptimizedModel::StripHeader_t (#pragma pack(1)): numBones at 16..17, flags at 18.
                        const uint8_t strip_flags = std::to_integer<uint8_t>(vtx_bytes[so + 18]);
                        if (strip_num_idx < 3 || strip_idx_off < 0 ||
                            static_cast<uint64_t>(strip_idx_off) + static_cast<uint64_t>(strip_num_idx) >
                                static_cast<uint64_t>(sg_num_idx)) {
                            continue;
                        }

                        auto read_sg_idx = [&](int32_t k) -> uint16_t {
                            return util::read_le<uint16_t>(vtx_bytes, static_cast<size_t>(idx_base) +
                                                                          static_cast<size_t>(strip_idx_off + k) * 2u);
                        };

                        if ((strip_flags & 0x02u) != 0u) {
                            // STRIP_IS_TRISTRIP
                            for (int32_t k = 0; k + 2 < strip_num_idx; ++k) {
                                const uint16_t a = read_sg_idx(k);
                                const uint16_t b = read_sg_idx(k + 1);
                                const uint16_t c = read_sg_idx(k + 2);
                                if ((k & 1) == 0) {
                                    emit_tri(a, b, c);
                                } else {
                                    emit_tri(a, c, b);
                                }
                            }
                        } else {
                            // STRIP_IS_TRILIST (0x01)
                            for (int32_t k = 0; k + 2 < strip_num_idx; k += 3) {
                                emit_tri(read_sg_idx(k), read_sg_idx(k + 1), read_sg_idx(k + 2));
                            }
                        }
                    }
                }

                if (!out_mesh.indices.empty()) {
                    // MDL v44 stores mstudioeyeball_t::forward negated relative to v45+;
                    // orient eyeball forward once per eyeball to match the mesh's average outward vertex normal.
                    if (model.version == 44 && out_mesh.eyeball_index >= 0 &&
                        static_cast<size_t>(out_mesh.eyeball_index) < model.eyeballs.size()) {
                        const size_t eb_idx = static_cast<size_t>(out_mesh.eyeball_index);
                        if (eyeball_flipped.size() < model.eyeballs.size()) {
                            eyeball_flipped.resize(model.eyeballs.size(), 0u);
                        }
                        if (eyeball_flipped[eb_idx] == 0u) {
                            glm::vec3 avg_n(0.0f);
                            for (const auto& mv : out_mesh.vertices) {
                                if (is_finite_vec3(mv.normal)) {
                                    avg_n += mv.normal;
                                }
                            }
                            auto& eb = model.eyeballs[eb_idx];
                            if (is_finite_vec3(avg_n) && glm::dot(avg_n, avg_n) > 1e-6f &&
                                glm::dot(eb.forward_model, avg_n) < 0.0f) {
                                eb.forward_model = -eb.forward_model;
                            }
                            eyeball_flipped[eb_idx] = 1u;
                        }
                    }
                    model.meshes.push_back(std::move(out_mesh));
                }
            }
        }
    }

    return model;
}

Result<ParsedStaticModel> load_static_model_from_vfs(const vfs::FileSystem& vfs, std::string_view model_path) {

    std::string base(model_path);
    util::normalize_slashes_in_place(base);
    if (util::ends_with_ignore_case(base, ".mdl")) {
        base.resize(base.size() - 4);
    }

    const std::string mdl_path = base + ".mdl";
    const std::string vvd_path = base + ".vvd";
    const std::string vtx_path = base + ".dx90.vtx";

    auto mdl_file = vfs.read_file(mdl_path);
    if (!mdl_file) return std::unexpected(mdl_file.error());
    auto vvd_file = vfs.read_file(vvd_path);
    if (!vvd_file) return std::unexpected(vvd_file.error());
    auto vtx_file = vfs.read_file(vtx_path);
    if (!vtx_file) {
        vtx_file = vfs.read_file(base + ".vtx");
        if (!vtx_file) return std::unexpected(vtx_file.error());
    }

    return parse_static_model(mdl_path, mdl_file->data, vvd_file->data, vtx_file->data);
}

Result<VhvFile> parse_vhv(std::span<const std::byte> vhv_bytes) {
    constexpr size_t k_vhv_header_size = 40;
    constexpr size_t k_vhv_mesh_size = 28;

    if (!util::has_range(vhv_bytes, 0, k_vhv_header_size)) {
        return make_error(ErrorCode::OutOfBounds, "VHV buffer smaller than header");
    }

    VhvFile out{};
    out.version = util::read_le<int32_t>(vhv_bytes, 0);
    if (out.version != 2) {
        return make_error(ErrorCode::UnsupportedFeature, "Unsupported VHV version {}", out.version);
    }
    out.checksum = util::read_le<int32_t>(vhv_bytes, 4);
    const int32_t vertex_flags = util::read_le<int32_t>(vhv_bytes, 8);
    const int32_t vertex_size = util::read_le<int32_t>(vhv_bytes, 12);
    const int32_t num_meshes = util::read_le<int32_t>(vhv_bytes, 20);

    if ((vertex_flags & 0x04) == 0 || vertex_size != 4 || num_meshes < 0) {
        return make_error(ErrorCode::UnsupportedFeature, "Unsupported VHV vertex layout (flags={}, size={}, meshes={})",
                          vertex_flags, vertex_size, num_meshes);
    }
    if (!util::has_array_range(vhv_bytes, k_vhv_header_size, static_cast<size_t>(num_meshes), k_vhv_mesh_size)) {
        return make_error(ErrorCode::OutOfBounds, "VHV mesh table out of bounds");
    }

    out.mesh_colors.reserve(static_cast<size_t>(num_meshes));
    for (int32_t m = 0; m < num_meshes; ++m) {
        const size_t mo = k_vhv_header_size + static_cast<size_t>(m) * k_vhv_mesh_size;
        const int32_t lod = util::read_le<int32_t>(vhv_bytes, mo + 0);
        const int32_t count = util::read_le<int32_t>(vhv_bytes, mo + 4);
        const int32_t offset = util::read_le<int32_t>(vhv_bytes, mo + 8);
        if (lod != 0) continue;
        if (count < 0 || offset < 0 ||
            !util::has_array_range(vhv_bytes, static_cast<size_t>(offset), static_cast<size_t>(count), 4u)) {
            return make_error(ErrorCode::OutOfBounds, "VHV mesh {} vertex color array out of bounds", m);
        }

        // Source stores BGRA8888 vertex lighting colors in gamma 2.2 space scaled by OVERBRIGHT (2.0);
        // in linear space, pow((c / 255) * 2.0, 2.2) = pow(c / 255, 2.2) * 4.5947934f.
        constexpr float k_linear_overbright_scale = 4.5947934f;
        std::vector<glm::vec3> colors(static_cast<size_t>(count));
        for (int32_t i = 0; i < count; ++i) {
            const size_t co = static_cast<size_t>(offset) + static_cast<size_t>(i) * 4u;
            const uint8_t b = std::to_integer<uint8_t>(vhv_bytes[co + 0]);
            const uint8_t g = std::to_integer<uint8_t>(vhv_bytes[co + 1]);
            const uint8_t r = std::to_integer<uint8_t>(vhv_bytes[co + 2]);
            colors[static_cast<size_t>(i)] = glm::vec3(math::gamma22_byte_to_linear(r) * k_linear_overbright_scale,
                                                       math::gamma22_byte_to_linear(g) * k_linear_overbright_scale,
                                                       math::gamma22_byte_to_linear(b) * k_linear_overbright_scale);
        }
        out.mesh_colors.push_back(std::move(colors));
    }

    return out;
}

std::string resolve_model_material_vmt_path(const vfs::FileSystem& vfs, const ParsedStaticModel& model,
                                            int32_t texture_index) {

    if (texture_index < 0 || static_cast<size_t>(texture_index) >= model.texture_names.size()) {
        return {};
    }
    const std::string& tex_name = model.texture_names[static_cast<size_t>(texture_index)];
    if (tex_name.empty()) return {};

    for (const std::string& dir : model.cd_materials) {
        std::string combined = dir;
        util::normalize_slashes_in_place(combined);
        if (!combined.empty() && combined.back() != '/') combined.push_back('/');
        combined += tex_name;
        auto norm = normalize_material_vmt_path(combined);
        if (norm && vfs.exists(*norm)) {
            return *norm;
        }
    }

    auto direct = normalize_material_vmt_path(tex_name);
    if (direct && vfs.exists(*direct)) {
        return *direct;
    }
    return {};
}

} // namespace slw::formats
