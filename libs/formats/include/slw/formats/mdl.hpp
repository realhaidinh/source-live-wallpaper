#pragma once

#include "slw/core/error.hpp"
#include "slw/vfs/vfs.hpp"

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace slw::formats {

struct ModelVertex {
    glm::vec3 position{ 0.0f };
    glm::vec3 normal{ 0.0f, 0.0f, 1.0f };
    glm::vec2 uv{ 0.0f };
    std::array<float, 3> bone_weights{ 1.0f, 0.0f, 0.0f };
    std::array<uint8_t, 3> bone_indices{ 0u, 0u, 0u };
    uint8_t num_bones = 1u;
    uint32_t vhv_mesh_index = 0;
    uint32_t vhv_vertex_index = 0;
};

struct ModelEyeball {
    int32_t bone = -1;
    glm::vec3 org_model{ 0.0f };
    glm::vec3 up_model{ 0.0f, 0.0f, 1.0f };
    glm::vec3 forward_model{ 0.0f, -1.0f, 0.0f };
    float radius = 0.5f;
    float iris_scale = 1.0f;
    float zoffset = 0.0f;
    int32_t texture_index = -1;
    uint32_t body_part_index = 0;
    uint32_t sub_model_index = 0;
};

struct ModelMouth {
    int32_t bone = -1;
    glm::vec3 forward_model{ 0.0f, -1.0f, 0.0f };
    int32_t flex_desc = -1;
};

struct ModelMesh {
    int32_t skin_ref_index = 0; // Index into skin family row -> texture index
    uint32_t body_part_index = 0;
    uint32_t sub_model_index = 0;
    int32_t eyeball_index = -1; // Index into ParsedStaticModel::eyeballs when materialtype == 1
    std::vector<ModelVertex> vertices;
    std::vector<uint32_t> indices; // Triangle list, outward CCW winding
};

struct ParsedStaticModel {
    std::string model_path;
    int32_t version = 0;
    int32_t checksum = 0;
    uint32_t flags = 0;

    std::vector<std::string> texture_names;
    std::vector<std::string> cd_materials;
    uint32_t num_skin_ref = 0;
    uint32_t num_skin_families = 0;
    std::vector<int16_t> skin_table;            // [family * num_skin_ref + skin_ref] -> texture index
    std::vector<uint32_t> body_part_base_values; // Multiplier base per bodypart for SetBodyGroup decoding
    std::vector<uint32_t> body_part_model_counts;

    std::vector<ModelEyeball> eyeballs;
    std::vector<ModelMouth> mouths;

    std::vector<ModelMesh> meshes;

    // Resolves the material index into texture_names for a given skin family & skin_ref_index.
    [[nodiscard]] int32_t resolve_texture_index(int32_t skin_family, int32_t skin_ref_index) const noexcept;

    // Returns the active sub-model index for body_part_index given Source packed body_group value.
    [[nodiscard]] uint32_t active_sub_model_for_body_group(uint32_t body_group,
                                                           uint32_t body_part_index) const noexcept;
};

// Parsed Source 1 Hardware Vertex Colors (.vhv v2, e.g. sp_hdr_<id>.vhv / sp_<id>.vhv).
struct VhvFile {
    int32_t version = 0;
    int32_t checksum = 0;
    // Per LOD-0 mesh vertex colors (linearized RGB from BGRA8888, alpha discarded).
    std::vector<std::vector<glm::vec3>> mesh_colors;
};

// Parses a standalone .mdl + .vvd + .dx90.vtx triad (bind pose, LOD 0, bodypart model 0).
[[nodiscard]] Result<ParsedStaticModel> parse_static_model(std::string_view model_path,
                                                           std::span<const std::byte> mdl_bytes,
                                                           std::span<const std::byte> vvd_bytes,
                                                           std::span<const std::byte> vtx_bytes);

// Loads .mdl, .vvd, and .dx90.vtx from the mounted VFS and parses LOD-0 geometry.
[[nodiscard]] Result<ParsedStaticModel> load_static_model_from_vfs(const vfs::FileSystem& vfs,
                                                                   std::string_view model_path);

// Parses a Source 1 .vhv v2 vertex-lighting file (strict bounds checking).
[[nodiscard]] Result<VhvFile> parse_vhv(std::span<const std::byte> vhv_bytes);

// Finds the first existing VMT virtual path for a model texture index using cd_materials.
[[nodiscard]] std::string resolve_model_material_vmt_path(const vfs::FileSystem& vfs, const ParsedStaticModel& model,
                                                          int32_t texture_index);

} // namespace slw::formats
