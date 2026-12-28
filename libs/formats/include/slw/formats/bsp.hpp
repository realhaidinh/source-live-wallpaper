#pragma once

#include "slw/core/error.hpp"
#include "slw/formats/bsp_types.hpp"
#include "slw/formats/entity.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace slw::formats {

struct BspHeaderInfo {
    int32_t version = 0;
    int32_t map_revision = 0;
    std::array<BspLumpEntry, k_bsp_lump_count> lumps{};
};

// Decompressed PVS cluster visibility matrix (Spec v3.1 Section 7.3).
struct BspVisibility {
    uint32_t num_clusters = 0;
    uint32_t row_bytes = 0;
    std::vector<uint8_t> pvs_bits; // num_clusters * row_bytes

    [[nodiscard]] bool is_empty() const noexcept { return num_clusters == 0 || pvs_bits.empty(); }

    // Returns true if target_cluster is potentially visible from viewer_cluster.
    // Out-of-range or negative clusters conservatively return true (camera outside world).
    [[nodiscard]] bool is_cluster_visible(int32_t viewer_cluster, int32_t target_cluster) const noexcept;
};

struct BspParseOptions {
    bool prefer_hdr = true;
    size_t max_lump_bytes = 128ull * 1024ull * 1024ull;
    size_t max_pvs_table_bytes = 64ull * 1024ull * 1024ull;
};

struct BspFile {
    int32_t version = 0;
    int32_t map_revision = 0;
    bool using_hdr = false; // True when LUMP_FACES_HDR (58) + LUMP_LIGHTING_HDR (53) were selected as a pair

    EntityList entities;
    std::vector<std::byte> phys_collide;
    std::vector<BspPlane> planes;
    std::vector<BspTexData> tex_data;
    std::vector<std::string> tex_data_strings; // Resolved material paths indexed by tex_data.name_string_table_id
    std::vector<glm::vec3> vertices;
    std::vector<glm::vec3> vert_normals;
    std::vector<uint16_t> vert_normal_indices;
    std::vector<BspNode> nodes;
    std::vector<BspTexInfo> tex_info;
    std::vector<BspFace> faces;          // From LUMP_FACES_HDR (58) if using_hdr, else LUMP_FACES (7)
    std::vector<ColorRGBExp32> lighting; // From LUMP_LIGHTING_HDR (53) if using_hdr, else LUMP_LIGHTING (8)
    std::vector<BspLeaf> leafs;
    std::vector<BspEdge> edges;
    std::vector<int32_t> surf_edges;
    std::vector<BspModel> models; // models[0] = worldspawn, models[1..N] = brush entities
    std::vector<uint16_t> leaf_faces;
    std::vector<BspDispInfo> disp_infos;
    std::vector<BspDispVert> disp_verts;
    std::vector<BspDispMultiBlend> disp_multiblends;
    BspVisibility visibility;

    // M5: Static props & model lighting (GameLump 'sprp', WorldLights, LeafAmbientCubes)
    std::vector<std::string> static_prop_dict;
    std::vector<BspStaticProp> static_props;
    std::vector<BspWorldLight> world_lights;
    std::vector<BspLeafAmbientIndex> leaf_ambient_index;
    std::vector<BspAmbientSample> leaf_ambient_samples;

    // Raw byte range of LUMP_PAKFILE (40) inside the original BSP buffer (if present).
    uint32_t pakfile_offset = 0;
    uint32_t pakfile_length = 0;

    // Traverses the BSP tree starting at models[0].head_node to find the leaf containing 'point'.
    // Returns -1 if the BSP has no leaves or tree is invalid/cyclic.
    [[nodiscard]] int32_t find_leaf_for_point(const glm::vec3& point) const noexcept;

    // Samples the 6-sided linear HDR ambient cube (+X, -X, +Y, -Y, +Z, -Z) at 'point'.
    [[nodiscard]] std::array<glm::vec3, 6> sample_ambient_cube(const glm::vec3& point) const noexcept;

    // Resolves material name for a face via tex_info -> tex_data -> tex_data_strings (empty if invalid).
    [[nodiscard]] std::string_view get_face_material_name(const BspFace& face) const noexcept;
};

// Validates VBSP magic, header bounds, and parses the 64-lump directory.
[[nodiscard]] Result<BspHeaderInfo> inspect_bsp_header(std::span<const std::byte> data);

// Extracts raw ZIP bytes from LUMP_PAKFILE (40) for mounting via vfs::FileSystem::mount_pakfile().
// Returns empty vector if the BSP has no pakfile lump.
[[nodiscard]] Result<std::vector<std::byte>> extract_bsp_pakfile(std::span<const std::byte> bsp_bytes);

// Full Source 1 VBSP parser with strict bounds checking, LZMA lump decompression,
// synchronized HDR/LDR lump pair selection, RLE PVS expansion, and entity parsing.
[[nodiscard]] Result<BspFile> parse_bsp(std::span<const std::byte> bsp_bytes, const BspParseOptions& options = {});

} // namespace slw::formats
