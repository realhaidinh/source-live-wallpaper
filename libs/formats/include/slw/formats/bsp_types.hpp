#pragma once

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <array>
#include <cmath>
#include <cstdint>

namespace slw::formats {

inline constexpr uint32_t k_bsp_lump_count = 64;

enum class BspLump : uint32_t {
    Entities = 0,
    Planes = 1,
    TexData = 2,
    Vertexes = 3,
    Visibility = 4,
    Nodes = 5,
    TexInfo = 6,
    Faces = 7,
    Lighting = 8,
    Leafs = 10,
    Edges = 12,
    SurfEdges = 13,
    Models = 14,
    WorldLights = 15,
    LeafFaces = 16,
    DispInfo = 26,
    PhysCollide = 29,
    VertNormals = 30,
    VertNormalIndices = 31,
    DispVerts = 33,
    GameLump = 35,
    Pakfile = 40,
    TexDataStringData = 43,
    TexDataStringTable = 44,
    Overlays = 45,
    LeafAmbientIndexHdr = 51,
    LeafAmbientIndex = 52,
    LightingHdr = 53,
    WorldLightsHdr = 54,
    LeafAmbientLightingHdr = 55,
    LeafAmbientLighting = 56,
    FacesHdr = 58,
    DispMultiBlend = 61,
};

enum SurfaceFlags : uint32_t {
    k_surf_light = 0x0001u,
    k_surf_sky2d = 0x0002u,
    k_surf_sky = 0x0004u,
    k_surf_warp = 0x0008u,
    k_surf_trans = 0x0010u,
    k_surf_no_portal = 0x0020u,
    k_surf_trigger = 0x0040u,
    k_surf_no_draw = 0x0080u,
    k_surf_hint = 0x0100u,
    k_surf_skip = 0x0200u,
    k_surf_no_light = 0x0400u,
    k_surf_bump_light = 0x0800u,
    k_surf_no_shadows = 0x1000u,
    k_surf_no_decals = 0x2000u,
    k_surf_no_chop = 0x4000u,
    k_surf_hitbox = 0x8000u,
};

struct BspLumpEntry {
    int32_t file_offset = 0;
    int32_t file_length = 0;
    int32_t version = 0;
    uint32_t four_cc = 0;
};

struct ColorRGBExp32 {
    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;
    int8_t exponent = 0;
};

// Converts Source Engine ColorRGBExp32 texel into linear HDR RGB.
[[nodiscard]] inline glm::vec3 color_rgb_exp32_to_linear(const ColorRGBExp32& c) noexcept {
    const float scale = std::ldexp(1.0f / 255.0f, static_cast<int>(c.exponent));
    return glm::vec3(static_cast<float>(c.r) * scale, static_cast<float>(c.g) * scale, static_cast<float>(c.b) * scale);
}

struct BspPlane {
    glm::vec3 normal{ 0.0f, 0.0f, 1.0f };
    float dist = 0.0f;
    int32_t type = 0;
};

struct BspTexData {
    glm::vec3 reflectivity{ 1.0f, 1.0f, 1.0f };
    int32_t name_string_table_id = 0;
    int32_t width = 0;
    int32_t height = 0;
    int32_t view_width = 0;
    int32_t view_height = 0;
};

struct BspTexInfo {
    std::array<glm::vec4, 2> texture_vecs{};
    std::array<glm::vec4, 2> lightmap_vecs{};
    uint32_t flags = 0;
    int32_t tex_data = -1;
};

struct BspEdge {
    uint16_t v0 = 0;
    uint16_t v1 = 0;
};

struct BspNode {
    int32_t plane_num = 0;
    std::array<int32_t, 2> children{ 0, 0 }; // < 0 means leaf index = -(child + 1)
    glm::vec3 mins{ 0.0f };
    glm::vec3 maxs{ 0.0f };
    uint16_t first_face = 0;
    uint16_t num_faces = 0;
    int16_t area = 0;
};

struct BspLeaf {
    int32_t contents = 0;
    int16_t cluster = -1;
    uint16_t area = 0;
    uint16_t flags = 0;
    glm::vec3 mins{ 0.0f };
    glm::vec3 maxs{ 0.0f };
    uint16_t first_leaf_face = 0;
    uint16_t num_leaf_faces = 0;
    uint16_t first_leaf_brush = 0;
    uint16_t num_leaf_brushes = 0;
    int16_t leaf_water_data_id = -1;
    bool has_embedded_ambient = false;
    std::array<ColorRGBExp32, 6> embedded_ambient_cube{};
};

struct BspFace {
    uint16_t plane_num = 0;
    uint8_t side = 0;
    uint8_t on_node = 0;
    int32_t first_edge = 0;
    int16_t num_edges = 0;
    int16_t tex_info = -1;
    int16_t disp_info = -1;
    int16_t surface_fog_volume_id = 0;
    std::array<uint8_t, 4> styles{ 255, 255, 255, 255 };
    int32_t light_offset = -1; // Byte offset into active lighting lump (HDR or LDR)
    float area = 0.0f;
    glm::ivec2 lightmap_mins_in_luxels{ 0, 0 };
    glm::ivec2 lightmap_size_in_luxels{ 0, 0 }; // Actual texel dimensions = size + (1, 1)
    int32_t orig_face = -1;
    uint16_t num_prims = 0;
    uint16_t first_prim_id = 0;
    uint32_t smoothing_groups = 0;

    [[nodiscard]] bool has_lightmap() const noexcept { return light_offset >= 0 && styles[0] != 255u; }

    [[nodiscard]] uint32_t light_style_count() const noexcept {
        uint32_t count = 0;
        for (uint8_t s : styles) {
            if (s == 255u) break;
            ++count;
        }
        return count;
    }

    [[nodiscard]] int32_t lightmap_width() const noexcept { return lightmap_size_in_luxels.x + 1; }

    [[nodiscard]] int32_t lightmap_height() const noexcept { return lightmap_size_in_luxels.y + 1; }
};

struct BspModel {
    glm::vec3 mins{ 0.0f };
    glm::vec3 maxs{ 0.0f };
    glm::vec3 origin{ 0.0f };
    int32_t head_node = 0;
    int32_t first_face = 0;
    int32_t num_faces = 0;
};

struct BspDispInfo {
    glm::vec3 start_position{ 0.0f };
    int32_t disp_vert_start = 0;
    int32_t disp_tri_start = 0;
    int32_t power = 0; // 2 (5x5), 3 (9x9), or 4 (17x17)
    int32_t min_tess = 0;
    float smoothing_angle = 0.0f;
    int32_t contents = 0;
    uint16_t map_face = 0;
    int32_t lightmap_alpha_start = 0;
    int32_t lightmap_sample_position_start = 0;
    bool has_multiblend = false;

    [[nodiscard]] uint32_t grid_dimension() const noexcept {
        if (power < 2 || power > 4) return 0;
        return (1u << static_cast<uint32_t>(power)) + 1u;
    }

    [[nodiscard]] uint32_t vertex_count() const noexcept {
        const uint32_t dim = grid_dimension();
        return dim * dim;
    }
};

struct BspDispVert {
    glm::vec3 vec{ 0.0f };
    float dist = 0.0f;
    float alpha = 0.0f;
};

struct BspDispMultiBlend {
    glm::vec4 multiblend{ 1.0f, 0.0f, 0.0f, 0.0f };
    glm::vec4 alphablend{ 0.0f };
    std::array<glm::vec3, 4> multiblend_colors{};
};

// Static prop flags inside GameLump 'sprp'.
enum StaticPropFlags : uint8_t {
    k_static_prop_flag_fades = 0x01u,
    k_static_prop_flag_use_lighting_origin = 0x02u,
    k_static_prop_flag_no_draw = 0x04u, // Runtime-only in Source; Black Mesa sprp v11 reuses bit 0x04 on visible props
    k_static_prop_flag_ignore_normals = 0x08u,
    k_static_prop_flag_no_shadow = 0x10u,
    k_static_prop_flag_no_per_vertex_lighting = 0x40u,
    k_static_prop_flag_no_self_shadowing = 0x80u,
};

struct BspStaticProp {
    uint32_t sprp_index = 0; // Original index inside GameLump 'sprp' (used for sp_hdr_<id>.vhv lookup)
    glm::vec3 origin{ 0.0f };
    glm::vec3 angles{ 0.0f }; // Source QAngle (pitch, yaw, roll) degrees
    uint16_t prop_type = 0;   // Index into BspFile::static_prop_dict
    uint16_t first_leaf = 0;
    uint16_t leaf_count = 0;
    uint8_t solid = 0;
    uint8_t flags = 0;
    int32_t skin = 0;
    float fade_min_dist = 0.0f;
    float fade_max_dist = 0.0f;
    glm::vec3 lighting_origin{ 0.0f };
    float forced_fade_scale = 1.0f;
    bool has_lighting_origin = false;
};

enum class WorldLightType : int32_t {
    Surface = 0,
    Point = 1,
    Spotlight = 2,
    Skylight = 3,
    QuakeLight = 4,
    SkyAmbient = 5,
};

struct BspWorldLight {
    glm::vec3 origin{ 0.0f };
    glm::vec3 intensity{ 0.0f };
    glm::vec3 normal{ 0.0f };
    glm::vec3 shadow_cast_offset{ 0.0f };
    int32_t cluster = -1;
    WorldLightType type = WorldLightType::Point;
    int32_t style = 0;
    float stop_dot = 0.0f;
    float stop_dot2 = 0.0f;
    float exponent = 0.0f;
    float radius = 0.0f;
    float constant_attn = 0.0f;
    float linear_attn = 0.0f;
    float quadratic_attn = 0.0f;
    int32_t flags = 0;
    int32_t texinfo = -1;
    int32_t owner = 0;
};

struct BspLeafAmbientIndex {
    uint16_t sample_count = 0;
    uint16_t first_sample = 0;
};

struct BspAmbientSample {
    std::array<ColorRGBExp32, 6> cube{}; // +X, -X, +Y, -Y, +Z, -Z
    uint8_t x = 0;
    uint8_t y = 0;
    uint8_t z = 0;
};

} // namespace slw::formats
