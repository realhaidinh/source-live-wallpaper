#pragma once

#include "slw/core/error.hpp"
#include "slw/formats/keyvalues.hpp"
#include "slw/vfs/vfs.hpp"

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace slw::formats {

enum class ShaderKind : uint8_t {
    LightmappedGeneric = 0,
    WorldVertexTransition,
    UnlitGeneric,
    UnlitTwoTexture,
    VertexLitGeneric,
    Water,
    Sky,
    Sprite,
    Refract,
    Eyes,
    EyeRefract,
    Teeth,
    Lightmapped4WayBlend,
    DecalModulate,
    LightmappedReflective,
    SolidEnergy,
    SpriteCard,
    Patch,   // Only seen in raw unresolved parse_vmt_raw()
    Unknown, // Falls back to LightmappedGeneric rendering in M3 (Spec v3.1 Section 6.3)
};

[[nodiscard]] std::string_view shader_kind_name(ShaderKind kind) noexcept;
[[nodiscard]] ShaderKind classify_shader_name(std::string_view shader_name) noexcept;

struct VmtMaterial {
    std::string material_path;   // Normalized virtual path (e.g. "materials/brick/brickwall001a.vmt")
    std::string raw_shader_name; // Lowercase shader name after Patch resolution
    ShaderKind shader = ShaderKind::LightmappedGeneric;
    bool used_fallback = false; // True when raw_shader_name was unsupported -> fallback to LightmappedGeneric
    bool was_patched = false;
    uint32_t patch_depth = 0;

    // Normalized texture paths (e.g. "materials/brick/brickwall001a.vtf")
    std::string base_texture;
    std::string base_texture2;
    std::string base_texture3;
    std::string base_texture4;
    std::string hdr_compressed_texture;
    std::string bump_map;
    std::string normal_map;
    std::string bump_map2;
    std::string bump_map3;
    std::string bump_map4;
    std::string env_map;
    std::string env_map_mask;
    std::string detail_texture;
    std::string refract_texture;
    std::string blend_modulate_texture;
    std::string phong_exponent_texture;
    std::string iris_texture;
    std::string cornea_texture;
    std::string ambient_occl_texture;
    std::string flow_map;
    std::string surface_prop;  // Lowercase $surfaceprop (e.g. "concrete", "metal")
    std::string surface_prop2; // Lowercase $surfaceprop2 (WorldVertexTransition secondary material)

    bool alpha_test = false;
    float alpha_test_reference = 0.5f;
    bool translucent = false;
    bool additive = false;
    bool no_cull = false;
    bool self_illum = false;
    bool self_illum_fresnel = false;
    bool no_draw = false;
    bool mod2x = false;
    bool no_srgb = false;
    bool no_fog = false;
    bool base_alpha_env_map_mask = false;
    bool normal_map_alpha_env_map_mask = false;
    bool ss_bump = false;
    bool phong = false;
    bool phong_albedo_tint = false;
    bool rim_light = false;
    bool half_lambert = false;
    bool env_map_fresnel = false;
    float alpha = 1.0f;
    float seamless_scale = 0.0f;
    float env_map_contrast = 0.0f;
    float env_map_saturation = 1.0f;
    float detail_scale = 4.0f;
    float detail_blend_factor = 1.0f;
    int32_t detail_blend_mode = 0;
    float phong_exponent = 5.0f;
    float phong_boost = 1.0f;
    float rim_light_exponent = 4.0f;
    float rim_light_boost = 1.0f;
    glm::vec3 color{ 1.0f, 1.0f, 1.0f };
    glm::vec3 env_map_tint{ 1.0f, 1.0f, 1.0f };
    glm::vec3 env_map_fresnel_minmax_exp{ 0.0f, 1.0f, 5.0f };
    glm::vec3 self_illum_tint{ 1.0f, 1.0f, 1.0f };
    glm::vec3 self_illum_fresnel_minmax_exp{ 0.0f, 1.0f, 1.0f };
    glm::vec3 phong_fresnel_ranges{ 0.0f, 0.5f, 1.0f };
    glm::vec3 phong_tint{ 1.0f, 1.0f, 1.0f };

    // Eyes / EyeRefract parameters
    glm::vec3 ambient_occl_color{ 0.33f, 0.33f, 0.33f };
    float eyeball_radius = 0.5f;
    float dilation = 0.5f;
    float parallax_strength = 0.25f;
    float cornea_bump_strength = 1.0f;
    bool raytrace_sphere = true;
    bool sphere_texkill = true;

    // Water parameters (M7)
    bool is_water_above = true;
    bool water_fog_enable = true;
    float water_refract_amount = 0.5f;
    float water_reflect_amount = 0.5f;
    float water_fog_start = 0.0f;
    float water_fog_end = 256.0f;
    glm::vec3 water_fog_color{ 0.08f, 0.14f, 0.18f };
    glm::vec3 water_refract_tint{ 1.0f, 1.0f, 1.0f };
    glm::vec3 water_reflect_tint{ 1.0f, 1.0f, 1.0f };
    glm::vec2 water_scroll1{ 0.0f, 0.0f };
    glm::vec2 water_scroll2{ 0.0f, 0.0f };
    float water_normal_fps = 0.0f;
    bool has_water_scroll = false;

    // TextureScroll / AnimatedTexture / LinearRamp proxy parameters
    glm::vec2 base_tex_scroll{ 0.0f, 0.0f };
    glm::vec2 tex2_scroll{ 0.0f, 0.0f };
    glm::vec2 bump_tex_scroll{ 0.0f, 0.0f };
    float base_tex_fps = 0.0f;

    // Lightmapped_4WayBlend / LightmappedReflective / SolidEnergy parameters (Black Mesa)
    std::array<glm::vec2, 4> layer_uv_scale{ glm::vec2(1.0f), glm::vec2(1.0f), glm::vec2(1.0f), glm::vec2(1.0f) };
    float fresnel_power = 2.0f;
    float min_reflectivity = 0.01f;
    float max_reflectivity = 0.1f;
    glm::vec3 flow_color{ 1.0f, 1.0f, 1.0f };

    // SpriteCard parameters
    float overbright_factor = 1.0f;
    float add_self = 0.0f;

    // VFS mount sources consulted while loading/resolving this material (for cache invalidation on map swap).
    std::vector<vfs::MountSourceId> source_ids;

    // Full merged KeyValues tree after Patch resolution and DX9/HDR subblock overrides.
    KvNode resolved_kv;
};

// Converts a BSP material name ("brick/wall01") or VMT include ("materials/brick/wall01.vmt")
// into a normalized VFS path ("materials/brick/wall01.vmt").
[[nodiscard]] Result<std::string> normalize_material_vmt_path(std::string_view material_or_path);

// Converts a VMT texture value ("brick/wall01" or "brick/wall01.vtf") into a normalized VFS path
// ("materials/brick/wall01.vtf"). Returns empty string if input is empty or special ("env_cubemap").
[[nodiscard]] std::string normalize_texture_vtf_path(std::string_view tex_param);

// Parses a standalone VMT buffer without resolving Patch includes (useful for unit tests & fuzzing).
[[nodiscard]] Result<VmtMaterial> parse_vmt_raw(std::string_view vmt_text, std::string_view material_path = {});

// Loads and fully resolves a VMT material through the VFS, recursively applying Patch
// ("include" / "insert" / "replace") with cycle and depth protection.
[[nodiscard]] Result<VmtMaterial>
load_and_resolve_vmt(const vfs::FileSystem& vfs, std::string_view material_name_or_path, uint32_t max_patch_depth = 16);

} // namespace slw::formats
