#pragma once

#include "slw/formats/vmt.hpp"
#include "slw/formats/vtf.hpp"

namespace slw::scene {

inline constexpr uint32_t k_max_roughness_dimension = 512u;

struct RoughnessSynthInputs {
    float base_roughness = 0.45f;
    bool phong = false;
    float phong_exponent = 5.0f;
    bool base_alpha_env_map_mask = false;
    bool normal_map_alpha_env_map_mask = false;
    bool bump_is_ssbump = false;
    const formats::VtfTexture* base_tex = nullptr;      // optional ($basealphaenvmapmask)
    const formats::VtfTexture* bump_tex = nullptr;      // optional (Toksvig + $normalmapalphaenvmapmask)
    const formats::VtfTexture* env_mask_tex = nullptr;  // optional ($envmapmask)
    const formats::VtfTexture* phong_exp_tex = nullptr; // optional ($phongexponenttexture)
};

[[nodiscard]] float derive_base_roughness(const formats::VmtMaterial& vmt) noexcept;
[[nodiscard]] bool material_needs_roughness_map(const RoughnessSynthInputs& in) noexcept;
[[nodiscard]] formats::VtfTexture synthesize_roughness_map(const RoughnessSynthInputs& in);

} // namespace slw::scene
