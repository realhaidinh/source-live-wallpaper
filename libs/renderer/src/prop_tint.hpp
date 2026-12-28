#pragma once

#include "slw/scene/scene_ir.hpp"

#include <glm/vec4.hpp>

namespace slw::renderer {

// Skinned vertices have no vertex-color channel. Preserve the authored cable
// multiplier per draw, without altering a material shared with ordinary props.
[[nodiscard]] inline glm::vec4 prop_draw_tint(glm::vec4 material_tint, bool is_rope, bool unlit) noexcept {
    return is_rope && unlit ? material_tint * glm::vec4(glm::vec3(scene::k_rope_vertex_tint), 1.0f) : material_tint;
}

} // namespace slw::renderer
