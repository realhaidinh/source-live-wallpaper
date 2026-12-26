#pragma once

#include "slw/scene/scene_ir.hpp"

#include <cmath>

namespace slw::renderer::detail {

// A non-positive or non-finite radius is treated as unbounded by the lighting shaders.
[[nodiscard]] inline bool monitor_light_may_contribute(const scene::FrustumPlanes& frustum, const glm::vec3& position,
                                                       float radius, bool directional) noexcept {
    if (directional || radius <= 0.0f || !std::isfinite(radius)) return true;
    const glm::vec3 extent(radius);
    return frustum.intersects_aabb(position - extent, position + extent);
}

} // namespace slw::renderer::detail
