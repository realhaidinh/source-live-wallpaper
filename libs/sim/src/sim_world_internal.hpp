#pragma once

#include "slw/core/string_util.hpp"
#include "slw/sim/sim_components.hpp"
#include "slw/sim/sim_world.hpp"

#include <entt/entity/registry.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace slw::sim {

inline std::optional<std::string_view> find_prop(const EntityIoComponent* io, std::string_view key) noexcept {
    if (!io) return std::nullopt;
    for (const auto& p : io->properties) {
        if (util::equals_ignore_case(p.key, key)) return std::string_view(p.value);
    }
    return std::nullopt;
}

inline std::string make_indexed_name(std::string_view prefix, uint32_t idx_1_based) {
    std::string out(prefix);
    if (idx_1_based < 10u) out.push_back('0');
    out += std::to_string(idx_1_based);
    return out;
}

struct RotorWashQuery {
    bool active = false;
    uint32_t entity_id = 0;
    glm::vec3 prev_water_pos{ 0.0f };
    glm::vec3 curr_water_pos{ 0.0f };
    float prev_strength = 0.0f;
    float curr_strength = 0.0f;
    float radius = 220.0f;
    glm::vec2 velocity_xy{ 0.0f };
};

RotorWashQuery find_strongest_rotor_wash(const entt::registry& registry,
                                         const std::vector<WaterSurfaceBox>& water_surfaces);

} // namespace slw::sim
