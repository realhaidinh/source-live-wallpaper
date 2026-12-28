#pragma once

#include <glm/vec3.hpp>

#include <array>
#include <cstdint>
#include <span>

namespace slw::physics {

inline constexpr uint32_t k_max_rope_nodes = 17u;
using RopePoints = std::array<glm::vec3, k_max_rope_nodes>;

struct RopePose {
    uint32_t entity_id = 0u;
    uint32_t node_count = 0u;
    bool visible = true;
    RopePoints points{};
};

[[nodiscard]] uint32_t rope_node_count(int32_t subdiv) noexcept;
[[nodiscard]] RopePoints initial_rope_points(glm::vec3 start, glm::vec3 end, float slack, uint32_t count) noexcept;

// Visual cable dynamics. The attached rigid bodies are constrained separately by Jolt.
// Both endpoints are pinned to the resolved entity hierarchy after each physics tick.
class Rope {
public:
    void reset(glm::vec3 start, glm::vec3 end, float slack, uint32_t count) noexcept;
    void step(glm::vec3 start, glm::vec3 end, float dt) noexcept;
    [[nodiscard]] uint32_t node_count() const noexcept { return m_count; }
    [[nodiscard]] std::span<const glm::vec3> positions() const noexcept { return { m_points.data(), m_count }; }
    [[nodiscard]] std::span<const glm::vec3> previous_positions() const noexcept {
        return { m_previous.data(), m_count };
    }

private:
    uint32_t m_count = 0u;
    float m_length = 0.0f;
    float m_slack = 0.0f;
    float m_previous_substep = 0.0f;
    RopePoints m_points{};
    RopePoints m_previous{};
    RopePoints m_integrated_previous{};
};

} // namespace slw::physics
