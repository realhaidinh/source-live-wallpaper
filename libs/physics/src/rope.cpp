#include "slw/physics/rope.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>

namespace slw::physics {
namespace {
bool finite(glm::vec3 p) noexcept {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}
} // namespace

uint32_t rope_node_count(int32_t subdiv) noexcept {
    return static_cast<uint32_t>(std::clamp(std::clamp(subdiv, 0, 16) + 4, 4, 16)) + 1u;
}

RopePoints initial_rope_points(glm::vec3 start, glm::vec3 end, float slack, uint32_t count) noexcept {
    RopePoints points{};
    if (!finite(start) || !finite(end)) return points;
    const float chord_length = glm::length(end - start);
    if (!std::isfinite(chord_length)) return points;
    count = std::clamp(count, 2u, k_max_rope_nodes);
    slack = std::isfinite(slack) ? std::clamp(slack, 0.0f, 512.0f) : 0.0f;
    const float sag = std::min(slack * 0.35f, chord_length * 0.25f);
    for (uint32_t i = 0u; i < count; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(count - 1u);
        points[i] = glm::mix(start, end, t) - glm::vec3(0.0f, 0.0f, 4.0f * t * (1.0f - t) * sag);
    }
    return points;
}

void Rope::reset(glm::vec3 start, glm::vec3 end, float slack, uint32_t count) noexcept {
    const float chord_length = glm::length(end - start);
    m_count =
        finite(start) && finite(end) && std::isfinite(chord_length) ? std::clamp(count, 2u, k_max_rope_nodes) : 0u;
    m_slack = std::isfinite(slack) ? std::clamp(slack, 0.0f, 512.0f) : 0.0f;
    m_points = initial_rope_points(start, end, m_slack, m_count);
    m_previous = m_integrated_previous = m_points;
    m_length = m_count ? chord_length + m_slack : 0.0f;
    m_previous_substep = 0.0f;
}

void Rope::step(glm::vec3 start, glm::vec3 end, float dt) noexcept {
    if (m_count < 2u || !finite(start) || !finite(end) || !std::isfinite(dt) || dt < 1e-6f) return;
    const uint32_t last = m_count - 1u;
    const glm::vec3 old_start = m_points[0];
    const glm::vec3 old_end = m_points[last];
    // Teleports must not inject an unbounded Verlet velocity or interpolate a stretched cable.
    if (glm::distance(start, old_start) > 1024.0f || glm::distance(end, old_end) > 1024.0f) {
        reset(start, end, m_slack, m_count);
        return;
    }
    m_previous = m_points;
    dt = std::min(dt, 0.25f);
    const uint32_t steps = static_cast<uint32_t>(std::ceil(dt / (1.0f / 120.0f)));
    const float h = dt / static_cast<float>(steps);
    const float damping = std::exp(-3.0f * h);
    const float segment_length = m_length / static_cast<float>(last);
    for (uint32_t s = 0u; s < steps; ++s) {
        const float alpha = static_cast<float>(s + 1u) / static_cast<float>(steps);
        const glm::vec3 a = glm::mix(old_start, start, alpha);
        const glm::vec3 b = glm::mix(old_end, end, alpha);
        if (glm::distance(a, b) >= m_length * 0.999f) {
            // A taut cable follows its anchors exactly, including when a driven body
            // temporarily exceeds the visual cable length. Jolt owns the load forces.
            for (uint32_t i = 0u; i < m_count; ++i) {
                m_points[i] = glm::mix(a, b, static_cast<float>(i) / static_cast<float>(last));
            }
            m_integrated_previous = m_points;
            m_previous_substep = h;
            continue;
        }
        const float velocity_scale = m_previous_substep > 0.0f ? h / m_previous_substep : 1.0f;
        for (uint32_t i = 1u; i < last; ++i) {
            const glm::vec3 p = m_points[i];
            m_points[i] +=
                (p - m_integrated_previous[i]) * (velocity_scale * damping) + glm::vec3(0.0f, 0.0f, -600.0f) * (h * h);
            m_integrated_previous[i] = p;
        }
        m_previous_substep = h;
        m_points[0] = a;
        m_points[last] = b;
        for (uint32_t iteration = 0u; iteration < 32u; ++iteration) {
            for (uint32_t j = 0u; j < last; ++j) {
                const uint32_t i = (iteration & 1u) ? last - 1u - j : j;
                const glm::vec3 delta = m_points[i + 1u] - m_points[i];
                const float length = glm::length(delta);
                if (length < 1e-5f) continue;
                const float w0 = i == 0u ? 0.0f : 1.0f;
                const float w1 = i + 1u == last ? 0.0f : 1.0f;
                if (w0 + w1 == 0.0f) continue;
                const glm::vec3 correction = delta * ((length - segment_length) / (length * (w0 + w1)));
                m_points[i] += correction * w0;
                m_points[i + 1u] -= correction * w1;
            }
        }
    }
}

} // namespace slw::physics
