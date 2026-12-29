#include "sim_world_internal.hpp"

#include "slw/core/string_util.hpp"

#include <algorithm>
#include <unordered_map>

namespace slw::sim {

physics::RopePose interpolate_rope(const RopeSnapshot& rope, float alpha) noexcept {
    physics::RopePose pose{};
    pose.entity_id = rope.entity_id;
    pose.node_count = std::min(rope.node_count, physics::k_max_rope_nodes);
    pose.visible = rope.visible;
    for (uint32_t i = 0u; i < pose.node_count; ++i) {
        pose.points[i] = glm::mix(rope.prev_points[i], rope.curr_points[i], std::clamp(alpha, 0.0f, 1.0f));
    }
    if (pose.node_count >= 2u) {
        auto anchor_delta = [&](const std::optional<RopeAnchorSnapshot>& parent, glm::vec3 point) {
            if (!parent) return glm::vec3(0.0f);
            const float t = std::clamp(alpha, 0.0f, 1.0f);
            const glm::vec3 position = glm::mix(parent->prev_pos, parent->curr_pos, t);
            const glm::quat rotation = glm::normalize(glm::slerp(parent->prev_rot, parent->curr_rot, t));
            return position + rotation * parent->local_offset - point;
        };
        const glm::vec3 start_delta = anchor_delta(rope.start_parent, pose.points[0]);
        const glm::vec3 end_delta = anchor_delta(rope.end_parent, pose.points[pose.node_count - 1u]);
        // The rendered parent slerps around an arc, while point interpolation
        // follows a chord. Reanchor the curve smoothly to that same render pose.
        for (uint32_t i = 0u; i < pose.node_count; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(pose.node_count - 1u);
            pose.points[i] += glm::mix(start_delta, end_delta, t);
        }
    }
    return pose;
}

void SimWorld::initialize_ropes(const formats::EntityList& list) {
    // Match the scene builder: NextKey names rope nodes, even when a relay or
    // other map entity has the same targetname earlier in the entity lump.
    std::unordered_map<std::string, entt::entity> rope_nodes;
    for (uint32_t i = 0u; i < list.entities.size(); ++i) {
        const auto& entity = list.entities[i];
        if ((util::equals_ignore_case(entity.class_name(), "move_rope") ||
             util::equals_ignore_case(entity.class_name(), "keyframe_rope")) &&
            !entity.target_name().empty()) {
            rope_nodes.emplace(util::to_lower_ascii(entity.target_name()), find_entity(i));
        }
    }
    for (uint32_t i = 0u; i < list.entities.size(); ++i) {
        const auto& source = list.entities[i];
        if (!util::equals_ignore_case(source.class_name(), "move_rope") &&
            !util::equals_ignore_case(source.class_name(), "keyframe_rope"))
            continue;
        const auto next = source.find_string("NextKey");
        if (!next || next->empty()) continue;
        const entt::entity start = find_entity(i);
        const auto found = rope_nodes.find(util::to_lower_ascii(*next));
        if (found == rope_nodes.end()) continue;
        const entt::entity end = found->second;
        if (start == entt::null || end == entt::null || start == end) continue;
        const auto& end_name = m_registry->get<ecs::NameTag>(end);
        if (m_registry->get<ecs::NameTag>(start).parent_name.empty() && end_name.parent_name.empty()) continue;
        const float slack = source.find_float("Slack").value_or(0.0f);
        RopeComponent rope{};
        rope.end = end;
        rope.simulation.reset(m_registry->get<ecs::WorldTransform>(start).pos,
                              m_registry->get<ecs::WorldTransform>(end).pos, slack,
                              physics::rope_node_count(source.find_int("Subdiv").value_or(2)));
        if (rope.simulation.node_count() >= 2u) m_registry->emplace<RopeComponent>(start, std::move(rope));
    }
}

void SimWorld::run_rope_system(float dt) {
    auto ropes = m_registry->view<RopeComponent, const ecs::WorldTransform, const ecs::Visibility>();
    for (auto [handle, rope, start, visibility] : ropes.each()) {
        if (!visibility.alive || !m_registry->valid(rope.end)) continue;
        const auto* end = m_registry->try_get<ecs::WorldTransform>(rope.end);
        if (end) rope.simulation.step(start.pos, end->pos, dt);
    }
}

} // namespace slw::sim
